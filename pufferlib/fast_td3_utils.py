import os

from typing import Optional

import torch
import torch.nn as nn
import torch.distributed as dist

from tensordict import TensorDict


def _n_step_returns(rewards, dones, truncations, valid, gamma):
    """Accumulate a contiguous valid prefix, including its terminal/timeout reward."""
    continues = valid & ~(dones.bool() | truncations.bool())
    prefix = torch.cat((torch.ones_like(continues[..., :1]), continues[..., :-1]), dim=-1)
    included = valid & prefix.long().cumprod(dim=-1).bool()
    steps = included.sum(dim=-1)
    discounts = gamma ** torch.arange(rewards.shape[-1], device=rewards.device)
    returns = (rewards.masked_fill(~included, 0) * discounts).sum(dim=-1)
    return returns, steps


class SimpleReplayBuffer(nn.Module):
    def __init__(
        self,
        n_env: int,
        buffer_size: int,
        n_obs: int,
        n_act: int,
        n_critic_obs: int,
        asymmetric_obs: bool = False,
        playground_mode: bool = False,
        n_steps: int = 1,
        gamma: float = 0.99,
        device=None,
        valid_device=None,
        shared_storage=None,
    ):
        """
        A simple replay buffer that stores transitions in a circular buffer.
        Supports n-step returns and asymmetric observations.

        When playground_mode=True, critic_observations are treated as a concatenation of
        regular observations and privileged observations, and only the privileged part is stored
        to save memory.

        TODO (Younggyo): Refactor to split this into SimpleReplayBuffer and NStepReplayBuffer
        """
        super().__init__()

        self.n_env = n_env
        self.buffer_size = buffer_size
        self.n_obs = n_obs
        self.n_act = n_act
        self.n_critic_obs = n_critic_obs
        self.asymmetric_obs = asymmetric_obs
        self.playground_mode = playground_mode and asymmetric_obs
        self.gamma = gamma
        self.n_steps = n_steps
        self.device = device

        time_major = n_steps == 1 and not asymmetric_obs

        if shared_storage is not None and not time_major:
            raise ValueError("Shared replay storage requires one-step symmetric observations")

        def allocate(name, *shape, dtype=torch.float):
            # Shared storage owns the same [time, env, ...] layout, without a second allocation.
            leading = (buffer_size, n_env) if time_major else (n_env, buffer_size)
            storage = (shared_storage[name] if shared_storage is not None else
                       torch.zeros((*leading, *shape), device=device, dtype=dtype))
            return storage.transpose(0, 1) if time_major else storage

        self.observations = allocate("observations", n_obs)
        self.actions = allocate("actions", n_act)
        self.rewards = allocate("rewards")
        self.dones = allocate("dones", dtype=torch.long)
        self.truncations = allocate("truncations", dtype=torch.long)
        self.next_observations = allocate("next_observations", n_obs)
        if asymmetric_obs:
            if self.playground_mode:
                # Only store the privileged part of observations (n_critic_obs - n_obs)
                self.privileged_obs_size = n_critic_obs - n_obs
                self.privileged_observations = torch.zeros(
                    (n_env, buffer_size, self.privileged_obs_size),
                    device=device,
                    dtype=torch.float,
                )
                self.next_privileged_observations = torch.zeros(
                    (n_env, buffer_size, self.privileged_obs_size),
                    device=device,
                    dtype=torch.float,
                )
            else:
                # Store full critic observations
                self.critic_observations = torch.zeros(
                    (n_env, buffer_size, n_critic_obs), device=device, dtype=torch.float
                )
                self.next_critic_observations = torch.zeros(
                    (n_env, buffer_size, n_critic_obs), device=device, dtype=torch.float
                )
        self.ptr = 0
        # Host-side validity/indices avoid CUDA nonzero synchronization for one-step replay.
        self.valid = torch.ones(
            (n_env, buffer_size),
            device=valid_device if n_steps == 1 and valid_device is not None else device,
            dtype=torch.bool,
        )

    @torch.no_grad()
    def extend(
        self,
        tensor_dict: TensorDict,
        valid: Optional[torch.Tensor] = None,
    ):
        observations = tensor_dict["observations"]
        actions = tensor_dict["actions"]
        rewards = tensor_dict["next"]["rewards"]
        dones = tensor_dict["next"]["dones"]
        truncations = tensor_dict["next"]["truncations"]
        next_observations = tensor_dict["next"]["observations"]

        ptr = self.ptr % self.buffer_size
        self.valid[:, ptr] = tensor_dict.get("valid", True) if valid is None else valid
        self.observations[:, ptr] = observations
        self.actions[:, ptr] = actions
        self.rewards[:, ptr] = rewards
        self.dones[:, ptr] = dones
        self.truncations[:, ptr] = truncations
        self.next_observations[:, ptr] = next_observations
        if self.asymmetric_obs:
            critic_observations = tensor_dict["critic_observations"]
            next_critic_observations = tensor_dict["next"]["critic_observations"]

            if self.playground_mode:
                # Extract and store only the privileged part
                privileged_observations = critic_observations[:, self.n_obs :]
                next_privileged_observations = next_critic_observations[:, self.n_obs :]
                self.privileged_observations[:, ptr] = privileged_observations
                self.next_privileged_observations[:, ptr] = next_privileged_observations
            else:
                # Store full critic observations
                self.critic_observations[:, ptr] = critic_observations
                self.next_critic_observations[:, ptr] = next_critic_observations
        self.ptr += 1

    @torch.no_grad()
    def sample(self, batch_size: int, out: Optional[TensorDict] = None):
        # we will sample n_env * batch_size transitions
        if out is not None and (
            self.n_steps != 1 or self.asymmetric_obs or self.valid.device.type != "cpu"
        ):
            raise ValueError("Output-buffer sampling requires one-step symmetric replay with CPU validity")

        if self.n_steps == 1:
            valid_indices = torch.randint(
                0,
                min(self.buffer_size, self.ptr),
                (self.n_env, batch_size),
                device=self.valid.device,
            )
            if out is not None:
                # Select valid slots before reading large tensors, as in SB3 replay.
                valid = self.valid.gather(1, valid_indices)
                rows = torch.arange(self.n_env, device=self.valid.device)[:, None]
                flat_indices = (valid_indices * self.n_env + rows)[valid]
                out = out[:flat_indices.numel()]
                if flat_indices.numel() == 0:
                    return out
                flat_indices = flat_indices.to(self.observations.device, non_blocking=True)
                for key, storage in (
                    ("observations", self.observations),
                    ("actions", self.actions),
                    (("next", "observations"), self.next_observations),
                    (("next", "rewards"), self.rewards),
                    (("next", "dones"), self.dones),
                    (("next", "truncations"), self.truncations),
                ):
                    torch.index_select(
                        storage.transpose(0, 1).flatten(0, 1), 0, flat_indices, out=out[key]
                    )
                out["next", "effective_n_steps"].fill_(1)
                return out
            indices = valid_indices.to(self.observations.device, non_blocking=True)
            obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
            act_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_act)
            observations = torch.gather(self.observations, 1, obs_indices).reshape(
                self.n_env * batch_size, self.n_obs
            )
            next_observations = torch.gather(
                self.next_observations, 1, obs_indices
            ).reshape(self.n_env * batch_size, self.n_obs)
            actions = torch.gather(self.actions, 1, act_indices).reshape(
                self.n_env * batch_size, self.n_act
            )

            rewards = torch.gather(self.rewards, 1, indices).reshape(
                self.n_env * batch_size
            )
            dones = torch.gather(self.dones, 1, indices).reshape(
                self.n_env * batch_size
            )
            truncations = torch.gather(self.truncations, 1, indices).reshape(
                self.n_env * batch_size
            )
            effective_n_steps = torch.ones_like(dones)
            if self.asymmetric_obs:
                if self.playground_mode:
                    # Gather privileged observations
                    priv_obs_indices = indices.unsqueeze(-1).expand(
                        -1, -1, self.privileged_obs_size
                    )
                    privileged_observations = torch.gather(
                        self.privileged_observations, 1, priv_obs_indices
                    ).reshape(self.n_env * batch_size, self.privileged_obs_size)
                    next_privileged_observations = torch.gather(
                        self.next_privileged_observations, 1, priv_obs_indices
                    ).reshape(self.n_env * batch_size, self.privileged_obs_size)

                    # Concatenate with regular observations to form full critic observations
                    critic_observations = torch.cat(
                        [observations, privileged_observations], dim=1
                    )
                    next_critic_observations = torch.cat(
                        [next_observations, next_privileged_observations], dim=1
                    )
                else:
                    # Gather full critic observations
                    critic_obs_indices = indices.unsqueeze(-1).expand(
                        -1, -1, self.n_critic_obs
                    )
                    critic_observations = torch.gather(
                        self.critic_observations, 1, critic_obs_indices
                    ).reshape(self.n_env * batch_size, self.n_critic_obs)
                    next_critic_observations = torch.gather(
                        self.next_critic_observations, 1, critic_obs_indices
                    ).reshape(self.n_env * batch_size, self.n_critic_obs)
        else:
            # Sample base indices
            if self.ptr >= self.buffer_size:
                # When the buffer is full, there is no protection against sampling across different episodes
                # We avoid this by temporarily setting self.pos - 1 to truncated = True if not done
                # https://github.com/DLR-RM/stable-baselines3/blob/b91050ca94f8bce7a0285c91f85da518d5a26223/stable_baselines3/common/buffers.py#L857-L860
                # TODO (Younggyo): Change the reference when this SB3 branch is merged
                current_pos = self.ptr % self.buffer_size
                curr_truncations = self.truncations[:, current_pos - 1].clone()
                self.truncations[:, current_pos - 1] = torch.logical_not(
                    self.dones[:, current_pos - 1]
                )
                indices = torch.randint(
                    0,
                    self.buffer_size,
                    (self.n_env, batch_size),
                    device=self.device,
                )
            else:
                # Buffer not full - ensure n-step sequence doesn't exceed valid data
                max_start_idx = max(1, self.ptr - self.n_steps + 1)
                indices = torch.randint(
                    0,
                    max_start_idx,
                    (self.n_env, batch_size),
                    device=self.device,
                )
            obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
            act_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_act)

            # Get base transitions
            observations = torch.gather(self.observations, 1, obs_indices).reshape(
                self.n_env * batch_size, self.n_obs
            )
            actions = torch.gather(self.actions, 1, act_indices).reshape(
                self.n_env * batch_size, self.n_act
            )
            if self.asymmetric_obs:
                if self.playground_mode:
                    # Gather privileged observations
                    priv_obs_indices = indices.unsqueeze(-1).expand(
                        -1, -1, self.privileged_obs_size
                    )
                    privileged_observations = torch.gather(
                        self.privileged_observations, 1, priv_obs_indices
                    ).reshape(self.n_env * batch_size, self.privileged_obs_size)

                    # Concatenate with regular observations to form full critic observations
                    critic_observations = torch.cat(
                        [observations, privileged_observations], dim=1
                    )
                else:
                    # Gather full critic observations
                    critic_obs_indices = indices.unsqueeze(-1).expand(
                        -1, -1, self.n_critic_obs
                    )
                    critic_observations = torch.gather(
                        self.critic_observations, 1, critic_obs_indices
                    ).reshape(self.n_env * batch_size, self.n_critic_obs)

            # Create sequential indices for each sample
            # This creates a [n_env, batch_size, n_step] tensor of indices
            seq_offsets = torch.arange(self.n_steps, device=self.device).view(1, 1, -1)
            all_indices = (
                indices.unsqueeze(-1) + seq_offsets
            ) % self.buffer_size  # [n_env, batch_size, n_step]

            # Gather all rewards and terminal flags
            # Using advanced indexing - result shapes: [n_env, batch_size, n_step]
            all_rewards = torch.gather(
                self.rewards.unsqueeze(-1).expand(-1, -1, self.n_steps), 1, all_indices
            )
            all_dones = torch.gather(
                self.dones.unsqueeze(-1).expand(-1, -1, self.n_steps), 1, all_indices
            )
            all_truncations = torch.gather(
                self.truncations.unsqueeze(-1).expand(-1, -1, self.n_steps),
                1,
                all_indices,
            )

            # Create masks for rewards *after* first done
            # This creates a cumulative product that zeroes out rewards after the first done
            all_dones_shifted = torch.cat(
                [torch.zeros_like(all_dones[:, :, :1]), all_dones[:, :, :-1]], dim=2
            )  # First reward should not be masked
            done_masks = torch.cumprod(
                1.0 - all_dones_shifted, dim=2
            )  # [n_env, batch_size, n_step]
            effective_n_steps = done_masks.sum(2)

            # Create discount factors
            discounts = torch.pow(
                self.gamma, torch.arange(self.n_steps, device=self.device)
            )  # [n_steps]

            # Apply masks and discounts to rewards
            masked_rewards = all_rewards * done_masks  # [n_env, batch_size, n_step]
            discounted_rewards = masked_rewards * discounts.view(
                1, 1, -1
            )  # [n_env, batch_size, n_step]

            # Sum rewards along the n_step dimension
            n_step_rewards = discounted_rewards.sum(dim=2)  # [n_env, batch_size]

            # Find index of first done or truncation or last step for each sequence
            first_done = torch.argmax(
                (all_dones > 0).float(), dim=2
            )  # [n_env, batch_size]
            first_trunc = torch.argmax(
                (all_truncations > 0).float(), dim=2
            )  # [n_env, batch_size]

            # Handle case where there are no dones or truncations
            no_dones = all_dones.sum(dim=2) == 0
            no_truncs = all_truncations.sum(dim=2) == 0

            # When no dones or truncs, use the last index
            first_done = torch.where(no_dones, self.n_steps - 1, first_done)
            first_trunc = torch.where(no_truncs, self.n_steps - 1, first_trunc)

            # Take the minimum (first) of done or truncation
            final_indices = torch.minimum(
                first_done, first_trunc
            )  # [n_env, batch_size]

            # Create indices to gather the final next observations
            final_next_obs_indices = torch.gather(
                all_indices, 2, final_indices.unsqueeze(-1)
            ).squeeze(
                -1
            )  # [n_env, batch_size]

            # Gather final values
            final_next_observations = self.next_observations.gather(
                1, final_next_obs_indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
            )
            final_dones = self.dones.gather(1, final_next_obs_indices)
            final_truncations = self.truncations.gather(1, final_next_obs_indices)

            if self.asymmetric_obs:
                if self.playground_mode:
                    # Gather final privileged observations
                    final_next_privileged_observations = (
                        self.next_privileged_observations.gather(
                            1,
                            final_next_obs_indices.unsqueeze(-1).expand(
                                -1, -1, self.privileged_obs_size
                            ),
                        )
                    )

                    # Reshape for output
                    next_privileged_observations = (
                        final_next_privileged_observations.reshape(
                            self.n_env * batch_size, self.privileged_obs_size
                        )
                    )

                    # Concatenate with next observations to form full next critic observations
                    next_observations_reshaped = final_next_observations.reshape(
                        self.n_env * batch_size, self.n_obs
                    )
                    next_critic_observations = torch.cat(
                        [next_observations_reshaped, next_privileged_observations],
                        dim=1,
                    )
                else:
                    # Gather final next critic observations directly
                    final_next_critic_observations = (
                        self.next_critic_observations.gather(
                            1,
                            final_next_obs_indices.unsqueeze(-1).expand(
                                -1, -1, self.n_critic_obs
                            ),
                        )
                    )
                    next_critic_observations = final_next_critic_observations.reshape(
                        self.n_env * batch_size, self.n_critic_obs
                    )

            # Reshape everything to batch dimension
            rewards = n_step_rewards.reshape(self.n_env * batch_size)
            dones = final_dones.reshape(self.n_env * batch_size)
            truncations = final_truncations.reshape(self.n_env * batch_size)
            effective_n_steps = effective_n_steps.reshape(self.n_env * batch_size)
            next_observations = final_next_observations.reshape(
                self.n_env * batch_size, self.n_obs
            )

        out = TensorDict(
            {
                "observations": observations,
                "actions": actions,
                "next": {
                    "rewards": rewards,
                    "dones": dones,
                    "truncations": truncations,
                    "observations": next_observations,
                    "effective_n_steps": effective_n_steps,
                },
            },
            batch_size=self.n_env * batch_size,
        )
        valid = self.valid.gather(1, valid_indices if self.n_steps == 1 else indices)
        if self.n_steps > 1:
            valid = valid & self.valid.gather(1, final_next_obs_indices)
        out["_valid"] = valid.reshape(self.n_env * batch_size)
        if self.asymmetric_obs:
            out["critic_observations"] = critic_observations
            out["next"]["critic_observations"] = next_critic_observations

        if self.n_steps > 1 and self.ptr >= self.buffer_size:
            # Roll back the truncation flags introduced for safe sampling
            self.truncations[:, current_pos - 1] = curr_truncations
        return out


class PrioritizedReplay:
    """Proportional segment PER with optional n-step targets.

    keep_episode_memory preserves every observation in recurrent sequences, even
    after done, while validity still masks loss/priority and stops TD returns.
    """
    def __init__(self, workers, agents, capacity, n_obs, n_act, device, alpha, eps, length=1,
                 n_steps=1, gamma=0.99, track_memory=False, keep_episode_memory=False):
        if type(n_steps) is not int or not 1 <= n_steps <= capacity:
            raise ValueError("n_steps must be a positive integer <= replay capacity")
        self.n_steps, self.gamma = n_steps, gamma
        self.keep_episode_memory = keep_episode_memory
        if keep_episode_memory and not track_memory:
            raise ValueError("Episode-continuing memory requires memory boundary tracking")
        shape = (workers, capacity, agents)
        self.storage = {
            name: torch.zeros((*shape, *features), device=device, dtype=dtype)
            for name, features, dtype in (
                ("observations", (n_obs,), torch.float), ("actions", (n_act,), torch.float),
                ("rewards", (), torch.float), ("dones", (), torch.long),
                ("truncations", (), torch.long), ("next_observations", (n_obs,), torch.float),
            )
        }
        self.memory_ends = torch.zeros(shape, device=device, dtype=torch.bool) if track_memory else None
        self.mass = torch.zeros(shape, device=device)
        self.segment_lengths = torch.zeros(shape, device=device, dtype=torch.long)
        # Environment validity/boundaries already reside on CPU. Never copy sampled GPU indices back.
        self.ready = torch.zeros(shape, dtype=torch.bool)
        self.starts = torch.zeros(workers, agents, dtype=torch.long)
        self.lengths = torch.zeros_like(self.starts)
        self.learning_counts = torch.zeros_like(self.starts) if keep_episode_memory else None
        self.valid_count = 0
        self.max_mass = torch.ones((), device=device)
        self.cumulative = (torch.empty(self.mass.numel(), device=device, dtype=torch.float64)
                           if alpha > 0 else None)
        self.agents, self.capacity, self.length = agents, capacity, length
        self.alpha, self.eps = alpha, eps
        self.learn_offsets = torch.arange(length, device=device)
        if n_steps > 1 or keep_episode_memory:
            self.valid = torch.zeros(shape, device=device, dtype=torch.bool)
            self.latest_slots = torch.zeros(workers, device=device, dtype=torch.long)
            self.return_offsets = torch.arange(n_steps, device=device)

    def _finish(self, worker, selected):
        agents = selected.nonzero().flatten()
        if not agents.numel():
            return
        if self.keep_episode_memory:
            self.lengths[worker, agents] = torch.where(
                self.learning_counts[worker, agents] > 0, self.lengths[worker, agents], 0)
            self.learning_counts[worker, agents] = 0
            agents = agents[self.lengths[worker, agents] > 0]
            if not agents.numel():
                return
        slots = self.starts[worker, agents]
        self.ready[worker, slots, agents] = True
        self.valid_count += agents.numel()
        device_agents = agents.to(self.mass.device)
        device_slots = slots.to(self.mass.device)
        self.segment_lengths[worker, device_slots, device_agents] = self.lengths[worker, agents].to(self.mass.device)
        self.mass[worker, device_slots, device_agents] = self.max_mass
        self.lengths[worker, agents] = 0

    @torch.no_grad()
    def end_memory(self, worker, slot):
        """Close a collection window without making it an environment terminal."""
        # Timeout bootstrap uses the pre-reset final observation and its old memory.
        self.memory_ends[worker, slot] = (
            True if self.keep_episode_memory else
            ~(self.storage["dones"][worker, slot].bool()
              | self.storage["truncations"][worker, slot].bool()))
        self._finish(worker, self.lengths[worker] > 0)

    @torch.no_grad()
    def record(self, worker, slot, valid, ends, memory_ends=None):
        if memory_ends is not None and not self.keep_episode_memory:
            memory_ends = memory_ends & ~ends
        if self.memory_ends is not None:
            self.memory_ends[worker, slot] = (False if memory_ends is None else
                                             memory_ends.to(self.mass.device))
        if self.keep_episode_memory:
            # Episode boundaries stop TD returns, but not the recurrent context.
            ends = torch.zeros_like(ends) if memory_ends is None else memory_ends
        elif memory_ends is not None:
            ends = ends | memory_ends
        if self.n_steps > 1 or self.keep_episode_memory:
            self.valid[worker, slot] = valid.to(self.mass.device)
            self.latest_slots[worker] = slot
        if not self.keep_episode_memory:
            self._finish(worker, ~valid & (self.lengths[worker] > 0))
        self.valid_count -= int(self.ready[worker, slot].sum())
        self.ready[worker, slot].zero_()
        self.mass[worker, slot].zero_()
        self.segment_lengths[worker, slot].zero_()
        history_valid = torch.ones_like(valid) if self.keep_episode_memory else valid
        new = history_valid & (self.lengths[worker] == 0)
        self.starts[worker, new] = slot
        self.lengths[worker] += history_valid.long()
        if self.keep_episode_memory:
            self.learning_counts[worker] += valid.long()
        self._finish(worker, history_valid & (ends | (self.lengths[worker] == self.length)))

    @torch.no_grad()
    def sample(self, out, beta):
        count = out.numel() // self.length
        mass = self.mass.flatten()
        if self.alpha > 0:
            torch.cumsum(mass, 0, dtype=torch.float64, out=self.cumulative)
            total = self.cumulative[-1]
            draws = torch.rand(count, device=mass.device, dtype=torch.float64) * total
            draws.clamp_(max=torch.nextafter(total, torch.zeros_like(total)))
            anchors = torch.searchsorted(self.cumulative, draws, right=True)
        else:
            candidates = self.ready.flatten().nonzero().flatten()
            anchors = candidates[torch.randint(candidates.numel(), (count,))].to(mass.device)
        workers = anchors // (self.capacity * self.agents)
        agents = anchors % self.agents
        slots = anchors // self.agents % self.capacity
        lengths = self.segment_lengths.flatten()[anchors, None]
        mask = self.learn_offsets < lengths
        # Repeat the last valid transition for padding; never read overwritten/unwritten tails.
        times = slots[:, None] + torch.minimum(self.learn_offsets, lengths - 1)
        indices = ((workers * self.capacity * self.agents + agents)[:, None]
                   + times.remainder(self.capacity) * self.agents).flatten()
        if self.n_steps > 1:
            window_times = (times[..., None] + self.return_offsets) % self.capacity
            window_workers, window_agents = workers[:, None, None], agents[:, None, None]
            available = (self.latest_slots[workers, None] - times) % self.capacity + 1
            window_valid = self.valid[window_workers, window_times, window_agents]
            window_valid &= self.return_offsets < available[..., None]
            returns, steps = _n_step_returns(
                self.storage["rewards"][window_workers, window_times, window_agents],
                self.storage["dones"][window_workers, window_times, window_agents],
                self.storage["truncations"][window_workers, window_times, window_agents],
                window_valid, self.gamma,
            )
            final_times = (times + (steps - 1).clamp_min(0)) % self.capacity
            final_indices = ((workers * self.capacity * self.agents + agents)[:, None]
                             + final_times * self.agents).flatten()
        for name, storage in self.storage.items():
            key = (name if name in ("observations", "actions") else
                   ("next", "observations" if name == "next_observations" else name))
            if self.n_steps > 1 and name == "rewards":
                out[key].copy_(returns.flatten())
                continue
            read_indices = (final_indices if self.n_steps > 1
                            and name not in ("observations", "actions") else indices)
            torch.index_select(storage.flatten(0, 2), 0, read_indices, out=out[key])
        if self.n_steps > 1:
            out["next", "effective_n_steps"].copy_(steps.flatten())
        else:
            out["next", "effective_n_steps"].fill_(1)
        if self.keep_episode_memory:
            mask = mask & self.valid.flatten()[indices].reshape_as(mask)
        out["mask"] = mask.flatten()
        if self.memory_ends is not None:
            out["_memory_ends"] = self.memory_ends.flatten()[indices] & mask.flatten()
        if beta is not None:
            probabilities = (mass[anchors].double() / total if self.alpha > 0 else
                             torch.full((count,), 1 / self.valid_count, device=mass.device, dtype=torch.float64))
            out["weights"] = (self.valid_count * probabilities).pow(-beta).float().repeat_interleave(self.length)
        return out, anchors

    @torch.no_grad()
    def update(self, indices, errors, mask):
        # PPO-style aggregation: sum absolute TD residuals over the valid segment.
        priorities = (errors.float() * mask).reshape(-1, self.length).sum(1)
        mass = (priorities.clamp_min(0) + self.eps).pow(self.alpha)
        mass = torch.where(torch.isfinite(mass), mass, self.max_mass)
        self.max_mass.copy_(torch.maximum(self.max_mass, mass.max()))
        self.mass.flatten().scatter_reduce_(0, indices, mass, reduce="amax", include_self=False)


class EmpiricalNormalization(nn.Module):
    """Normalize mean and variance of values based on empirical values."""

    def __init__(self, shape, device, eps=1e-2, until=None):
        """Initialize EmpiricalNormalization module.

        Args:
            shape (int or tuple of int): Shape of input values except batch axis.
            eps (float): Small value for stability.
            until (int or None): If this arg is specified, the link learns input values until the sum of batch sizes
            exceeds it.
        """
        super().__init__()
        self.eps = eps
        self.until = until
        self.device = device
        self.register_buffer("_mean", torch.zeros(shape).unsqueeze(0).to(device))
        self.register_buffer("_var", torch.ones(shape).unsqueeze(0).to(device))
        self.register_buffer("_std", torch.ones(shape).unsqueeze(0).to(device))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long).to(device))

    @property
    def mean(self):
        return self._mean.squeeze(0).clone()

    @property
    def std(self):
        return self._std.squeeze(0).clone()

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, center: bool = True, update: bool = True
    ) -> torch.Tensor:
        if x.shape[1:] != self._mean.shape[1:]:
            raise ValueError(
                f"Expected input of shape (*,{self._mean.shape[1:]}), got {x.shape}"
            )

        if self.training and update:
            self.update(x)
        if center:
            return (x - self._mean) / (self._std + self.eps)
        else:
            return x / (self._std + self.eps)

    @torch.jit.unused
    def update(self, x):
        if self.until is not None and self.count >= self.until:
            return

        if dist.is_available() and dist.is_initialized():
            # Calculate global batch size arithmetically
            local_batch_size = x.shape[0]
            world_size = dist.get_world_size()
            global_batch_size = world_size * local_batch_size

            # Calculate the stats
            x_shifted = x - self._mean
            local_sum_shifted = torch.sum(x_shifted, dim=0, keepdim=True)
            local_sum_sq_shifted = torch.sum(x_shifted.pow(2), dim=0, keepdim=True)

            # Sync the stats across all processes
            stats_to_sync = torch.cat([local_sum_shifted, local_sum_sq_shifted], dim=0)
            dist.all_reduce(stats_to_sync, op=dist.ReduceOp.SUM)
            global_sum_shifted, global_sum_sq_shifted = stats_to_sync

            # Calculate the mean and variance of the global batch
            batch_mean_shifted = global_sum_shifted / global_batch_size
            batch_var = (
                global_sum_sq_shifted / global_batch_size - batch_mean_shifted.pow(2)
            )
            batch_mean = batch_mean_shifted + self._mean

        else:
            global_batch_size = x.shape[0]
            batch_mean = torch.mean(x, dim=0, keepdim=True)
            batch_var = torch.var(x, dim=0, keepdim=True, unbiased=False)

        self._update_moments(batch_mean, batch_var, global_batch_size)

    @torch.no_grad()
    def update_masked(self, x, mask):
        """Single-device masked statistics without dynamic nonzero/gather copies."""
        if self.until is not None and self.count >= self.until:
            return
        count = mask.sum()
        axes = tuple(range(mask.ndim))
        weights = mask.unsqueeze(-1)
        mean = (x * weights).sum(axes).unsqueeze(0) / count
        variance = ((x - mean).square() * weights).sum(axes).unsqueeze(0) / count
        self._update_moments(mean, variance, count)

    def _update_moments(self, batch_mean, batch_var, global_batch_size):
        new_count = self.count + global_batch_size

        # Update mean
        delta = batch_mean - self._mean
        self._mean.copy_(self._mean + delta * (global_batch_size / new_count))

        # Merge variance using the mean difference before updating self._mean.
        m_a = self._var * self.count
        m_b = batch_var * global_batch_size
        M2 = m_a + m_b + delta.pow(2) * (self.count * global_batch_size / new_count)
        self._var.copy_(M2 / new_count)
        self._std.copy_(self._var.sqrt())
        self.count.copy_(new_count)

    @torch.jit.unused
    def inverse(self, y):
        return y * (self._std + self.eps) + self._mean


class RewardNormalizer(nn.Module):
    def __init__(
        self,
        gamma: float,
        device: torch.device,
        g_max: float = 10.0,
        epsilon: float = 1e-8,
        num_envs: Optional[int] = None,
    ):
        super().__init__()
        self.register_buffer(
            "G", torch.zeros(1 if num_envs is None else num_envs, device=device)
        )  # running estimate of the discounted return
        self.register_buffer("G_r_max", torch.zeros(1, device=device))  # running-max
        self.G_rms = EmpiricalNormalization(shape=1, device=device)
        self.gamma = gamma
        self.g_max = g_max
        self.epsilon = epsilon

    def _scale_reward(self, rewards: torch.Tensor) -> torch.Tensor:
        var_denominator = self.G_rms.std[0] + self.epsilon
        min_required_denominator = self.G_r_max / self.g_max
        denominator = torch.maximum(var_denominator, min_required_denominator)

        return rewards / denominator

    def update_stats(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        env_ids: Optional[torch.Tensor] = None,
    ):
        previous = self.G if env_ids is None else self.G[env_ids]
        returns = self.gamma * (1 - dones) * previous + rewards
        if env_ids is None:
            self.G = returns
        else:
            self.G.index_copy_(0, env_ids, returns)
        self.G_rms.update(returns.view(-1, 1))

        local_max = torch.max(torch.abs(returns))

        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(local_max, op=dist.ReduceOp.MAX)

        self.G_r_max.copy_(torch.maximum(self.G_r_max, local_max))

    def forward(self, rewards: torch.Tensor) -> torch.Tensor:
        return self._scale_reward(rewards)


class PerTaskEmpiricalNormalization(nn.Module):
    """Normalize mean and variance of values based on empirical values for each task."""

    def __init__(
        self,
        num_tasks: int,
        shape: tuple,
        device: torch.device,
        eps: float = 1e-2,
        until: int = None,
    ):
        """
        Initialize PerTaskEmpiricalNormalization module.

        Args:
            num_tasks (int): The total number of tasks.
            shape (int or tuple of int): Shape of input values except batch axis.
            eps (float): Small value for stability.
            until (int or None): If specified, learns until the sum of batch sizes
                                 for a specific task exceeds this value.
        """
        super().__init__()
        if not isinstance(shape, tuple):
            shape = (shape,)
        self.num_tasks = num_tasks
        self.shape = shape
        self.eps = eps
        self.until = until
        self.device = device

        # Buffers now have a leading dimension for tasks
        self.register_buffer("_mean", torch.zeros(num_tasks, *shape).to(device))
        self.register_buffer("_var", torch.ones(num_tasks, *shape).to(device))
        self.register_buffer("_std", torch.ones(num_tasks, *shape).to(device))
        self.register_buffer(
            "count", torch.zeros(num_tasks, dtype=torch.long).to(device)
        )

    def forward(
        self, x: torch.Tensor, task_ids: torch.Tensor, center: bool = True
    ) -> torch.Tensor:
        """
        Normalize the input tensor `x` using statistics for the given `task_ids`.

        Args:
            x (torch.Tensor): Input tensor of shape [num_envs, *shape].
            task_ids (torch.Tensor): Tensor of task indices, shape [num_envs].
            center (bool): If True, center the data by subtracting the mean.
        """
        if x.shape[1:] != self.shape:
            raise ValueError(f"Expected input shape (*, {self.shape}), got {x.shape}")
        if x.shape[0] != task_ids.shape[0]:
            raise ValueError("Batch size of x and task_ids must match.")

        # Gather the stats for the tasks in the current batch
        # Reshape task_ids for broadcasting: [num_envs] -> [num_envs, 1, ...]
        view_shape = (task_ids.shape[0],) + (1,) * len(self.shape)
        task_ids_expanded = task_ids.view(view_shape).expand_as(x)

        mean = self._mean.gather(0, task_ids_expanded)
        std = self._std.gather(0, task_ids_expanded)

        if self.training:
            self.update(x, task_ids)

        if center:
            return (x - mean) / (std + self.eps)
        else:
            return x / (std + self.eps)

    @torch.jit.unused
    def update(self, x: torch.Tensor, task_ids: torch.Tensor):
        """Update running statistics for the tasks present in the batch."""
        unique_tasks = torch.unique(task_ids)

        for task_id in unique_tasks:
            if self.until is not None and self.count[task_id] >= self.until:
                continue

            # Create a mask to select data for the current task
            mask = task_ids == task_id
            x_task = x[mask]
            batch_size = x_task.shape[0]

            if batch_size == 0:
                continue

            # Update count for this task
            old_count = self.count[task_id].clone()
            new_count = old_count + batch_size

            # Update mean
            task_mean = self._mean[task_id]
            batch_mean = torch.mean(x_task, dim=0)
            delta = batch_mean - task_mean
            self._mean[task_id].copy_(task_mean + (batch_size / new_count) * delta)

            # Update variance using Chan's parallel algorithm
            if old_count > 0:
                batch_var = torch.var(x_task, dim=0, unbiased=False)
                m_a = self._var[task_id] * old_count
                m_b = batch_var * batch_size
                M2 = m_a + m_b + (delta**2) * (old_count * batch_size / new_count)
                self._var[task_id].copy_(M2 / new_count)
            else:
                # For the first batch of this task
                self._var[task_id].copy_(torch.var(x_task, dim=0, unbiased=False))

            self._std[task_id].copy_(torch.sqrt(self._var[task_id]))
            self.count[task_id].copy_(new_count)


class PerTaskRewardNormalizer(nn.Module):
    def __init__(
        self,
        num_tasks: int,
        gamma: float,
        device: torch.device,
        g_max: float = 10.0,
        epsilon: float = 1e-8,
    ):
        """
        Per-task reward normalizer, motivation comes from BRC (https://arxiv.org/abs/2505.23150v1)
        """
        super().__init__()
        self.num_tasks = num_tasks
        self.gamma = gamma
        self.g_max = g_max
        self.epsilon = epsilon
        self.device = device

        # Per-task running estimate of the discounted return
        self.register_buffer("G", torch.zeros(num_tasks, device=device))
        # Per-task running-max of the discounted return
        self.register_buffer("G_r_max", torch.zeros(num_tasks, device=device))
        # Use the new per-task normalizer for the statistics of G
        self.G_rms = PerTaskEmpiricalNormalization(
            num_tasks=num_tasks, shape=(1,), device=device
        )

    def _scale_reward(
        self, rewards: torch.Tensor, task_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Scales rewards using per-task statistics.

        Args:
            rewards (torch.Tensor): Reward tensor, shape [num_envs].
            task_ids (torch.Tensor): Task indices, shape [num_envs].
        """
        # Gather stats for the tasks in the batch
        std_for_batch = self.G_rms._std.gather(0, task_ids.unsqueeze(-1)).squeeze(-1)
        g_r_max_for_batch = self.G_r_max.gather(0, task_ids)

        var_denominator = std_for_batch + self.epsilon
        min_required_denominator = g_r_max_for_batch / self.g_max
        denominator = torch.maximum(var_denominator, min_required_denominator)

        # Add a small epsilon to the final denominator to prevent division by zero
        # in case g_r_max is also zero.
        return rewards / (denominator + self.epsilon)

    def update_stats(
        self, rewards: torch.Tensor, dones: torch.Tensor, task_ids: torch.Tensor
    ):
        """
        Updates the running discounted return and its statistics for each task.

        Args:
            rewards (torch.Tensor): Reward tensor, shape [num_envs].
            dones (torch.Tensor): Done tensor, shape [num_envs].
            task_ids (torch.Tensor): Task indices, shape [num_envs].
        """
        if not (rewards.shape == dones.shape == task_ids.shape):
            raise ValueError("rewards, dones, and task_ids must have the same shape.")

        # === Update G (running discounted return) ===
        # Gather the previous G values for the tasks in the batch
        prev_G = self.G.gather(0, task_ids)
        # Update G for each environment based on its own reward and done signal
        new_G = self.gamma * (1 - dones.float()) * prev_G + rewards
        # Scatter the updated G values back to the main buffer
        self.G.scatter_(0, task_ids, new_G)

        # === Update G_rms (statistics of G) ===
        # The update function handles the per-task logic internally
        self.G_rms.update(new_G.unsqueeze(-1), task_ids)

        # === Update G_r_max (running max of |G|) ===
        prev_G_r_max = self.G_r_max.gather(0, task_ids)
        # Update the max for each environment
        updated_G_r_max = torch.maximum(prev_G_r_max, torch.abs(new_G))
        # Scatter the new maxes back to the main buffer
        self.G_r_max.scatter_(0, task_ids, updated_G_r_max)

    def forward(self, rewards: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        """
        Normalizes rewards. During training, it also updates the running statistics.

        Args:
            rewards (torch.Tensor): Reward tensor, shape [num_envs].
            task_ids (torch.Tensor): Task indices, shape [num_envs].
        """
        return self._scale_reward(rewards, task_ids)


def cpu_state(sd):
    # Serialization must wait until CUDA-to-host copies are complete.
    return {k: v.detach().to("cpu") for k, v in sd.items()}


def save_params(
    global_step,
    actor,
    qnet,
    qnet_target,
    obs_normalizer,
    critic_obs_normalizer,
    args,
    save_path,
    agent_steps=None,
    full_args=None,
):
    """Save model parameters and training configuration to disk."""

    def get_ddp_state_dict(model):
        """Get state dict from model, handling DDP wrapper if present."""
        if hasattr(model, "module"):
            return model.module.state_dict()
        return model.state_dict()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    save_dict = {
        "actor_state_dict": cpu_state(get_ddp_state_dict(actor)),
        "qnet_state_dict": cpu_state(get_ddp_state_dict(qnet)),
        "qnet_target_state_dict": cpu_state(get_ddp_state_dict(qnet_target)),
        "obs_normalizer_state": (
            cpu_state(obs_normalizer.state_dict())
            if hasattr(obs_normalizer, "state_dict")
            else None
        ),
        "critic_obs_normalizer_state": (
            cpu_state(critic_obs_normalizer.state_dict())
            if hasattr(critic_obs_normalizer, "state_dict")
            else None
        ),
        "args": vars(args),  # Save all arguments
        "global_step": global_step,
        "agent_steps": agent_steps,
    }
    if full_args is not None:
        save_dict["full_args"] = full_args
    torch.save(save_dict, save_path, _use_new_zipfile_serialization=True)
    print(f"Saved parameters and configuration to {save_path}")


def get_ddp_state_dict(model):
    """Get state dict from model, handling DDP wrapper if present."""
    if hasattr(model, "module"):
        return model.module.state_dict()
    return model.state_dict()


def load_ddp_state_dict(model, state_dict):
    """Load state dict into model, handling DDP wrapper if present."""
    if hasattr(model, "module"):
        model.module.load_state_dict(state_dict)
    else:
        model.load_state_dict(state_dict)


@torch.no_grad()
def mark_step():
    # call this once per iteration *before* any compiled function
    torch.compiler.cudagraph_mark_step_begin()
