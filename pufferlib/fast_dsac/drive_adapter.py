"""SPiCED vector-to-transition interface; no FastDSAC computation lives here."""
import numpy as np
import torch
from tensordict import TensorDict

import pufferlib


class DriveTransitions:
    """Own transition data across send/recv; 1C uses full-vector logical steps."""

    def __init__(self, vecenv, device):
        self.vecenv = vecenv
        self.device = device
        self.num_agents = vecenv.num_agents
        self.n_obs = vecenv.single_observation_space.shape[0]
        self.n_act = vecenv.single_action_space.shape[0]
        if vecenv.agents_per_batch != self.num_agents:
            raise pufferlib.APIUsageError("1C requires full-vector batches; partial async budget mapping is pending 1D")
        if vecenv.single_action_space.dtype != np.float32 or self.n_act != 3:
            raise pufferlib.APIUsageError("FastDSAC delta_local requires a float32 continuous action space of size 3")
        if not vecenv.driver_env.capture_transitions:
            raise pufferlib.APIUsageError("Drive transition side channel must be enabled")
        self.dead = np.zeros(self.num_agents, dtype=bool)

    def _receive(self):
        observations, rewards, terminals, truncations, infos, ids, masks = self.vecenv.recv()
        ids = np.array(ids, dtype=np.int64, copy=True)
        if not np.array_equal(np.sort(ids), np.arange(self.num_agents)):
            raise pufferlib.APIUsageError("A logical FastDSAC step must return each agent ID exactly once")
        # Native recv arrays can be shared views; own every tensor that survives send.
        observations = torch.as_tensor(np.array(observations, copy=True), device=self.device)
        return observations, np.array(rewards, copy=True), infos, ids, np.array(masks, dtype=bool, copy=True)

    def reset(self, seed):
        self.vecenv.async_reset(seed)
        self.observations, _, _, self.ids, masks = self._receive()
        self.dead.fill(False)
        self.active = masks
        return self.observations

    def step(self, policy_actions):
        if policy_actions.shape != (self.num_agents, self.n_act):
            raise pufferlib.APIUsageError("Policy action shape differs from the current vector batch")
        previous_obs = self.observations
        previous_ids = self.ids
        previous_valid = self.active.copy()
        policy_actions = policy_actions.detach().float().clone()
        executed = np.clip(
            policy_actions.cpu().numpy(),
            self.vecenv.single_action_space.low, self.vecenv.single_action_space.high,
        )
        self.vecenv.send(executed)
        observations, rewards, infos, ids, masks = self._receive()
        order = np.argsort(previous_ids)[ids]
        rows = torch.as_tensor(order, device=self.device)
        valid = previous_valid[order] & masks
        terminated = np.zeros(self.num_agents, dtype=bool)
        truncated = np.zeros(self.num_agents, dtype=bool)
        final_valid = np.zeros(self.num_agents, dtype=bool)
        covered = np.zeros(self.num_agents, dtype=bool)
        next_observations = observations.clone()
        environment_infos = []
        for info in infos:
            transition = info.get("_spiced_transition") if isinstance(info, dict) else None
            if transition is None:
                environment_infos.append(info)
                continue
            start, count = transition["offset"], transition["count"]
            end = start + count
            if start < 0 or end > self.num_agents or count <= 0 or covered[start:end].any():
                raise pufferlib.APIUsageError("Overlapping or out-of-range Drive transition offsets")
            covered[start:end] = True
            terminated[start:end] = transition["terminals"]
            truncated[start:end] = transition["truncations"]
            local_indices = np.asarray(transition["final_indices"], dtype=np.int64)
            if np.any((local_indices < 0) | (local_indices >= count)):
                raise pufferlib.APIUsageError("Final observation indices are out of range")
            indices = start + local_indices
            final_valid[indices] = True
            if indices.size:
                next_observations[torch.as_tensor(indices, device=self.device)] = torch.as_tensor(
                    transition["final_observations"], device=self.device,
                )
        if not covered.all():
            raise pufferlib.APIUsageError("Drive did not provide complete transition metadata")
        if np.any(valid & truncated & ~terminated & ~final_valid):
            raise pufferlib.APIUsageError("A bootstrap timeout is missing its pre-reset final observation")
        self.dead[ids] |= terminated
        self.dead[ids] &= ~truncated
        self.observations, self.ids = observations, ids
        self.active = masks & ~self.dead[ids]
        # Preserve the native bootstrap expression: true terminal wins over world reset.
        data = TensorDict({
            "observations": previous_obs[rows],
            "actions": policy_actions[rows],
            "next": {
                "observations": next_observations,
                "rewards": torch.as_tensor(rewards, device=self.device).float().clamp(-1, 1),
                "dones": torch.as_tensor(terminated | truncated, device=self.device).long(),
                "truncations": torch.as_tensor(truncated & ~terminated, device=self.device).long(),
            },
        }, batch_size=[self.num_agents], device=self.device)
        # Store each row at its stable agent ID, independent of receive ordering.
        stable = torch.as_tensor(np.argsort(ids), device=self.device)
        self.last_environment_infos = environment_infos
        self.last_raw_rewards = rewards
        return data[stable], torch.as_tensor(valid[np.argsort(ids)], device=self.device)
