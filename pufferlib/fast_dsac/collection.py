"""SPiCED transition and recurrent collection adapters; no learner computation."""
import numpy as np
import torch
from tensordict import TensorDict
import pufferlib


class DriveTransitions:
    """Own outstanding actions by stable ID across native partial-worker recv."""

    def __init__(self, vecenv, device):
        self.vecenv = vecenv
        self.device = device
        self.num_agents = vecenv.num_agents
        self.n_obs = vecenv.single_observation_space.shape[0]
        self.n_act = vecenv.single_action_space.shape[0]
        self.receive_agents = vecenv.agents_per_batch
        self.agents_per_worker = self.num_agents // getattr(vecenv, "num_workers", 1)
        if self.num_agents % self.receive_agents:
            raise pufferlib.APIUsageError("Collection requires equal receive batches dividing the total agent count")
        self.receives_per_step = self.num_agents // self.receive_agents
        if vecenv.single_action_space.dtype != np.float32 or self.n_act != 3:
            raise pufferlib.APIUsageError("FastDSAC delta_local requires a float32 continuous action space of size 3")
        if not vecenv.driver_env.capture_transitions:
            raise pufferlib.APIUsageError("Drive transition side channel must be enabled")
        self.idm_references = getattr(vecenv.driver_env, "observation_schema", None) is not None
        self.dead = np.zeros(self.num_agents, dtype=bool)
        self.pending = np.zeros(self.num_agents, dtype=bool)
        self.previous_obs = torch.zeros((self.num_agents, self.n_obs), device=device)
        self.previous_actions = torch.zeros((self.num_agents, self.n_act), device=device)
        self.previous_valid = np.zeros(self.num_agents, dtype=bool)

    def _receive(self):
        observations, rewards, terminals, truncations, infos, ids, masks = self.vecenv.recv()
        ids = np.array(ids, dtype=np.int64, copy=True)
        if (ids.shape != (self.receive_agents,) or np.any((ids < 0) | (ids >= self.num_agents))
                or np.unique(ids).size != ids.size):
            raise pufferlib.APIUsageError("Worker returns require unique stable agent IDs within range")
        groups = ids.reshape(-1, self.agents_per_worker)
        if not np.array_equal(groups, groups[:, :1] // self.agents_per_worker * self.agents_per_worker
                              + np.arange(self.agents_per_worker)):
            raise pufferlib.APIUsageError("Collection requires complete ordered worker agent groups")
        # Native recv arrays can be shared views; own every tensor that survives send.
        observations = torch.as_tensor(np.array(observations, copy=True), device=self.device)
        return observations, np.array(rewards, copy=True), infos, ids, np.array(masks, dtype=bool, copy=True)

    def reset(self, seed):
        self.vecenv.async_reset(seed)
        self.observations, _, _, self.ids, masks = self._receive()
        self.dead.fill(False)
        self.pending.fill(False)
        self.masks = masks
        self.active = masks
        return self.observations

    def reset_memory_window(self, ids=None):
        """Reset PPO-style validity bookkeeping, without resetting the C environment."""
        if not hasattr(self, "masks"):
            raise pufferlib.APIUsageError("Reset collection before starting a memory window")
        if ids is None:
            self.dead.fill(False)
        else:
            self.dead[ids] = False
        self.active = self.masks & ~self.dead[self.ids]

    def step(self, policy_actions, *, policy_mean=None):
        if policy_actions.shape != (self.receive_agents, self.n_act):
            raise pufferlib.APIUsageError("Policy action shape differs from the current vector batch")
        mean_array = None
        if policy_mean is not None:
            if policy_mean.shape != policy_actions.shape or not torch.isfinite(policy_mean).all():
                raise pufferlib.APIUsageError("Policy mean must match the finite current action batch")
            if not getattr(self.vecenv, "supports_policy_mean", False):
                raise pufferlib.APIUsageError("Vector environment does not accept policy means")
            mean_array = policy_mean.detach().float().cpu().numpy()
        # The stable-ID bank owns the pending action before another policy call.
        policy_actions = policy_actions.detach().float()
        sent = torch.as_tensor(self.ids, device=self.device)
        self.previous_obs[sent] = self.observations
        self.previous_actions[sent] = policy_actions
        self.previous_valid[self.ids] = self.active
        self.pending[self.ids] = True
        executed = np.clip(
            policy_actions.cpu().numpy(),
            self.vecenv.single_action_space.low, self.vecenv.single_action_space.high,
        )
        if mean_array is None:
            self.vecenv.send(executed)
        else:
            self.vecenv.send(executed, policy_mean=mean_array)
        observations, rewards, infos, ids, masks = self._receive()
        ready = self.pending[ids].copy()
        valid = self.previous_valid[ids] & masks & ready
        id_to_row = np.full(self.num_agents, -1, dtype=np.int64)
        id_to_row[ids] = np.arange(ids.size)
        terminated = np.zeros(ids.size, dtype=bool)
        truncated = np.zeros(ids.size, dtype=bool)
        final_valid = np.zeros(ids.size, dtype=bool)
        covered = np.zeros(ids.size, dtype=bool)
        next_observations = observations.clone()
        reference_values = {}
        if self.idm_references:
            reference_values = {name: np.zeros((ids.size, width), dtype=np.float32)
                                for name, width in (("idm_reference", 3), ("idm_weights", 2), ("idm_frame", 1))}
        environment_infos = []
        for info in infos:
            transition = info.get("_spiced_transition") if isinstance(info, dict) else None
            if transition is None:
                environment_infos.append(info)
                continue
            start, count = transition["offset"], transition["count"]
            end = start + count
            if start < 0 or end > self.num_agents or count <= 0:
                raise pufferlib.APIUsageError("Overlapping or out-of-range Drive transition offsets")
            # Vector metadata offsets name stable agent IDs, not receive row positions.
            metadata_rows = id_to_row[start:end]
            if (metadata_rows < 0).any() or covered[metadata_rows].any():
                raise pufferlib.APIUsageError("Transition metadata must belong to the returned worker IDs exactly once")
            covered[metadata_rows] = True
            if self.idm_references:
                source = transition.get("idm_reference")
                if not isinstance(source, dict):
                    raise pufferlib.APIUsageError("IDM transition is missing its source-observation reference")
                for field, key, width in (("idm_reference", "actions", 3), ("idm_weights", "weights", 2), ("idm_frame", "frames", 1)):
                    value = np.asarray(source[key])
                    if width == 1: value = value[:, None]
                    if value.shape != (count, width) or not np.isfinite(value).all():
                        raise pufferlib.APIUsageError("IDM reference shape/values differ from its transition")
                    if key == "weights" and np.any((value < 0) | (value > 1)):
                        raise pufferlib.APIUsageError("IDM gates must be in [0,1]")
                    reference_values[field][metadata_rows] = value
            terminal_flags = np.asarray(transition["terminals"], dtype=bool)
            truncation_flags = np.asarray(transition["truncations"], dtype=bool)
            if terminal_flags.shape != (count,) or truncation_flags.shape != (count,):
                raise pufferlib.APIUsageError("Transition flags differ from the declared agent count")
            terminated[metadata_rows] = terminal_flags
            truncated[metadata_rows] = truncation_flags
            local_indices = np.asarray(transition["final_indices"], dtype=np.int64)
            final_values = np.asarray(transition["final_observations"])
            if (local_indices.ndim != 1 or np.any((local_indices < 0) | (local_indices >= count))
                    or np.unique(local_indices).size != local_indices.size):
                raise pufferlib.APIUsageError("Final observation indices are invalid or duplicated")
            if final_values.shape != (local_indices.size, self.n_obs):
                raise pufferlib.APIUsageError("Final observations differ from the declared index/observation shape")
            indices = id_to_row[start + local_indices]
            final_valid[indices] = True
            if indices.size:
                next_observations[torch.as_tensor(indices, device=self.device)] = torch.as_tensor(
                    final_values, device=self.device,
                )
        if not covered[ready].all():
            raise pufferlib.APIUsageError("Drive did not provide complete transition metadata")
        if np.any(valid & truncated & ~terminated & ~final_valid):
            raise pufferlib.APIUsageError("A bootstrap timeout is missing its pre-reset final observation")
        self.dead[ids] |= terminated
        self.dead[ids] &= ~truncated
        self.observations, self.ids = observations, ids
        self.masks = masks
        self.active = masks & ~self.dead[ids]
        # Initial reset observations have no action/reward pair and never enter replay.
        order = np.argsort(ids)
        order = order[ready[order]]
        self.transition_ids = ids[order]
        returned = torch.as_tensor(self.transition_ids, device=self.device)
        selected = torch.as_tensor(order, device=self.device)
        # Preserve the native bootstrap expression: true terminal wins over world reset.
        data = TensorDict({
            "observations": self.previous_obs[returned],
            "actions": self.previous_actions[returned],
            "next": {
                "observations": next_observations[selected],
                "rewards": torch.as_tensor(rewards[order], device=self.device).float().clamp(-1, 1),
                "dones": torch.as_tensor((terminated | truncated)[order], device=self.device).long(),
                "truncations": torch.as_tensor((truncated & ~terminated)[order], device=self.device).long(),
            },
        }, batch_size=[order.size], device=self.device)
        for name, value in reference_values.items():
            data[name] = torch.as_tensor(value[order], device=self.device)
        self.pending[ids] = False
        self.last_environment_infos = environment_infos
        self.last_raw_rewards = rewards
        self.last_valid_count = int(np.count_nonzero(valid[order]))
        self.last_idm_counts = {}
        if self.idm_references:
            eligible = reference_values['idm_weights'][order][valid[order]]
            self.last_idm_counts = dict(eligible=len(eligible),
                longitudinal_active=int(np.count_nonzero(eligible[:, 0] > 0)),
                lateral_active=int(np.count_nonzero(eligible[:, 1] > 0)),
                longitudinal_weight_sum=float(eligible[:, 0].sum()),
                lateral_weight_sum=float(eligible[:, 1].sum()))
        self.last_cpu_events = (torch.from_numpy(valid[order]),
                                torch.from_numpy((terminated | truncated)[order]))
        return data, torch.as_tensor(valid[order], device=self.device)


class RecurrentCollector:
    def __init__(self, transitions: DriveTransitions, hidden_size, *, sequence_length=32,
                 memory_window_agent_steps=524288, timeout_bootstrap="ppo_proxy"):
        if type(hidden_size) is not int or hidden_size <= 0:
            raise pufferlib.APIUsageError("Recurrent hidden size must be a positive integer")
        if (type(sequence_length) is not int or sequence_length <= 0
                or type(memory_window_agent_steps) is not int or memory_window_agent_steps <= 0):
            raise pufferlib.APIUsageError("Memory row length and observation-slot window must be positive integers")
        if (memory_window_agent_steps < transitions.agents_per_worker * sequence_length
                or memory_window_agent_steps % (transitions.agents_per_worker * sequence_length)):
            raise pufferlib.APIUsageError("Memory windows must contain complete worker BPTT rows")
        if timeout_bootstrap not in ("ppo_proxy", "final_observation"):
            raise pufferlib.APIUsageError("Unknown timeout bootstrap mode")
        self.transitions = transitions
        self.num_agents = transitions.num_agents
        self.hidden_size = hidden_size
        self.device = torch.device(transitions.device)
        self.sequence_length = sequence_length
        self.memory_window_agent_steps = memory_window_agent_steps
        self.timeout_bootstrap = timeout_bootstrap
        # Stable global ID banks, not receive-order state arrays.
        self.h = torch.zeros(self.num_agents, hidden_size, dtype=torch.float32, device=self.device)
        # Canonicalize unindexed cuda/cpu requests to the allocated bank device.
        self.device = self.h.device
        self.c = torch.zeros_like(self.h)
        self.ready = False

    @torch.no_grad()
    def reset(self, seed):
        observations = self.transitions.reset(seed)
        self.h.zero_()
        self.c.zero_()
        self.window_id = self.window_steps = self.window_slots = self.total_steps = 0
        self.last_window_slots = 0
        workers = self.num_agents // self.transitions.agents_per_worker
        self.worker_steps = np.zeros(workers, dtype=np.int64)
        self.worker_windows = np.zeros(workers, dtype=np.int64)
        self.worker_positions = np.zeros(workers, dtype=np.int64)
        self.pending_steps = np.zeros(workers, dtype=np.int64)
        self.pending_windows = np.zeros(workers, dtype=np.int64)
        self.pending_positions = np.zeros(workers, dtype=np.int64)
        self.reset_pending = np.zeros(workers, dtype=bool)
        self.ready = True
        return observations

    @torch.no_grad()
    def step(self, policy, *, with_policy_mean=False):
        if not self.ready:
            raise pufferlib.APIUsageError("Reset recurrent collection before stepping")
        if with_policy_mean and not getattr(self.transitions.vecenv, "supports_policy_mean", False):
            raise pufferlib.APIUsageError("Vector environment does not accept policy means")
        ids = torch.as_tensor(self.transitions.ids, device=self.device, dtype=torch.long)
        state = (self.h.index_select(0, ids), self.c.index_select(0, ids))
        # All slots advance memory, including dead/invalid learning context.
        result = policy(self.transitions.observations, state)
        if with_policy_mean:
            actions, next_state, policy_mean = result
            if (policy_mean.shape != actions.shape or policy_mean.device != self.device
                    or not torch.isfinite(policy_mean).all()):
                raise pufferlib.APIUsageError("Recurrent policy mean shape/device/values differ from collection")
        else:
            actions, next_state = result
            policy_mean = None
        count = self.transitions.receive_agents
        if actions.shape != (count, self.transitions.n_act) or actions.device != self.device:
            raise pufferlib.APIUsageError("Recurrent policy action shape/device differs from collection")
        if len(next_state) != 2 or any(value.shape != (count, self.hidden_size)
                                     or value.device != self.device or not value.is_floating_point()
                                     for value in next_state):
            raise pufferlib.APIUsageError("Recurrent policy must return floating h/c with shape [agents, hidden]")
        for bank, value in zip((self.h, self.c), next_state):
            bank.index_copy_(0, ids, value.float())
        width = self.transitions.agents_per_worker
        workers = self.transitions.ids[::width] // width
        self.pending_steps[workers] = self.worker_steps[workers]
        self.pending_windows[workers] = self.worker_windows[workers]
        self.pending_positions[workers] = self.worker_positions[workers]
        self.worker_steps[workers] += 1
        self.worker_positions[workers] += 1
        finished = self.worker_positions[workers] % self.sequence_length == 0
        self.window_slots += int(finished.sum()) * width * self.sequence_length
        if with_policy_mean:
            data, valid = self.transitions.step(actions, policy_mean=policy_mean)
        else:
            data, valid = self.transitions.step(actions)
        if self.timeout_bootstrap == "ppo_proxy":
            # Keep actual collector observations; only the TD successor uses A instead of B/C.
            timeout = data["next"]["truncations"].bool()
            data["next"]["observations"] = torch.where(
                timeout[:, None], data["observations"], data["next"]["observations"],
            )
        self.total_steps += 1
        self.window_steps += 1
        closes_window = self.window_slots >= self.memory_window_agent_steps
        if closes_window:
            self.last_window_slots = self.window_slots
            self.h.zero_()
            self.c.zero_()
            self.reset_pending.fill(True)
            self.window_id += 1
            self.window_steps = self.window_slots = 0
        # A late worker's outstanding transition still belongs to its old window.
        # Close it on arrival, before that worker's next action uses zero memory.
        transition_workers = self.transitions.transition_ids[::width] // width
        # Control metadata stays on CPU, once per worker rather than per agent.
        # Snapshot before clearing reset_pending for the newly received workers.
        self.last_worker_metadata = {
            int(worker): (int(self.pending_steps[worker]), int(self.pending_windows[worker]),
                          int(self.pending_positions[worker]), bool(self.reset_pending[worker]),
                          int(self.timeout_bootstrap == "final_observation"))
            for worker in transition_workers}
        returned_workers = self.transitions.ids[::width] // width
        reset_workers = returned_workers[self.reset_pending[returned_workers]]
        self.worker_windows[reset_workers] += 1
        self.worker_positions[reset_workers] = 0
        self.reset_pending[reset_workers] = False
        reset_ids = (reset_workers[:, None] * width + np.arange(width)).ravel()
        self.transitions.reset_memory_window(reset_ids)
        return data, valid
