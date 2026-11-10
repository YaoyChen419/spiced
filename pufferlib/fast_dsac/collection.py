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
        self.dead = np.zeros(self.num_agents, dtype=bool)
        self.pending = np.zeros(self.num_agents, dtype=bool)
        self.previous_obs = torch.zeros((self.num_agents, self.n_obs), device=device)
        self.previous_actions = torch.zeros((self.num_agents, self.n_act), device=device)
        self.previous_valid = np.zeros(self.num_agents, dtype=bool)
        self.capture_world_model = bool(getattr(vecenv.driver_env, "capture_world_model", False))
        if self.capture_world_model:
            self.previous_executed_actions = torch.zeros_like(self.previous_actions)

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
        # Current-observation metadata is distinct from the preceding transition.
        self.planning_context = None
        if not self.capture_world_model:
            return observations, np.array(rewards, copy=True), infos, ids, np.array(masks, dtype=bool, copy=True)
        kept_infos = []
        covered = np.zeros(ids.size, dtype=bool)
        id_to_row = np.full(self.num_agents, -1, dtype=np.int64)
        id_to_row[ids] = np.arange(ids.size)
        current = dict(scene=np.zeros(ids.size, np.int64), state=np.zeros((ids.size, 14), np.float32),
                       generation=np.zeros(ids.size, np.int64), step=np.zeros(ids.size, np.int64))
        found = False
        for info in infos:
            fields = info.get("_spiced_current") if isinstance(info, dict) else None
            if fields is None:
                kept_infos.append(info)
                continue
            found = True
            start, count = fields["offset"], fields["count"]
            if count <= 0 or start < 0 or start + count > self.num_agents:
                raise pufferlib.APIUsageError("Invalid current planning-state offsets")
            rows = id_to_row[start:start + count]
            if (rows < 0).any() or covered[rows].any():
                raise pufferlib.APIUsageError("Current planning states must match returned stable IDs exactly once")
            covered[rows] = True
            for key, target in current.items():
                value = np.asarray(fields.get(key))
                if value.shape != (count, *target.shape[1:]) or value.dtype != target.dtype:
                    raise pufferlib.APIUsageError("Invalid current planning " + key)
                target[rows] = value + start if key == "scene" else value
            remainder = {key: value for key, value in info.items() if key != "_spiced_current"}
            if remainder:
                kept_infos.append(remainder)
        if found:
            if not covered.all():
                raise pufferlib.APIUsageError("Incomplete current planning states")
            self.planning_context = TensorDict(
                {key: torch.as_tensor(value, device=self.device) for key, value in current.items()},
                batch_size=[ids.size], device=self.device)
        infos = kept_infos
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

    def step(self, policy_actions):
        if policy_actions.shape != (self.receive_agents, self.n_act):
            raise pufferlib.APIUsageError("Policy action shape differs from the current vector batch")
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
        if self.capture_world_model:
            self.previous_executed_actions[sent] = torch.as_tensor(executed, device=self.device, dtype=torch.float32)
        self.vecenv.send(executed)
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
        environment_infos = []
        wm_rows = None
        model_indices = getattr(self, "model_indices", None)
        self.model_data = None
        if self.capture_world_model:
            if model_indices is None:
                wm_order = np.arange(ids.size)
            else:
                workers = np.unique(ids[ready] // self.agents_per_worker)
                chosen_ids = (workers[:, None] * self.agents_per_worker + model_indices[workers]).ravel()
                wm_order = id_to_row[chosen_ids]
            wm_lookup = np.full(ids.size, -1, dtype=np.int64)
            wm_lookup[wm_order] = np.arange(wm_order.size)
            wm_rows = dict(next_observations=np.zeros((wm_order.size, self.n_obs), np.float32),
                           scene=np.zeros(wm_order.size, np.int64), states=np.zeros((wm_order.size, 2, 13), np.float32),
                           events=np.zeros((wm_order.size, 3), np.uint8),
                           generation=np.zeros(wm_order.size, np.int64), step=np.zeros(wm_order.size, np.int64))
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
            if wm_rows is not None:
                wm = transition.get("world_model")
                if not isinstance(wm, dict):
                    raise pufferlib.APIUsageError("Missing world-model transition metadata")
                model_rows = wm_lookup[metadata_rows]
                owned = model_rows >= 0
                for key, target in wm_rows.items():
                    value = np.asarray(wm.get(key))
                    if value.shape != (count, *target.shape[1:]) or value.dtype != target.dtype:
                        raise pufferlib.APIUsageError("Invalid world-model " + key)
                    target[model_rows[owned]] = value[owned] + start if key == "scene" else value[owned]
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
        if wm_rows is not None:
            model_order = order if model_indices is None else wm_order
            model_ids = torch.as_tensor(ids[model_order], device=self.device)
            wm = {key: torch.as_tensor(value[order] if model_indices is None else value, device=self.device)
                  for key, value in wm_rows.items()}
            wm["executed_actions"] = self.previous_executed_actions[model_ids]
            wm["actual_delta"] = wm["states"][:, 1, 5:8].clone()
            wm["terminated"] = torch.as_tensor(terminated[model_order], device=self.device)
            wm["truncated"] = torch.as_tensor(truncated[model_order], device=self.device)
            wm["agent_id"] = model_ids
            wm["valid"] = torch.as_tensor((ready & masks)[model_order], device=self.device) & ~(wm["states"][:, 0, 8:11].bool().any(-1))
            # Kept separate from the existing TD fields, including ppo_proxy rewrites.
            if model_indices is None:
                data["world_model"] = TensorDict(wm, batch_size=[order.size], device=self.device)
            else:
                self.model_data = TensorDict(dict(observations=self.previous_obs[model_ids],
                    actions=self.previous_actions[model_ids], world_model=wm), batch_size=[model_order.size], device=self.device)
                self.model_ids = ids[model_order]
        self.pending[ids] = False
        self.last_environment_infos = environment_infos
        self.last_raw_rewards = rewards
        self.last_valid_count = int(np.count_nonzero(valid[order]))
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
    def step(self, policy):
        if not self.ready:
            raise pufferlib.APIUsageError("Reset recurrent collection before stepping")
        ids = torch.as_tensor(self.transitions.ids, device=self.device, dtype=torch.long)
        state = (self.h.index_select(0, ids), self.c.index_select(0, ids))
        # All slots advance memory, including dead/invalid learning context.
        actions, next_state = policy(self.transitions.observations, state)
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
        if self.transitions.capture_world_model:
            clocks = [self.last_worker_metadata[int(worker)] for worker in transition_workers]
            # Async startup can return only unpaired reset observations.
            # Preserve [0,5] for that legal empty batch, without skipping clocks/resets.
            clocks = torch.as_tensor(clocks, dtype=torch.long, device=self.device).reshape(-1, 5)
            model_data = self.transitions.model_data
            if model_data is None:
                model_data = data
                count = width
            else:
                count = self.transitions.model_indices.shape[1]
            clocks = clocks.repeat_interleave(count, dim=0)
            model_data["world_model", "collection_step"] = clocks[:, 0].long()
            model_data["world_model", "memory_window"] = clocks[:, 1].long()
            model_data["world_model", "memory_position"] = clocks[:, 2].long()
            model_data["world_model", "memory_end"] = clocks[:, 3].bool()
        return data, valid
