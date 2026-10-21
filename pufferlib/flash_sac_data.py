"""SPiCED sampling/replay contracts for FlashSAC; no learner or policy changes."""
import numpy as np

TRANSITION_KEY = "_replay_transition"


class FlashSACCollector:
    """Pair asynchronous results by global agent ID, keeping context and loss masks separate."""

    def __init__(self, vecenv):
        self.vecenv = vecenv
        n = vecenv.num_agents
        self._observations = np.empty((n, *vecenv.single_observation_space.shape), np.float32)
        self._actions = np.empty((n, *vecenv.single_action_space.shape), np.float32)
        self._pending = np.zeros(n, bool)
        self._dead = np.zeros(n, bool)
        self._memory_starts = np.ones(n, bool)
        self._sent_memory_starts = np.zeros(n, bool)
        self._can_send = False
        self.observations = self.agent_ids = self.transitions = None

    def reset(self, seed=42):
        self._pending.fill(False)
        self._dead.fill(False)
        self.begin_collection()
        self.vecenv.async_reset(seed)
        self._can_send = False
        return self.recv()

    def begin_collection(self):
        # Called at the original collection-window boundary, never on done or a replay cut.
        self._memory_starts.fill(True)

    @property
    def memory_starts(self):
        return self._memory_starts[self.agent_ids].copy()

    def send(self, actions):
        if not self._can_send:
            raise RuntimeError("Receive observations before sending actions")
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (len(self.agent_ids), *self.vecenv.single_action_space.shape):
            raise ValueError("Actions do not match the received agent batch")
        if not np.isfinite(actions).all() or (np.abs(actions) > 1).any():
            raise ValueError("Replay requires finite normalized continuous actions")
        ids = self.agent_ids
        self._observations[ids] = self.observations
        self._actions[ids] = actions
        self._sent_memory_starts[ids] = self._memory_starts[ids]
        self._memory_starts[ids] = False
        self._pending[ids] = True
        self.vecenv.send(np.ascontiguousarray(actions))
        self._can_send = False

    def recv(self):
        if self._can_send:
            raise RuntimeError("Send actions before receiving another batch")
        obs, rewards, terminals, truncated, infos, ids, mask = self.vecenv.recv()
        ids = np.asarray(ids, dtype=np.int64).copy()
        if (ids < 0).any() or (ids >= len(self._pending)).any() or len(np.unique(ids)) != len(ids):
            raise ValueError("Invalid or duplicate global agent IDs")
        obs = np.asarray(obs, dtype=np.float32).copy()
        terminals = np.asarray(terminals, dtype=bool).copy()
        truncated = np.asarray(truncated, dtype=bool).copy()
        ready = self._pending[ids] & np.asarray(mask, dtype=bool)
        next_obs = obs.copy()
        covered = np.zeros(len(ids), bool)
        self.infos = []
        for info in infos:
            metadata = info.get(TRANSITION_KEY)
            if metadata is None:
                self.infos.append(info)
                continue
            start, count = int(metadata.get("offset", 0)), int(metadata["count"])
            end = start + count
            indices = np.asarray(metadata["indices"], dtype=np.int64)
            if start < 0 or end > len(ids) or (indices < 0).any() or (indices >= count).any():
                raise ValueError("Replay metadata is outside its received batch")
            values = np.asarray(metadata["observations"], dtype=np.float32)
            if values.shape != (len(indices), *obs.shape[1:]):
                raise ValueError("Final observations have the wrong shape")
            if "terminals" in metadata:
                restored = np.asarray(metadata["terminals"], dtype=bool)
                if restored.shape != (count,):
                    raise ValueError("Original terminal flags have the wrong shape")
                terminals[start:end] = restored
            next_obs[start + indices] = values
            covered[start + indices] = True
            visible = {k: v for k, v in info.items() if k != TRANSITION_KEY}
            if visible:
                self.infos.append(visible)
        if np.any(ready & truncated & ~covered):
            raise RuntimeError("Truncated transition is missing its pre-reset observation")
        rows = np.flatnonzero(ready)
        agent_ids = ids[rows]
        raw_rewards = np.asarray(rewards, dtype=np.float32)[rows].copy()
        self.transitions = dict(
            agent_ids=agent_ids,
            observations=self._observations[agent_ids].copy(),
            actions=self._actions[agent_ids].copy(),
            raw_rewards=raw_rewards,
            rewards=np.clip(raw_rewards, -1, 1),
            next_observations=next_obs[rows].copy(),
            terminated=terminals[rows].copy(),
            truncated=truncated[rows].copy(),
            valid=(~self._dead[agent_ids]).copy(),
            memory_starts=self._sent_memory_starts[agent_ids].copy(),
        )
        # Terminal step remains valid. A world reset starts a live vehicle slot,
        # but does not reset its LSTM: that follows begin_collection().
        self._dead[agent_ids] |= terminals[rows]
        self._dead[agent_ids] &= ~truncated[rows]
        self._pending[ids] = False
        self.observations, self.agent_ids = obs, ids
        self._can_send = True
        return self.transitions

    def close(self):
        self.vecenv.close()


class SequenceReplay:
    """Bounded per-agent context rings with zero-state training fragments.

    Done ends a TD chain, not a memory fragment. Actual post-done observations
    remain context; only valid positions enter the loss. No learned embeddings,
    stored hidden states, burn-in, or extra episode prefixes are introduced.
    """

    def __init__(self, num_agents, capacity_steps, observation_shape, action_shape, length=32):
        if num_agents < 1 or length < 1 or capacity_steps < length:
            raise ValueError("Replay needs positive agents/length and capacity_steps >= length")
        self.num_agents, self.capacity, self.length = num_agents, capacity_steps, length
        shape = (capacity_steps, num_agents)
        self.storage = {
            name: np.empty((*shape, *features), dtype=dtype)
            for name, features, dtype in (
                ("observations", observation_shape, np.float32),
                ("next_observations", observation_shape, np.float32),
                ("actions", action_shape, np.float32),
                ("rewards", (), np.float32),
                ("terminated", (), bool), ("truncated", (), bool),
                ("valid", (), bool), ("memory_starts", (), bool),
            )
        }
        self._owner = np.full(shape, -1, np.int64)
        self._ready = np.zeros(shape, bool)
        self._segment_lengths = np.zeros(shape, np.int64)
        self._position = np.zeros(num_agents, np.int64)
        self._start = np.zeros(num_agents, np.int64)
        self._length = np.zeros(num_agents, np.int64)
        self._valid_count = np.zeros(num_agents, np.int64)

    @property
    def ready_count(self):
        return int(self._ready.sum())

    @property
    def allocated_bytes(self):
        arrays = list(self.storage.values()) + [
            self._owner, self._ready, self._segment_lengths, self._position,
            self._start, self._length, self._valid_count,
        ]
        return sum(a.nbytes for a in arrays)

    def _finish(self, ids):
        ids = ids[self._length[ids] > 0]
        starts = self._start[ids]
        self._segment_lengths[starts, ids] = self._length[ids]
        self._ready[starts, ids] = self._valid_count[ids] > 0
        self._length[ids] = 0
        self._valid_count[ids] = 0

    def add(self, batch):
        ids = np.asarray(batch["agent_ids"], dtype=np.int64)
        if not len(ids):
            return
        if (ids < 0).any() or (ids >= self.num_agents).any() or len(np.unique(ids)) != len(ids):
            raise ValueError("Replay add requires unique global agent IDs")
        for name, target in self.storage.items():
            if np.shape(batch[name]) != (len(ids), *target.shape[2:]):
                raise ValueError(f"Replay field {name} has the wrong shape")
        # A real collection boundary closes a partial fragment; done never does.
        self._finish(ids[np.asarray(batch["memory_starts"], dtype=bool)])
        slots = self._position[ids] % self.capacity
        old_owner = self._owner[slots, ids]
        overwritten = old_owner >= 0
        owners, agents = old_owner[overwritten], ids[overwritten]
        distances = (slots[overwritten] - owners) % self.capacity
        touched = distances < self._segment_lengths[owners, agents]
        self._ready[owners[touched], agents[touched]] = False
        new = self._length[ids] == 0
        self._start[ids[new]] = slots[new]
        self._owner[slots, ids] = self._start[ids]
        for name, target in self.storage.items():
            target[slots, ids] = batch[name]
        self._position[ids] += 1
        self._length[ids] += 1
        self._valid_count[ids] += np.asarray(batch["valid"], dtype=bool)
        self._finish(ids[self._length[ids] == self.length])

    def seal(self):
        """Publish the final partial fragments without resetting collector memory."""
        self._finish(np.arange(self.num_agents))

    def sample(self, num_sequences, rng=None, indices=None):
        if num_sequences < 1:
            raise ValueError("num_sequences must be positive")
        candidates = np.flatnonzero(self._ready)
        if not len(candidates):
            raise RuntimeError("No complete replay fragments with valid learning positions")
        if indices is None:
            rng = np.random.default_rng() if rng is None else rng
            indices = rng.choice(candidates, size=num_sequences, replace=True)
        indices = np.asarray(indices, dtype=np.int64)
        if indices.shape != (num_sequences,) or not np.isin(indices, candidates).all():
            raise ValueError("Replay indices are not currently available")
        starts, ids = indices // self.num_agents, indices % self.num_agents
        lengths = self._segment_lengths[starts, ids]
        offsets = np.arange(self.length)[None, :]
        context_mask = offsets < lengths[:, None]
        times = (starts[:, None] + np.minimum(offsets, lengths[:, None] - 1)) % self.capacity
        result = {name: data[times, ids[:, None]].copy() for name, data in self.storage.items()}
        result["mask"] = result["valid"] & context_mask
        result["context_mask"] = context_mask
        result["indices"] = indices.copy()
        result["agent_ids"] = ids.copy()
        return result
