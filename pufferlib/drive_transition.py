"""Optional Drive transition transport; no learning or replay logic."""
import numpy as np


def transition_layout(leading_shape, observation_shape):
    for name, dtype, tail in (
        ('final_observations', np.float32, observation_shape),
        ('final_observation_valid', np.uint8, ()),
        ('transition_rewards', np.float32, ()),
        ('transition_terminals', np.bool_, ()),
        ('transition_truncations', np.bool_, ()),
    ):
        yield name, np.dtype(dtype), (*leading_shape, *tail)


def transition_buffers(leading_shape, observation_shape, buffers=None):
    result = {}
    for name, dtype, shape in transition_layout(leading_shape, observation_shape):
        if buffers is None:
            result[name] = np.zeros(shape, dtype=dtype)
        elif isinstance(buffers[name], np.ndarray):
            result[name] = buffers[name].reshape(shape)
        else:
            result[name] = np.ndarray(shape, dtype=dtype, buffer=buffers[name])
    return result


class DriveCollector:
    """Pair async rows by global ID and copy shared data before the next send."""

    def __init__(self, vecenv):
        if not hasattr(vecenv, 'transition_data'):
            raise ValueError('Enable capture_final_observations with native, Serial or Multiprocessing Drive')
        self.vecenv = vecenv
        self._observations = np.zeros(
            (vecenv.num_agents, *vecenv.single_observation_space.shape), np.float32)
        self._actions = np.zeros(
            (vecenv.num_agents, *vecenv.single_action_space.shape), np.float32)
        self._pending = np.zeros(vecenv.num_agents, dtype=bool)
        self._dead = np.zeros(vecenv.num_agents, dtype=bool)
        self._sent_memory_starts = np.zeros(vecenv.num_agents, dtype=bool)
        self._sent_collection_ids = np.full(vecenv.num_agents, -1, dtype=np.int64)

    def _receive(self):
        obs, _, _, _, infos, ids, mask = self.vecenv.recv()
        obs, ids, mask = np.asarray(obs), np.asarray(ids), np.asarray(mask)
        if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
                or (ids < 0).any() or (ids >= self.vecenv.num_agents).any()
                or len(np.unique(ids)) != len(ids)):
            raise ValueError('Receive rows require unique global agent IDs within range')
        if (obs.shape != (len(ids), *self.vecenv.single_observation_space.shape)
                or mask.shape != (len(ids),)):
            raise ValueError('Receive observations and masks must match agent ID rows')
        return obs, infos, ids, mask

    def reset(self, seed=42):
        self._pending.fill(False)
        self._dead.fill(False)
        self._sent_memory_starts.fill(False)
        self._sent_collection_ids.fill(-1)
        self.vecenv.async_reset(seed)
        obs, infos, ids, mask = self._receive()
        self.received_mask = np.asarray(mask, dtype=bool).copy()
        self.observations, self.agent_ids, self.infos = obs.copy(), ids.copy(), infos

    def send(self, actions, *, memory_starts=None, collection_id=-1):
        actions = np.asarray(actions, dtype=np.float32)
        ids = self.agent_ids
        if actions.shape != (len(ids), *self.vecenv.single_action_space.shape):
            raise ValueError('Action batch must match the most recently received agent IDs')
        if self._pending[ids].any():
            raise RuntimeError('Previous actions have not returned for these agent IDs')
        starts = np.zeros(len(ids), dtype=bool) if memory_starts is None else np.asarray(memory_starts, dtype=bool)
        if starts.shape != (len(ids),):
            raise ValueError('Memory markers must match the action rows')
        self._sent_memory_starts[ids] = starts
        self._sent_collection_ids[ids] = collection_id
        self._observations[ids], self._actions[ids] = self.observations, actions
        self.vecenv.send(actions)
        self._pending[ids] = True

    def recv(self):
        obs, infos, ids, mask = self._receive()
        data = self.vecenv.transition_data
        for key, dtype, shape in transition_layout(
                (len(ids),), self.vecenv.single_observation_space.shape):
            if key not in data or data[key].shape != shape or data[key].dtype != dtype:
                raise ValueError(f'Transition buffer {key} requires shape {shape} and dtype {dtype}')
        # Keep context-only rows: the common LSTM advanced them even if they have no learning loss.
        rows = np.flatnonzero(self._pending[ids])
        selected_ids = ids[rows]
        reset = data['final_observation_valid'][rows].astype(bool)
        next_obs = obs[rows].copy()
        next_obs[reset] = data['final_observations'][rows][reset]
        terminal = data['transition_terminals'][rows].copy()
        result = dict(
            agent_ids=selected_ids.copy(),
            observation=self._observations[selected_ids].copy(),
            action=self._actions[selected_ids].copy(),
            reward=data['transition_rewards'][rows].copy(),
            terminated=terminal,
            truncated=data['transition_truncations'][rows].copy(),
            next_observation=next_obs,
            valid=(~self._dead[selected_ids] & np.asarray(mask, dtype=bool)[rows]).copy(),
            reset=reset,
            memory_start=self._sent_memory_starts[selected_ids].copy(),
            collection_id=self._sent_collection_ids[selected_ids].copy(),
        )
        self._dead[selected_ids] = (self._dead[selected_ids] | terminal) & ~reset
        self._pending[ids] = False
        self.received_mask = np.asarray(mask, dtype=bool).copy()
        self.observations, self.agent_ids, self.infos = obs.copy(), ids.copy(), infos
        return result
