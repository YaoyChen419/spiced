"""Uniform raw-observation replay with platform LSTM context and native n-step math."""
from collections import deque
from dataclasses import dataclass, field
import importlib
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from pufferlib.flashsac_models import _official_networks


@dataclass
class _Window:
    collection_id: int
    observations: list = field(default_factory=list)
    agent_id: int = -1


@dataclass
class _Query:
    observation: torch.Tensor
    window: _Window
    prefix_end: int
    resolved: bool


@dataclass
class _Step:
    current: _Query
    next: _Query
    payload: dict
    valid: bool
    done: bool


@dataclass
class _Candidate:
    current: _Query
    next: _Query
    payload: dict


@dataclass
class RecurrentContext:
    observations: torch.Tensor
    lengths: torch.Tensor
    query_rows: torch.Tensor

    def to(self, device):
        return RecurrentContext(self.observations.to(device), self.lengths.to(device),
                                self.query_rows.to(device))

    def state(self):
        # Same zero initial state as PPO's per-minibatch recurrent training path.
        return dict(lstm_h=None, lstm_c=None, context=self)

    @classmethod
    def pack(cls, queries, horizon):
        # Reuse one raw sequence per memory fragment, then gather query outputs.
        # Identity, not tensor equality, keeps this bookkeeping off the GPU.
        groups, representatives, query_rows, lengths = {}, [], [], []
        for query in queries:
            if not query.resolved:
                raise RuntimeError('Bootstrap memory context has not been resolved yet')
            start = (query.prefix_end // horizon) * horizon
            observations = query.window.observations
            canonical = (query.prefix_end < len(observations)
                         and observations[query.prefix_end] is query.observation)
            # Final observations may differ from the next live observation at the
            # same position. Keep those queries separate, including reset edges.
            key = (id(query.window), start) if canonical else (id(query), -1)
            row = groups.get(key)
            if row is None:
                row = groups[key] = len(representatives)
                representatives.append(query)
            elif query.prefix_end > representatives[row].prefix_end:
                representatives[row] = query
            query_rows.append(row)
            lengths.append(query.prefix_end - start + 1)
        sequences = []
        for query in representatives:
            start = (query.prefix_end // horizon) * horizon
            history = query.window.observations[start:query.prefix_end]
            sequences.append(torch.stack([*history, query.observation]))
        observations = pad_sequence(sequences, batch_first=True)
        return cls(observations,
                   torch.tensor(lengths, dtype=torch.long, device=observations.device),
                   torch.tensor(query_rows, dtype=torch.long, device=observations.device))

    @classmethod
    def concatenate(cls, *contexts):
        width = max(context.observations.shape[1] for context in contexts)
        padded = [torch.nn.functional.pad(context.observations,
                  (0, 0, 0, width - context.observations.shape[1])) for context in contexts]
        query_rows, offset = [], 0
        for context in contexts:
            query_rows.append(context.query_rows + offset)
            offset += context.observations.shape[0]
        return cls(torch.cat(padded), torch.cat([context.lengths for context in contexts]),
                   torch.cat(query_rows))


@dataclass
class RecurrentSample:
    batch: dict
    current: RecurrentContext
    next: RecurrentContext

    def to(self, device):
        return RecurrentSample({key: value.to(device) for key, value in self.batch.items()},
                               self.current.to(device), self.next.to(device))


class RecurrentReplay:
    """Native uniform ring for TD records, with raw histories stored separately.

    Internal native observation fields contain slot indices, never network inputs.
    Public sample() replaces them with the actual raw observations and contexts.
    """

    def __init__(self, env, num_agents, native_config, rollout_horizon, per_config=None):
        _official_networks()
        native = importlib.import_module('flash_rl.buffers.torch_buffer')
        capacity = native_config['buffer_max_length']
        if capacity < 1 or native_config['n_step'] < 1 or rollout_horizon < 1:
            raise ValueError('Capacity, n-step and platform horizon must be positive')
        index_space = gym.spaces.Box(0, capacity - 1, shape=(1,), dtype=np.int64)
        # n-step is already computed below by the native routine at the requested n.
        # This ring only stores the resulting records, so its insertion horizon is one.
        self._native = native.TorchUniformBuffer(
            observation_space=index_space, action_space=env.single_action_space,
            n_step=1, gamma=native_config['gamma'], max_length=capacity,
            min_length=native_config['buffer_min_length'],
            sample_batch_size=native_config['sample_batch_size'],
            device_type=native_config['buffer_device_type'])
        self._native_n_step = native.TorchUniformBuffer._get_n_step_prev_transition
        self.n_step = native_config['n_step']
        self.gamma = native_config['gamma']
        self.horizon = rollout_horizon
        self.capacity = capacity
        self._records = [None] * capacity
        self._windows = [None] * num_agents
        self._previous = [None] * num_agents
        self._queues = [deque() for _ in range(num_agents)]
        self._waiting = [[] for _ in range(num_agents)]
        self.priority = None
        if per_config and per_config['enabled']:
            from pufferlib.flashsac_per import SegmentPriorityIndex
            if native_config['sample_batch_size'] % per_config['length'] or self.n_step != 3:
                raise ValueError('Segment PER requires a batch divisible by 32 and the agreed n_step=3')
            self.priority = SegmentPriorityIndex(capacity, num_agents,
                per_config['length'], per_config['alpha'], per_config['beta0'], per_config['epsilon'])

    def __len__(self):
        return len(self._native)

    def can_sample(self):
        return (len(self) > 0 and self._native.can_sample()
                and (self.priority is None or self.priority.count > 0))

    def add(self, transition):
        ids = np.asarray(transition['agent_ids'], dtype=np.int64)
        if len(np.unique(ids)) != len(ids) or (ids < 0).any() or (ids >= len(self._windows)).any():
            raise ValueError('A receive batch needs unique global agent IDs within range')
        if len(ids) == 0:
            return
        fields = ('observation', 'action', 'reward', 'terminated', 'truncated', 'next_observation')
        tensors = {key: self._native._to_tensor(transition[key]) for key in fields}
        ready, windows, owners = [], [], []
        for row, agent_id in enumerate(ids):
            collection_id = int(transition['collection_id'][row])
            starts = bool(transition['memory_start'][row])
            window = self._windows[agent_id]
            if window is None or window.collection_id != collection_id:
                if not starts:
                    raise ValueError('Missing raw history: a collection must begin with a memory marker')
                if self.priority is not None and window is not None:
                    self.priority.seal(window)
                window = self._windows[agent_id] = _Window(collection_id, agent_id=int(agent_id))
            elif starts:
                raise ValueError('A memory restart needs a new collection_id')
            current = _Query(tensors['observation'][row], window, len(window.observations), True)
            window.observations.append(current.observation)
            previous = self._previous[agent_id]
            if previous is not None and not previous.next.resolved:
                # The next actual send reveals whether a platform memory window changed.
                previous.next.window = window
                previous.next.prefix_end = current.prefix_end
                # With no reset, the returned next observation is exactly the
                # observation used for this send. Alias it for fragment sharing.
                previous.next.observation = current.observation
                previous.next.resolved = True
            waiting = self._waiting[agent_id]
            ready.extend(candidate for candidate in waiting if candidate.next.resolved)
            self._waiting[agent_id] = [candidate for candidate in waiting if not candidate.next.resolved]
            next_query = _Query(tensors['next_observation'][row], window,
                                current.prefix_end + 1, bool(transition['reset'][row]))
            step = _Step(current, next_query,
                         {key: value[row:row + 1] for key, value in tensors.items()},
                         bool(transition['valid'][row]),
                         bool(transition['terminated'][row] or transition['truncated'][row]))
            self._previous[agent_id] = step
            queue = self._queues[agent_id]
            queue.append(step)
            if len(queue) >= self.n_step:
                usable = True
                for item in queue:
                    if not item.valid:
                        usable = False
                        break
                    if item.done:
                        break
                if usable:
                    windows.append(list(queue))
                    owners.append(agent_id)
                elif self.priority is not None:
                    self.priority.skip(queue[0].current)
                queue.popleft()
        if windows:
            # Batch by same-agent temporal position before calling the original function.
            temporal = deque({key: torch.cat([window[offset].payload[key] for window in windows])
                              for key in fields} for offset in range(self.n_step))
            view = SimpleNamespace(_n_step_transitions=temporal, _n_step=self.n_step, _gamma=self.gamma)
            aggregate = self._native_n_step(view)
            for row, (agent_id, window) in enumerate(zip(owners, windows)):
                endpoint = next((step for step in window if step.done), window[-1])
                candidate = _Candidate(window[0].current, endpoint.next,
                    {key: aggregate[key][row] for key in ('action', 'reward', 'terminated', 'truncated')})
                if candidate.next.resolved:
                    ready.append(candidate)
                else:
                    self._waiting[agent_id].append(candidate)
        self._store(ready)

    def _store(self, candidates):
        for begin in range(0, len(candidates), self.capacity):
            rows = candidates[begin:begin + self.capacity]
            start = self._native._current_idx
            slots = (np.arange(len(rows), dtype=np.int64) + start) % self.capacity
            for slot, record in zip(slots, rows):
                if self.priority is not None:
                    self.priority.store(int(slot), record.current)
                self._records[slot] = record
            indices = torch.as_tensor(slots[:, None], device=self._native._device)
            payload = {key: torch.stack([row.payload[key] for row in rows])
                       for key in ('action', 'reward', 'terminated', 'truncated')}
            self._native.add(dict(payload, observation=indices, next_observation=indices))

    def sample(self, sample_idxs=None):
        if not self.can_sample():
            raise RuntimeError('Replay warmup or bootstrap-context readiness is incomplete')
        batch = self._native.sample(sample_idxs)
        slots = batch['observation'].reshape(-1).cpu().tolist()
        records = [self._records[slot] for slot in slots]
        batch['observation'] = torch.stack([record.current.observation for record in records])
        batch['next_observation'] = torch.stack([record.next.observation for record in records])
        return RecurrentSample(batch,
            RecurrentContext.pack([record.current for record in records], self.horizon),
            RecurrentContext.pack([record.next for record in records], self.horizon))

    def sample_prioritized(self):
        slots, weights = self.priority.sample(self._native._sample_batch_size)
        # Empty/padded positions never enter any actor/critic/BatchNorm call.
        sample = self.sample(slots)
        return sample, slots, torch.as_tensor(weights, device=self._native._device)

    def set_progress(self, progress):
        if self.priority is not None:
            start = self.priority.beta0
            self.priority.beta = start + (1 - start) * min(max(progress, 0.0), 1.0)

    def get_observations(self):
        if len(self) == 0:
            raise RuntimeError('Replay has no observations')
        return torch.stack([record.current.observation for record in self._records[:len(self)]])


    def save(self, path):
        from pathlib import Path
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._native.save(str(path / 'slots.pt'))
        # Save the actual object graph: records reference original observations/history,
        # not cached features. In-flight windows/queues are deliberately not restartable.
        torch.save({'version': 1, 'capacity': self.capacity, 'n_step': self.n_step,
                    'gamma': self.gamma, 'horizon': self.horizon,
                    'records': self._records[:len(self)],
                    'priority': self.priority.state_dict() if self.priority is not None else None},
                   path / 'contexts.pt')

    def load(self, path):
        from pathlib import Path
        path = Path(path)
        data = torch.load(path / 'contexts.pt', map_location=self._native._device, weights_only=False)
        expected = (1, self.capacity, self.n_step, self.gamma, self.horizon)
        actual = tuple(data[key] for key in ('version', 'capacity', 'n_step', 'gamma', 'horizon'))
        if actual != expected:
            raise ValueError('Saved replay configuration or LSTM fragment rules differ')
        self._native.load(str(path / 'slots.pt'))
        records = data['records']
        if len(records) != len(self) or any(record is None or not record.next.resolved for record in records):
            raise ValueError('Incomplete recurrent replay records')
        self._records = records + [None] * (self.capacity - len(records))
        priority_state = data.get('priority')
        if (priority_state is None) != (self.priority is None):
            raise ValueError('Saved replay PER mode differs')
        if self.priority is not None:
            self.priority.load_state_dict(priority_state)
            for slot, record in enumerate(records):
                expected_owner = (self.priority._key(record.current), record.current.prefix_end % self.horizon)
                if self.priority.owners[slot] != expected_owner:
                    raise ValueError('Saved PER ownership and raw replay records disagree')
        self._windows = [None] * len(self._windows)
        self._previous = [None] * len(self._previous)
        for queue in self._queues:
            queue.clear()
        for pending in self._waiting:
            pending.clear()
