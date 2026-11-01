"""Segment PER metadata only; observations and LSTM rules remain in recurrent replay.

Schaul et al., arXiv:1511.05952: proportional sampling and importance correction.
Local extension: sum categorical KL over live positions of a memory-aligned segment.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class _Segment:
    index: int
    slots: np.ndarray
    resolved: np.ndarray
    errors: np.ndarray
    initialized: bool = False
    live: int = 0


class SegmentPriorityIndex:
    def __init__(self, capacity, num_agents, length, alpha, beta0, epsilon):
        self.capacity, self.length = capacity, length
        self.alpha, self.beta0, self.epsilon = alpha, beta0, epsilon
        self.beta = beta0
        # At most capacity groups own live records; open groups have no more than
        # three memory fragments per agent for the agreed n_step=3 / length=32.
        self.limit = capacity + 3 * num_agents
        self.width = 1 << (self.limit - 1).bit_length()
        self.sums = np.zeros(2 * self.width, dtype=np.float64)
        self.minimums = np.full(2 * self.width, np.inf, dtype=np.float64)
        self.groups, self.keys = {}, {}
        self.owners = [None] * capacity
        self.free, self.next_index = [], 0
        self.count = self.valid_positions = 0
        self.max_priority = 1.0
        self.last_metrics = {}

    def _key(self, query):
        return (query.window.agent_id, query.window.collection_id,
                query.prefix_end // self.length)

    def _group(self, key):
        if key not in self.groups:
            index = self.free.pop() if self.free else self.next_index
            if index == self.next_index:
                self.next_index += 1
            if index >= self.limit:
                raise RuntimeError('PER open-segment metadata exceeded its bound')
            self.groups[key] = _Segment(index,
                np.full(self.length, -1, dtype=np.int64),
                np.zeros(self.length, dtype=np.bool_),
                np.zeros(self.length, dtype=np.float64))
            self.keys[index] = key
        return self.groups[key]

    def _leaf(self, index, mass):
        node = self.width + index
        self.sums[node] = mass
        self.minimums[node] = mass if mass > 0 else np.inf
        while node > 1:
            node //= 2
            self.sums[node] = self.sums[2 * node] + self.sums[2 * node + 1]
            self.minimums[node] = min(self.minimums[2 * node], self.minimums[2 * node + 1])

    def _refresh(self, key):
        group = self.groups[key]
        self.count -= int(group.live > 0)
        self.valid_positions -= group.live
        live = group.slots >= 0
        complete = bool(group.resolved.all())
        # Partial fragments are eligible: waiting for 32 mature positions would
        # silently extend the official 100000-record warmup with many agents.
        group.live = int(live.sum())
        if group.live:
            if not group.initialized:
                group.errors[live] = self.max_priority / group.live
                group.initialized = True
            priority = float(group.errors[live].sum())
            self.max_priority = max(self.max_priority, priority)
            self._leaf(group.index, (priority + self.epsilon) ** self.alpha)
            self.count += 1
            self.valid_positions += group.live
        else:
            self._leaf(group.index, 0.0)
        if complete and not live.any():
            self.keys.pop(group.index)
            self.free.append(group.index)
            del self.groups[key]

    def skip(self, query):
        key = self._key(query)
        group = self._group(key)
        group.resolved[query.prefix_end % self.length] = True
        self._refresh(key)

    def seal(self, window):
        # Only the last partial fragment needs padding; full fragments resolve
        # naturally as their n-step candidates mature, including invalid steps.
        tail = len(window.observations) % self.length
        if tail:
            key = (window.agent_id, window.collection_id,
                   len(window.observations) // self.length)
            group = self._group(key)
            group.resolved[tail:] = True
            self._refresh(key)

    def store(self, slot, query):
        owner = self.owners[slot]
        if owner is not None:
            key, position = owner
            self.groups[key].slots[position] = -1
            self._refresh(key)
        key, position = self._key(query), query.prefix_end % self.length
        group = self._group(key)
        group.slots[position] = slot
        group.resolved[position] = True
        # A growing segment has new data: initialize its aggregate priority at
        # the historical maximum without compounding that maximum per position.
        group.initialized = False
        self.owners[slot] = (key, position)
        self._refresh(key)

    def sample(self, batch_size):
        if not self.count:
            raise RuntimeError('No mature PER segments')
        segment_count = batch_size // self.length
        masses = np.random.random(segment_count) * self.sums[1]
        masses = np.minimum(masses, np.nextafter(self.sums[1], 0.0))
        nodes = np.ones(segment_count, dtype=np.int64)
        for _ in range(self.width.bit_length() - 1):
            left = 2 * nodes
            go_right = masses >= self.sums[left]
            masses -= np.where(go_right, self.sums[left], 0.0)
            nodes = left + go_right
        groups = [self.groups[self.keys[int(node - self.width)]] for node in nodes]
        slots = np.stack([group.slots for group in groups])
        mask = slots >= 0
        probabilities = self.sums[nodes] / self.sums[1]
        min_probability = self.minimums[1] / self.sums[1]
        weights = (self.count * probabilities) ** -self.beta
        weights /= (self.count * min_probability) ** -self.beta
        # Drop padding BEFORE all network calls (including head BatchNorm).
        # With beta=1, the expected weighted loss equals the uniform live-record
        # loss, up to the standard global max-IS normalization. M cancels the
        # native critic's mean over M actual positions; K segments are drawn.
        actual = int(mask.sum())
        correction = self.count * actual / (segment_count * self.valid_positions)
        position_weights = np.broadcast_to(weights[:, None], slots.shape)[mask] * correction
        self.last_metrics = {
            'per/beta': self.beta, 'per/segments': self.count,
            'per/eligible_positions': self.valid_positions,
            'per/sampled_segments': segment_count, 'per/valid_batch_size': actual,
            'per/valid_fraction': actual / batch_size,
            'per/probability_min': float(probabilities.min()),
            'per/probability_max': float(probabilities.max()),
            'per/importance_weight_min': float(position_weights.min()),
            'per/importance_weight_max': float(position_weights.max()),
        }
        return slots[mask], position_weights.astype(np.float32)

    def update(self, slots, errors):
        errors = np.asarray(errors, dtype=np.float64)
        if errors.shape != slots.shape or not np.isfinite(errors).all():
            raise ValueError('PER requires finite per-position KL values')
        unique, inverse = np.unique(slots, return_inverse=True)
        values = np.zeros(len(unique), dtype=np.float64)
        np.maximum.at(values, inverse, np.maximum(errors, 0))
        changed = set()
        for slot, error in zip(unique, values):
            key, position = self.owners[int(slot)]
            self.groups[key].errors[position] = error
            changed.add(key)
        for key in changed:
            self._refresh(key)
        self.last_metrics['per/kl_mean'] = float(errors.mean())

    def state_dict(self):
        return dict(version=1, config=(self.capacity, self.length, self.alpha,
                    self.beta0, self.epsilon), beta=self.beta,
                    max_priority=self.max_priority,
                    groups=[(key, group.slots.copy(), group.errors.copy(),
                             group.initialized) for key, group in self.groups.items()
                            if (group.slots >= 0).any()])

    def load_state_dict(self, state):
        expected = (self.capacity, self.length, self.alpha, self.beta0, self.epsilon)
        if state['version'] != 1 or tuple(state['config']) != expected:
            raise ValueError('Saved PER configuration differs')
        self.sums.fill(0)
        self.minimums.fill(np.inf)
        self.groups.clear()
        self.keys.clear()
        self.owners = [None] * self.capacity
        self.free.clear()
        self.next_index = self.count = self.valid_positions = 0
        self.beta, self.max_priority = state['beta'], state['max_priority']
        for key, slots, errors, initialized in state['groups']:
            group = self._group(key)
            group.slots[:] = slots
            group.errors[:] = errors
            group.initialized = initialized
            # Existing replay restore intentionally drops pending n-step queues.
            # Seal missing positions; restore mature records as partial segments.
            group.resolved[:] = True
            for position in np.flatnonzero(slots >= 0):
                slot = int(slots[position])
                if slot >= self.capacity or self.owners[slot] is not None:
                    raise ValueError('Corrupt PER slot ownership')
                self.owners[slot] = (key, int(position))
            self._refresh(key)
