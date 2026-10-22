"""Sequence PER: critic KL priorities, independent uniform actor/temperature batches."""
import numpy as np
from pufferlib.flash_sac_data import SequenceReplay


class PrioritizedSequenceReplay(SequenceReplay):
    def __init__(self, *args, alpha=0.4, epsilon=1e-6, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 <= alpha <= 1 or epsilon <= 0:
            raise ValueError("PER requires alpha in [0,1] and positive epsilon")
        self.alpha, self.epsilon = alpha, epsilon
        self.priorities = np.ones((self.capacity, self.num_agents), np.float64)
        self.max_priority = 1.0

    def _finish(self, ids):
        ids = ids[self._length[ids] > 0]
        starts = self._start[ids].copy()
        super()._finish(ids)
        self.priorities[starts, ids] = self.max_priority

    def sample(self, num_sequences, rng=None, indices=None, beta=0.4, prioritized=True):
        if not 0 <= beta <= 1:
            raise ValueError("PER beta must be in [0,1]")
        candidates = np.flatnonzero(self._ready)
        if not len(candidates):
            raise RuntimeError("No complete replay fragments with valid learning positions")
        rng = np.random.default_rng() if rng is None else rng
        mass = (self.priorities.ravel()[candidates] + self.epsilon) ** self.alpha
        probabilities = mass / mass.sum() if prioritized else np.full(len(candidates), 1 / len(candidates))
        if indices is None:
            indices = rng.choice(candidates, size=num_sequences, replace=True, p=probabilities)
        result = super().sample(num_sequences, rng=rng, indices=indices)
        positions = np.searchsorted(candidates, result["indices"])
        result["prioritized"] = bool(prioritized)
        result["probabilities"] = probabilities[positions].copy()
        result["weights"] = (len(candidates) * result["probabilities"]) ** (-beta) if prioritized else np.ones(num_sequences)
        return result

    def update_priorities(self, indices, errors, mask):
        indices, errors, mask = np.asarray(indices), np.asarray(errors), np.asarray(mask)
        if errors.shape != mask.shape or errors.shape != (len(indices), self.length):
            raise ValueError("PER errors/mask must match sampled fragments")
        if not np.isfinite(errors).all() or (errors < 0).any():
            raise ValueError("PER requires finite nonnegative KL errors")
        if not np.isin(indices, np.flatnonzero(self._ready)).all():
            raise ValueError("Cannot update overwritten or unavailable fragments")
        priorities = (errors * mask).sum(1)
        # Repeated sample indices use the maximum, as in the referenced ft-per implementation.
        unique, inverse = np.unique(indices, return_inverse=True)
        merged = np.zeros(len(unique), np.float64)
        np.maximum.at(merged, inverse, priorities)
        self.priorities.ravel()[unique] = merged
        self.max_priority = max(self.max_priority, float(merged.max(initial=0)))
