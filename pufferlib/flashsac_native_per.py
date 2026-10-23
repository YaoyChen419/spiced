"""Transition-level proportional PER metadata on the native replay device.

Sampling/IS follow Schaul et al.; categorical KL priorities follow the existing
FlashSAC PER extension. This adds no temporal segments or learned features.
"""
import torch


class TransitionPriorityIndex:
    def __init__(self, capacity, device, alpha, beta0, epsilon):
        self.alpha, self.beta0, self.epsilon = alpha, beta0, epsilon
        self.beta = beta0
        self.masses = torch.zeros(capacity, dtype=torch.float64, device=device)
        self.max_error = torch.ones((), dtype=torch.float64, device=device)
        self.last_metrics = {}

    def store(self, slots):
        # Ring overwrite replaces the previous record's priority. New records
        # receive the historical maximum, not a guarantee of immediate sampling.
        self.masses[slots] = (self.max_error + self.epsilon).pow(self.alpha)

    def sample(self, size, count):
        masses = self.masses[:count]
        # A device-side CDF avoids Python loops over records and CPU transfers.
        # Cost is O(capacity + batch*log(capacity)); benchmark before scaling up.
        cdf = masses.cumsum(0)
        total = cdf[-1]
        draws = torch.rand(size, dtype=cdf.dtype, device=cdf.device) * total
        draws = draws.clamp_max(torch.nextafter(total, torch.zeros_like(total)))
        slots = torch.searchsorted(cdf, draws, right=True)
        probabilities = masses[slots] / total
        min_probability = masses.min() / total
        # Normalize by the global max IS weight, not the sampled batch maximum.
        weights = (probabilities / min_probability).pow(-self.beta).float()
        self.last_metrics = {
            'per/beta': self.beta,
            'per/probability_min': probabilities.min(),
            'per/probability_max': probabilities.max(),
            'per/importance_weight_min': weights.min(),
            'per/importance_weight_max': weights.max(),
        }
        return slots, weights

    def update(self, slots, errors):
        errors = errors.detach().to(device=self.masses.device, dtype=self.masses.dtype)
        if errors.shape != slots.shape or not torch.isfinite(errors).all():
            raise ValueError('PER requires finite per-transition KL priorities')
        errors = errors.clamp_min(0)
        # Sampling is with replacement: duplicate slots use their maximum error.
        unique, inverse = slots.unique(return_inverse=True)
        merged = errors.new_zeros(len(unique))
        merged.scatter_reduce_(0, inverse, errors, reduce='amax', include_self=False)
        self.masses[unique] = (merged + self.epsilon).pow(self.alpha)
        self.max_error = torch.maximum(self.max_error, errors.max())
        self.last_metrics['per/kl_mean'] = errors.mean()

    def state_dict(self):
        return dict(version=1, config=(len(self.masses), self.alpha, self.beta0, self.epsilon),
                    masses=self.masses, max_error=self.max_error, beta=self.beta)

    def load_state_dict(self, state, count):
        expected = (len(self.masses), self.alpha, self.beta0, self.epsilon)
        if state['version'] != 1 or tuple(state['config']) != expected:
            raise ValueError('Saved transition PER configuration differs')
        masses = state['masses'].to(self.masses)
        if (masses.shape != self.masses.shape or not torch.isfinite(masses).all()
                or (masses[:count] <= 0).any() or (masses[count:] != 0).any()):
            raise ValueError('Saved PER priorities disagree with live replay slots')
        max_error = state['max_error'].to(self.max_error)
        beta = float(state['beta'])
        if (max_error.shape != self.max_error.shape or not torch.isfinite(max_error)
                or max_error < 0 or not self.beta0 <= beta <= 1):
            raise ValueError('Saved PER maximum priority or beta is invalid')
        self.masses.copy_(masses)
        self.max_error = max_error
        self.beta = beta
