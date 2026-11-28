"""Differentiable delta_local footprint against pre-action MOBIL boundaries."""
import math

import torch
from torch.nn.functional import smooth_l1_loss

from .computation import replay_mean


def mobil_loss(mean, boundaries, weights, learning_mask, logs):
    status, nx, ny, distance, half_length, half_width, prev_dx, max_change = (
        boundaries.detach().reshape(-1, 2, 8).unbind(-1)
    )
    dx, dy, yaw = mean.float().unbind(-1)
    # Both sides describe the same pre-action longitudinal state.
    left_valid = status[:, 0] > 0
    prev_dx = torch.where(left_valid, prev_dx[:, 0], prev_dx[:, 1])
    max_change = torch.where(left_valid, max_change[:, 0], max_change[:, 1])
    # Match move_dynamics: first bound dx, then use it to bound signed dy.
    dx = (dx * 3.5).clamp(prev_dx - max_change, prev_dx + max_change)
    dy_limit = dx.abs() * math.tan(0.7)
    dy = (dy * 0.1).clamp(-dy_limit, dy_limit)
    yaw = yaw[:, None] * (math.pi / 6.0)
    cos_yaw, sin_yaw = yaw.cos(), yaw.sin()
    start = half_length * nx.abs() + half_width * ny.abs() - distance
    end = (nx * dx[:, None] + ny * dy[:, None] + half_length * (nx * cos_yaw + ny * sin_yaw).abs()
           + half_width * (-nx * sin_yaw + ny * cos_yaw).abs() - distance)
    # Only penalize new penetration. Returning inward is always allowed.
    excess = (end - start.clamp_min(0.0)).clamp_min(0.0) * (status >= 2)
    penalty = smooth_l1_loss(excess, torch.zeros_like(excess), beta=0.05, reduction="none").sum(-1)
    logs["mobil/eligible_fraction"] = replay_mean((status > 0).any(-1).float(), mask=learning_mask)
    logs["mobil/unsafe_fraction"] = replay_mean((status == 2).any(-1).float(), mask=learning_mask)
    logs["mobil/prohibited_fraction"] = replay_mean((status == 3).any(-1).float(), mask=learning_mask)
    logs["mobil/mean_violation_fraction"] = replay_mean((excess > 0).any(-1).float(), mask=learning_mask)
    return replay_mean(penalty, weights, learning_mask)
