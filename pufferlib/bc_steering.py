"""Differentiable steering consistency on contiguous expert-state sequences."""

import math

import torch


def steering_consistency(predicted, expert):
    """Actions are normalized dx/dy/dyaw, shaped [sequences, time, 3].

    This is teacher-forced kinematic supervision, not a simulator rollout.
    Expert dx isolates steering from the longitudinal predictor. Translation
    uses pre-action heading, matching DELTA_LOCAL. Errors use SI units.
    """
    scale = predicted.new_tensor([3.5, 0.1, torch.pi / 6])
    target = expert.detach() * scale
    predicted = predicted * scale
    dx = target[..., 0]
    lateral_limit = dx.abs() * math.tan(0.7)  # simulator lateral envelope
    pred_dy = predicted[..., 1].clamp(-lateral_limit, lateral_limit)
    target_dy = target[..., 1].clamp(-lateral_limit, lateral_limit)

    def integrate(dy, dyaw):
        heading = dyaw.cumsum(dim=1)
        previous = torch.cat((torch.zeros_like(heading[:, :1]), heading[:, :-1]), dim=1)
        x = (previous.cos() * dx - previous.sin() * dy).cumsum(dim=1)
        y = (previous.sin() * dx + previous.cos() * dy).cumsum(dim=1)
        return x, y, heading

    px, py, ph = integrate(pred_dy, predicted[..., 2])
    tx, ty, th = integrate(target_dy, target[..., 2])
    lateral = -th.sin() * (px - tx) + th.cos() * (py - ty)
    heading = torch.atan2((ph - th).sin(), (ph - th).cos())
    # Reference scales express the loss in comparable dimensionless units.
    loss = (lateral / 0.2).square().mean() + (heading / (2 * torch.pi / 180)).square().mean()
    return loss, lateral.detach().abs().mean(), heading.detach().abs().mean()


def sample_sequences(data, count, horizon, rng, device):
    observations, actions, starts, agents = data
    chosen = rng.choice(len(starts), size=count, replace=len(starts) < count)
    times = starts[chosen, None] + torch.arange(horizon)[None, :]
    vehicles = agents[chosen, None]
    return observations[times, vehicles].to(device), actions[times, vehicles].to(device)
