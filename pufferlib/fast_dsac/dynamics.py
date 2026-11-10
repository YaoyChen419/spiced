"""Analytic ego motion matching drive.h's continuous DELTA_LOCAL branch."""
import math

import torch
from torch import nn


def _normalize_heading(heading):
    # C uses two sequential ifs and double M_PI, not modulo arithmetic.
    wide = heading.double()
    heading = torch.where(wide > math.pi, wide - 2 * math.pi, wide).float()
    wide = heading.double()
    return torch.where(wide < -math.pi, wide + 2 * math.pi, wide).float()


class DeltaLocalDynamics(nn.Module):
    """Noise-free policy ego step, before collision/goal/removal handling.

    State [..., 8]: x, y, heading, vx, vy, previous executed dx, dy, dyaw.
    Action [..., 3]: normalized continuous command; Box clipping is included,
    matching the collector before native execution. Both tensors must be FP32.
    Optional stopped/removed masks have shape [...]; removed takes precedence.
    Result uses the same state layout; result[..., 5:8] is executed local delta
    for moving agents (unchanged action history for stopped/removed agents).
    This is not a model of rewards, contacts, controllers, or reset transitions.
    """

    def __init__(self, dt):
        super().__init__()
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        # Quantize dt as in Drive's float field, once outside rollout loops.
        self.dt = torch.tensor(dt, dtype=torch.float32).item()
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be representable as positive float32")
        self.max_steer_tan = torch.tensor(0.7, dtype=torch.float32).tan().item()

    def forward(self, state, action, *, stopped=None, removed=None):
        if state.shape[-1:] != (8,) or action.shape != (*state.shape[:-1], 3):
            raise ValueError("expected matching state [...,8] and action [...,3]")
        if state.dtype != torch.float32 or action.dtype != torch.float32:
            raise TypeError("native delta_local requires float32 state and action")
        if state.device != action.device:
            raise ValueError("state and action must be on the same device")
        for mask in (stopped, removed):
            if mask is not None and (mask.shape != state.shape[:-1]
                                     or mask.dtype != torch.bool
                                     or mask.device != state.device):
                raise ValueError("masks must be bool tensors matching the state batch")

        action = action.clamp(-1, 1)
        dx = action[..., 0] * 3.5
        dy = action[..., 1] * 0.1
        # DELTA_MAX_DYAW is double in C, unlike the dx/dy constants.
        dyaw = _normalize_heading((action[..., 2].double() * (math.pi / 6)).float())
        previous_speed = state[..., 5] / self.dt
        speed_change = 8.0 * self.dt
        speed = torch.clamp(dx / self.dt,
                            min=previous_speed - speed_change,
                            max=previous_speed + speed_change)
        dx = speed * self.dt  # No second absolute dx/speed clamp in native C.
        max_dy = dx.abs() * self.max_steer_tan
        dy = torch.clamp(dy, min=-max_dy, max=max_dy)
        heading = state[..., 2]
        cos_h, sin_h = heading.cos(), heading.sin()
        global_dx = cos_h * dx - sin_h * dy
        global_dy = sin_h * dx + cos_h * dy
        result = torch.stack((state[..., 0] + global_dx,
                              state[..., 1] + global_dy,
                              _normalize_heading(heading + dyaw),
                              global_dx / self.dt, global_dy / self.dt,
                              dx, dy, dyaw), dim=-1)
        if stopped is not None:
            stationary = torch.cat((state[..., :3], torch.zeros_like(state[..., 3:5]),
                                    state[..., 5:]), dim=-1)
            result = torch.where(stopped[..., None], stationary, result)
        if removed is not None:
            result = torch.where(removed[..., None], state, result)
        return result
