"""Drive network variants; native FastDSAC sampling methods are inherited.

The Actor replaces only its observation trunk. Factory/configuration/checkpoint
selection is connected in stage 2E, after the shared Critic is implemented.
"""
import torch
from torch import nn

from pufferlib.drive_encoder import DriveEncoder
from .networks import Actor


class DriveActor(Actor):
    """Original Drive representation feeding native Gaussian output branches."""
    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_envs: int,
        hidden_dim: int,
        std_min: float = -5,
        std_max: float = 0.5,
        log_std_init: float = --3,
        device: torch.device = None,
        *,
        encoder_config,
    ):
        nn.Module.__init__(self)
        self.n_act = n_act
        config = dict(encoder_config)
        if config["observation_size"] != n_obs:
            raise ValueError("Drive Actor observation size differs from the environment")
        layout_size = (config["ego_features"]
                       + config["max_partner_objects"] * config["partner_features"]
                       + config["max_road_objects"] * config["road_features"])
        if layout_size != n_obs:
            raise ValueError("Drive Actor requires the original observation feature layout")
        # Match the existing native output branches, without changing hidden_dim.
        config["hidden_size"] = hidden_dim // 2
        self.encoder_config = config
        self.net = DriveEncoder(**config).to(device)
        self.fc_mu = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4, device=device),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, n_act, device=device),
        )
        self.fc_log = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4, device=device),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, n_act, device=device),
        )
        nn.init.uniform_(self.fc_mu[2].weight, -0.001, 0.001)
        nn.init.zeros_(self.fc_mu[2].bias)
        nn.init.uniform_(self.fc_log[2].weight, -0.001, 0.001)
        nn.init.constant_(self.fc_log[2].bias, log_std_init)
        self.register_buffer("std_min", torch.as_tensor(std_min, device=device))
        self.register_buffer("std_max", torch.as_tensor(std_max, device=device))
        self.register_buffer("mu_min", torch.as_tensor(-1, device=device))
        self.register_buffer("mu_max", torch.as_tensor(1, device=device))
        self.n_envs = num_envs
        self.device = device
