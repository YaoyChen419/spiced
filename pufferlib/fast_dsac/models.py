"""Drive and recurrent adapters around unchanged native Gaussian networks."""
import torch
from torch import nn
from pufferlib.drive_encoder import DriveEncoder
from .networks import Actor, Critic, GaussianQNetwork
from pufferlib.observation_memory import build_drive_memory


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


class DriveCritic(Critic):
    """One observation encoder feeding two independent native Gaussian Q networks."""
    def __init__(
        self,
        n_obs: int,
        n_act: int,
        hidden_dim: int,
        v_min: float,
        v_max: float,
        device: torch.device = None,
        *,
        encoder_config,
    ):
        nn.Module.__init__(self)
        config = dict(encoder_config)
        if config["observation_size"] != n_obs:
            raise ValueError("Drive Critic observation size differs from the environment")
        layout_size = (config["ego_features"]
                       + config["max_partner_objects"] * config["partner_features"]
                       + config["max_road_objects"] * config["road_features"])
        if layout_size != n_obs:
            raise ValueError("Drive Critic requires the original observation feature layout")
        self.encoder_config = config
        self.encoder = DriveEncoder(**config).to(device)
        self.qnet1 = GaussianQNetwork(
            n_obs=config["hidden_size"],
            n_act=n_act,
            hidden_dim=hidden_dim,
            v_min=v_min,
            v_max=v_max,
            device=device,
        )
        self.qnet2 = GaussianQNetwork(
            n_obs=config["hidden_size"],
            n_act=n_act,
            hidden_dim=hidden_dim,
            v_min=v_min,
            v_max=v_max,
            device=device,
        )
        self.device = device

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        features = self.encoder(obs)
        return super().forward(features, actions)


def _init_gaussian_actor_heads(self, n_act, num_envs, hidden_dim, std_min,
                               std_max, log_std_init, device, feature_dim=None):
    """Initialize unchanged recurrent Gaussian heads without another backbone."""
    self.net = nn.Identity()
    self.fc_mu = nn.Sequential(
        nn.Linear(hidden_dim // 2 if feature_dim is None else feature_dim, hidden_dim // 4, device=device),
        nn.GELU(),
        nn.Linear(hidden_dim // 4, n_act, device=device),
    )
    self.fc_log = nn.Sequential(
        nn.Linear(hidden_dim // 2 if feature_dim is None else feature_dim, hidden_dim // 4, device=device),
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


class RecurrentActor(Actor):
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
        memory_config=None,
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
        if memory_config is None:
            config["hidden_size"] = hidden_dim // 2
        elif memory_config["hidden_size"] != hidden_dim // 2:
            raise ValueError("Actor LSTM hidden_size must match its original Gaussian head")
        if memory_config is not None and memory_config["input_size"] != config["hidden_size"]:
            raise ValueError("LSTM input_size differs from Drive encoder output")
        self.encoder_config = config
        self.memory = build_drive_memory(config, device,
                                         hidden_size=None if memory_config is None else memory_config["hidden_size"])
        self.hidden_size = self.memory.hidden_size
        # Original Actor methods decode precomputed features through this identity.
        _init_gaussian_actor_heads(self, n_act, num_envs, hidden_dim,
                                   std_min, std_max, log_std_init, device)


    @torch.no_grad()
    def collect_actions(self, observations, state=None, is_deterministic=False):
        h, c = self.memory.step(observations, state)
        actions, _ = Actor.get_actions(self, h, is_deterministic=is_deterministic)
        return actions, (h, c)

    def sequence_actions(self, history, indices, is_deterministic=False, clip=None):
        features = self.memory.sequence(history)[indices]
        return Actor.forward(self, features, is_deterministic=is_deterministic, clip=clip)

    def forward(self, obs, is_deterministic=False, clip=None):
        raise ValueError("Recurrent Actor requires explicit history or collection state")

    def get_actions(self, obs, is_deterministic=False):
        raise ValueError("Use collect_actions for stateful recurrent collection")


class RecurrentCritic(Critic):
    def __init__(
        self,
        n_obs: int,
        n_act: int,
        hidden_dim: int,
        v_min: float,
        v_max: float,
        device: torch.device = None,
        *,
        encoder_config,
        memory_config=None,
    ):
        nn.Module.__init__(self)
        config = dict(encoder_config)
        if config["observation_size"] != n_obs:
            raise ValueError("Drive Critic observation size differs from the environment")
        layout_size = (config["ego_features"]
                       + config["max_partner_objects"] * config["partner_features"]
                       + config["max_road_objects"] * config["road_features"])
        if layout_size != n_obs:
            raise ValueError("Drive Critic requires the original observation feature layout")
        if memory_config is not None and memory_config["input_size"] != config["hidden_size"]:
            raise ValueError("LSTM input_size differs from Drive encoder output")
        self.encoder_config = config
        self.memory = build_drive_memory(config, device,
                                         hidden_size=None if memory_config is None else memory_config["hidden_size"])
        self.qnet1 = GaussianQNetwork(
            n_obs=self.memory.hidden_size,
            n_act=n_act,
            hidden_dim=hidden_dim,
            v_min=v_min,
            v_max=v_max,
            device=device,
        )
        self.qnet2 = GaussianQNetwork(
            n_obs=self.memory.hidden_size,
            n_act=n_act,
            hidden_dim=hidden_dim,
            v_min=v_min,
            v_max=v_max,
            device=device,
        )
        self.device = device


    def sequence_values(self, history, indices, actions):
        features = self.memory.sequence(history)[indices]
        return Critic.forward(self, features, actions)

    def forward(self, obs, actions):
        raise ValueError("Recurrent Critic requires explicit sampled history")


class GaussianActorHead(Actor):
    """Native Gaussian action branches consuming precomputed LSTM features."""

    def __init__(self, n_act, num_envs, hidden_dim, std_min, std_max,
                 log_std_init, device, feature_dim=None):
        nn.Module.__init__(self)
        self.n_act = n_act
        _init_gaussian_actor_heads(self, n_act, num_envs, hidden_dim,
                                   std_min, std_max, log_std_init, device, feature_dim=feature_dim)


class SharedRecurrentTarget(nn.Module):
    """Independent target memory and twin Q heads; no policy head."""

    def __init__(self, memory, critic_head):
        super().__init__()
        self.memory = memory
        self.critic_head = critic_head

    def sequence_values(self, history, indices, actions):
        features = self.memory.sequence(history)[indices]
        return self.critic_head(features, actions)


class SharedRecurrentModel(nn.Module):
    """One owner for online memory and disjoint Actor/twin-Q heads.

    Gradient isolation and optimizer ownership belong to the learner. The
    feature interfaces deliberately apply no implicit detach or no_grad.
    """

    def __init__(self, args, n_obs, n_act, encoder_config, device,
                 memory_config=None):
        super().__init__()
        from .settings import shared_model_spec, memory_from_spec

        self.model_spec = shared_model_spec(
            args, n_obs, encoder_config, memory_config=memory_config)
        memory = memory_from_spec(self.model_spec)['actor']
        self.memory = build_drive_memory(
            self.model_spec['actor_encoder'], device,
            hidden_size=memory['hidden_size'])
        self.hidden_size = self.memory.hidden_size
        self.actor_head = GaussianActorHead(
            n_act, args.num_envs, args.actor_hidden_dim, args.std_min,
            args.std_max, args.log_std_init, device)
        self.critic_head = Critic(
            n_obs=self.hidden_size, n_act=n_act,
            hidden_dim=args.critic_hidden_dim, v_min=args.v_min,
            v_max=args.v_max, device=device)

    def sequence_features(self, history):
        return self.memory.sequence(history)

    def policy_from_features(self, features, is_deterministic=False, clip=None):
        return self.actor_head(features, is_deterministic=is_deterministic, clip=clip)

    def values_from_features(self, features, actions):
        return self.critic_head(features, actions)

    @torch.no_grad()
    def collect_actions(self, observations, state=None, is_deterministic=False):
        h, c = self.memory.step(observations, state)
        actions, _ = self.actor_head.get_actions(h, is_deterministic=is_deterministic)
        return actions, (h, c)

    def make_target(self):
        from copy import deepcopy
        target = SharedRecurrentTarget(
            deepcopy(self.memory), deepcopy(self.critic_head))
        # deepcopy separates cuDNN's flat storage. Restore its layout once;
        # Parameter identities and the LSTM/Cell aliases remain unchanged.
        target.memory.lstm.flatten_parameters()
        target.requires_grad_(False)
        return target
