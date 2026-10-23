"""Feed-forward SPiCED Drive features before independent native FlashSAC heads.

Drive modules/pooling follow pufferlib.ocean.torch.Drive. No losses, replay,
exploration or recurrent state are defined here. Native construction is reused
with isolated function globals, so optimizers/EMA see the final full models.
"""
from types import FunctionType

import torch
from torch import nn
from torch.nn import functional as F

from pufferlib.ocean.torch import Drive
from pufferlib.flashsac_models import _official_networks

native = _official_networks()
from pufferlib.flashsac_native_critic import FlashSACDoubleCritic


class DriveFeatures(Drive):
    def __init__(self, env, policy_config):
        super().__init__(env, **policy_config)
        # Keep the project's module initialization; unused PPO heads are not
        # part of the final module, optimizer, checkpoint or forward computation.
        del self.actor
        del self.value_fn

    def prepare(self, observations):
        """No-parameter parsing, shared by the two independent Q encoders."""
        ego_dim = self.ego_dim
        partner_dim = self.max_partner_objects * self.partner_features
        road_dim = self.max_road_objects * self.road_features
        ego = observations[:, :ego_dim]
        partner = observations[:, ego_dim:ego_dim + partner_dim].reshape(
            -1, self.max_partner_objects, self.partner_features)
        road = observations[:, ego_dim + partner_dim:ego_dim + partner_dim + road_dim].reshape(
            -1, self.max_road_objects, self.road_features)
        continuous = road[:, :, :self.road_features - 1]
        # Parse raw categories before Linear/autocast. No new mask or scaling.
        onehot = F.one_hot(road[:, :, self.road_features - 1].long(), num_classes=7)
        road = torch.cat((continuous, onehot.to(continuous.dtype)), dim=2)
        return ego, partner, road

    def encode_prepared(self, parts):
        ego, partner, road = parts
        ego = self.ego_encoder(ego)
        partner = self.partner_encoder(partner).max(dim=1).values
        road = self.road_encoder(road).max(dim=1).values
        return F.relu(self.shared_embedding(torch.cat((ego, road, partner), dim=1)))

    def forward(self, observations):
        return self.encode_prepared(self.prepare(observations))


class DriveActor(nn.Module):
    is_recurrent = False

    def __init__(self, env, policy_config, *, num_blocks, input_dim, hidden_dim, action_dim):
        super().__init__()
        self.features = DriveFeatures(env, policy_config)
        if input_dim != self.features.observation_size:
            raise ValueError('Drive Actor expects the complete original observation')
        self.head = native.FlashSACActor(
            num_blocks=num_blocks, input_dim=self.features.hidden_size,
            hidden_dim=hidden_dim, action_dim=action_dim)

    def forward(self, observations, training):
        return self.head(self.features(observations), training=training)

    def get_mean_and_std(self, observations, training):
        return self.head.get_mean_and_std(self.features(observations), training=training)


class DriveDoubleCritic(nn.Module):
    def __init__(self, env, policy_config, *, num_blocks, input_dim, hidden_dim,
                 num_bins, min_v, max_v, num_qs=2):
        super().__init__()
        self.num_qs = num_qs
        self.features = nn.ModuleList(DriveFeatures(env, policy_config) for _ in range(num_qs))
        action_dim = env.single_action_space.shape[-1]
        if input_dim != self.features[0].observation_size + action_dim:
            raise ValueError('Drive Critic expects original observation plus action')
        self.head = FlashSACDoubleCritic(
            num_blocks=num_blocks, input_dim=self.features[0].hidden_size + action_dim,
            hidden_dim=hidden_dim, num_bins=num_bins, min_v=min_v, max_v=max_v, num_qs=num_qs)

    def forward(self, observations, actions, training):
        parts = self.features[0].prepare(observations)
        # Only parameter-free input parsing is shared; each Q has its own full
        # Drive encoder and the original head retains fused ensemble operations.
        features = torch.stack([encoder.encode_prepared(parts) for encoder in self.features])
        return self.head(features, actions, training=training)


def _with_globals(function, **overrides):
    return FunctionType(function.__code__, dict(function.__globals__, **overrides),
                        name=function.__name__, argdefs=function.__defaults__,
                        closure=function.__closure__)


def initialize_drive_agent(learner, env, cfg, policy_config):
    """Replace construction inputs only, before native optimizer/EMA creation.

    The __class__ closure is preserved for the official zero-argument super().
    No module-global patch, duplicate bare networks, or post-optimizer swap.
    """
    from flash_rl.agents.flashSAC import agent

    def actor(**kwargs):
        return DriveActor(env, policy_config, **kwargs)

    def critic(**kwargs):
        return DriveDoubleCritic(env, policy_config, **kwargs)

    factory = _with_globals(agent._init_flashsac_networks,
                            FlashSACActor=actor, FlashSACDoubleCritic=critic)
    initialize = _with_globals(agent.FlashSACAgent.__init__, _init_flashsac_networks=factory)
    initialize(learner, env.single_observation_space, env.single_action_space, {}, cfg)
