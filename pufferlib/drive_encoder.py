"""FastTD3 adapter of SPiCED's ego/partner/road encoder.

Source: Emerge-Lab/spiced_self_play, b930fd66, pufferlib/ocean/torch.py.
The released layer order and activations are retained. Missing objects are
masked before pooling; full FastTD3 heads live in fast_td3.py.
"""
import torch
from torch import nn
from torch.nn import functional as F

from pufferlib.pytorch import layer_init


def drive_encoder_config(env, input_size=64, hidden_size=256):
    return dict(
        observation_size=env.single_observation_space.shape[0],
        ego_features=env.ego_features,
        max_partner_objects=env.max_partner_objects,
        partner_features=env.partner_features,
        max_road_objects=env.max_road_objects,
        road_features=env.road_features,
        input_size=input_size,
        hidden_size=hidden_size,
        architecture_version=2,
    )


class DriveEncoder(nn.Module):
    def __init__(self, observation_size, ego_features, max_partner_objects,
                 partner_features, max_road_objects, road_features,
                 input_size=64, hidden_size=256, architecture_version=2):
        super().__init__()
        if architecture_version != 2:
            raise ValueError("Unsupported Drive encoder architecture version")
        if min(ego_features, max_partner_objects, partner_features,
               max_road_objects, road_features, input_size, hidden_size) <= 0:
            raise ValueError("Drive encoder dimensions must be positive")
        expected = ego_features + max_partner_objects * partner_features + max_road_objects * road_features
        if observation_size != expected:
            raise ValueError(f"Drive observation size {observation_size} != {expected}")
        self.observation_size = observation_size
        self.hidden_size = hidden_size
        self.ego_dim = ego_features
        self.max_partner_objects = max_partner_objects
        self.partner_features = partner_features
        self.max_road_objects = max_road_objects
        self.road_features = road_features

        def object_mlp(features):
            return nn.Sequential(
                layer_init(nn.Linear(features, input_size)),
                nn.LayerNorm(input_size),
                layer_init(nn.Linear(input_size, input_size)),
            )

        self.ego_encoder = object_mlp(ego_features)
        self.road_encoder = object_mlp(road_features + 6)
        self.partner_encoder = object_mlp(partner_features)
        self.shared_embedding = nn.Sequential(
            nn.GELU(),
            layer_init(nn.Linear(3 * input_size, hidden_size)),
        )

    def prepare_observations(self, observations, dtype=None):
        if observations.ndim != 2 or observations.shape[1] != self.observation_size:
            raise ValueError("Drive encoder expects a flat [batch, observation_size] tensor")
        partner_end = self.ego_dim + self.max_partner_objects * self.partner_features
        ego = observations[:, :self.ego_dim]
        partners = observations[:, self.ego_dim:partner_end].reshape(
            -1, self.max_partner_objects, self.partner_features)
        roads = observations[:, partner_end:].reshape(
            -1, self.max_road_objects, self.road_features)
        # The C environment zero-fills absent objects. Test all raw fields:
        # category 0 and objects on either coordinate axis are valid.
        partner_mask = partners.ne(0).any(-1)
        road_mask = roads.ne(0).any(-1)
        # Parse categories and masks before AMP rounding. Linear already casts
        # these continuous inputs to the autocast dtype on every forward.
        if dtype is None:
            device_type = observations.device.type
            dtype = (torch.get_autocast_dtype(device_type)
                     if torch.is_autocast_enabled(device_type) else observations.dtype)
        categories = roads[..., -1:].long()
        onehot = roads.new_zeros((*roads.shape[:-1], 7), dtype=dtype)
        onehot.scatter_(-1, categories, 1)
        roads = torch.cat((roads[..., :-1].to(dtype), onehot), dim=-1)
        return ego.to(dtype), partners.to(dtype), roads, partner_mask, road_mask

    @staticmethod
    def masked_max(features, mask):
        pooled = features.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values
        return torch.where(mask.any(1, keepdim=True), pooled, torch.zeros_like(pooled))

    def encode_objects(self, ego, partners, roads, partner_mask, road_mask):
        ego = self.ego_encoder(ego)
        partners = self.masked_max(self.partner_encoder(partners), partner_mask)
        roads = self.masked_max(self.road_encoder(roads), road_mask)
        return F.relu(self.shared_embedding(torch.cat((ego, roads, partners), dim=-1)))

    def forward(self, observations, objects=None):
        if objects is None:
            objects = self.prepare_observations(observations)
        return self.encode_objects(*objects)
