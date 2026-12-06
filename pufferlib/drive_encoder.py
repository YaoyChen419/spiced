"""SPiCED's original Drive observation encoder, reusable without PPO heads.

Module names, initialization and observation processing match ocean.torch.Drive.
Defaults match Drive's direct constructor; project policy config supplies 64/256.
"""
from torch import nn
import torch
import torch.nn.functional as F

import pufferlib.pytorch


def drive_encoder_config(env, input_size=128, hidden_size=128):
    config = dict(
        observation_size=env.single_observation_space.shape[0],
        ego_features=env.ego_features,
        max_partner_objects=env.max_partner_objects,
        partner_features=env.partner_features,
        max_road_objects=env.max_road_objects,
        road_features=env.road_features,
        input_size=input_size,
        hidden_size=hidden_size,
    )
    if getattr(env, "grouped_observations", False):
        config["grouped_observations"] = True
    if getattr(env, "mask_partner_padding", False):
        config["mask_partner_padding"] = True
    return config


# Raw slot widths follow grouped_observation_config.h; category expansion happens only in the encoder.
GROUPED_SLOT_SPECS = (
    ("partner", 31, 11, (4,)),
    ("lane", 80, 10, ()),
    ("boundary", 48, 7, (2,)),
    ("traffic_control", 4, 9, (4, 5)),
    ("area", 16, 7, (3,)),
)


def grouped_observation_size(ego_features, max_partner_objects):
    return ego_features + sum((max_partner_objects if name == "partner" else slots) * width
                              for name, slots, width, _ in GROUPED_SLOT_SPECS) + 5


class DriveEncoder(nn.Module):
    def __init__(self, observation_size, ego_features, max_partner_objects,
                 partner_features, max_road_objects, road_features,
                 input_size=128, hidden_size=128, mask_partner_padding=False, grouped_observations=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.observation_size = observation_size
        self.max_partner_objects = max_partner_objects
        self.partner_features = partner_features
        self.mask_partner_padding = mask_partner_padding
        self.max_road_objects = max_road_objects
        self.road_features = road_features
        self.road_features_after_onehot = road_features + 6  # 6 is the number of one-hot encoded categories
        self.ego_dim = ego_features
        self.grouped_observations = grouped_observations
        if grouped_observations:
            self.ego_encoder = self._grouped_encoder(ego_features + 3, input_size)
            self.slot_encoders = nn.ModuleDict({
                name: self._grouped_encoder(width-len(categories)+sum(categories), input_size)
                for name, _, width, categories in GROUPED_SLOT_SPECS
            })
            self.shared_embedding = nn.Sequential(
                nn.GELU(), pufferlib.pytorch.layer_init(nn.Linear(6*input_size, hidden_size)))
            return

        self.ego_encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(self.ego_dim, input_size)),
            nn.LayerNorm(input_size),
            # nn.ReLU(),
            pufferlib.pytorch.layer_init(nn.Linear(input_size, input_size)),
        )

        self.road_encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(self.road_features_after_onehot, input_size)),
            nn.LayerNorm(input_size),
            # nn.ReLU(),
            pufferlib.pytorch.layer_init(nn.Linear(input_size, input_size)),
        )

        self.partner_encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(self.partner_features, input_size)),
            nn.LayerNorm(input_size),
            # nn.ReLU(),
            pufferlib.pytorch.layer_init(nn.Linear(input_size, input_size)),
        )

        self.shared_embedding = nn.Sequential(
            nn.GELU(),
            pufferlib.pytorch.layer_init(nn.Linear(3 * input_size, hidden_size)),
        )
    @staticmethod
    def _grouped_encoder(width, hidden):
        return nn.Sequential(pufferlib.pytorch.layer_init(nn.Linear(width, hidden)),
                             nn.LayerNorm(hidden), nn.ReLU(),
                             pufferlib.pytorch.layer_init(nn.Linear(hidden, hidden)))

    def _encode_grouped(self, observations):
        # OpenGigaFlow uses explicit valid counts: an all-zero real row stays valid.
        counts = observations[:, -5:].long()
        ego = observations[:, :self.ego_dim]
        ego_type = F.one_hot(ego[:, 10].long(), num_classes=4).to(ego.dtype)
        parts = [self.ego_encoder(torch.cat([ego[:, :10], ego_type, ego[:, 11:]], dim=1))]
        offset = self.ego_dim
        for group, (name, capacity, width, categories) in enumerate(GROUPED_SLOT_SPECS):
            if name == "partner":
                capacity = self.max_partner_objects
            objects = observations[:, offset:offset+capacity*width].reshape(-1, capacity, width)
            offset += capacity*width
            if categories:
                continuous = width-len(categories)
                objects = torch.cat([objects[:, :, :continuous]] + [
                    F.one_hot(objects[:, :, continuous+i].long(), num_classes=n).to(objects.dtype)
                    for i, n in enumerate(categories)], dim=2)
            encoded = self.slot_encoders[name](objects)
            mask = torch.arange(capacity, device=observations.device)[None, :] < counts[:, group, None]
            pooled = encoded.masked_fill(~mask[:, :, None], torch.finfo(encoded.dtype).min).max(dim=1).values
            parts.append(torch.where(counts[:, group, None] > 0, pooled, torch.zeros_like(pooled)))
        return F.relu(self.shared_embedding(torch.cat(parts, dim=1)))

    def encode_observations(self, observations, state=None):
        if self.grouped_observations:
            return self._encode_grouped(observations)
        ego_dim = self.ego_dim
        partner_dim = self.max_partner_objects * self.partner_features
        road_dim = self.max_road_objects * self.road_features
        ego_obs = observations[:, :ego_dim]
        partner_obs = observations[:, ego_dim : ego_dim + partner_dim]
        road_obs = observations[:, ego_dim + partner_dim : ego_dim + partner_dim + road_dim]

        partner_objects = partner_obs.view(-1, self.max_partner_objects, self.partner_features)

        road_objects = road_obs.view(-1, self.max_road_objects, self.road_features)
        road_continuous = road_objects[:, :, : self.road_features - 1]
        road_categorical = road_objects[:, :, self.road_features - 1]
        road_onehot = F.one_hot(road_categorical.long(), num_classes=7)  # Shape: [batch, ROAD_MAX_OBJECTS, 7]
        road_objects = torch.cat([road_continuous, road_onehot], dim=2)
        ego_features = self.ego_encoder(ego_obs)
        partner_embeddings = self.partner_encoder(partner_objects)
        if getattr(self, "mask_partner_padding", False):
            valid_partners = partner_objects.ne(0).any(dim=-1, keepdim=True)
            # Keep empty rows finite throughout the compiled backward.
            partner_embeddings = partner_embeddings.masked_fill(
                ~valid_partners, torch.finfo(partner_embeddings.dtype).min
            )
            partner_features, _ = partner_embeddings.max(dim=1)
            partner_features = partner_features.masked_fill(~valid_partners.any(dim=1), 0)
        else:
            partner_features, _ = partner_embeddings.max(dim=1)
        road_features, _ = self.road_encoder(road_objects).max(dim=1)

        concat_features = torch.cat([ego_features, road_features, partner_features], dim=1)

        # Pass through shared embedding
        embedding = F.relu(self.shared_embedding(concat_features))
        # embedding = self.shared_embedding(concat_features)
        return embedding


    def forward(self, observations, state=None):
        return self.encode_observations(observations, state=state)
