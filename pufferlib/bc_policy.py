"""BC models and checkpoint helpers shared by training and RL anchors."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical, Normal
import pufferlib.pytorch


class BCPolicy(nn.Module):
    """BC policy supporting both joint (single head) and independent (multi-head) action spaces."""

    def __init__(
        self,
        obs_dim,
        input_size,
        max_partner_objects,
        partner_features,
        max_road_objects,
        road_features,
        ego_dim,
        hidden_size,
        output_sizes,
        action_type="discrete",
        mask_partner_padding=False,
    ):
        super().__init__()

        self.action_type = action_type
        self.mask_partner_padding = mask_partner_padding
        self.log_std_min = -5.0
        self.log_std_max = 0.4
        self.num_heads = 3 if action_type == "continuous" else len(output_sizes)
        self.hidden_size = hidden_size
        self.obs_dim = obs_dim

        self.max_partner_objects = max_partner_objects
        self.partner_features = partner_features
        self.max_road_objects = max_road_objects
        self.road_features = road_features
        self.road_features_after_onehot = road_features + 6
        self.ego_dim = ego_dim

        self.ego_encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(self.ego_dim, input_size)),
            nn.ReLU(),
            nn.LayerNorm(input_size),
            pufferlib.pytorch.layer_init(nn.Linear(input_size, input_size)),
        )
        self.road_encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(self.road_features_after_onehot, input_size)),
            nn.ReLU(),
            nn.LayerNorm(input_size),
            pufferlib.pytorch.layer_init(nn.Linear(input_size, input_size)),
        )
        self.partner_encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(self.partner_features, input_size)),
            nn.ReLU(),
            nn.LayerNorm(input_size),
            pufferlib.pytorch.layer_init(nn.Linear(input_size, input_size)),
        )
        self.shared_embedding = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(3 * input_size, 512)),
            nn.ReLU(),
            pufferlib.pytorch.layer_init(nn.Linear(512, hidden_size)),
        )
        if action_type == "continuous":
            self.mu = nn.Linear(hidden_size, 3)
            self.log_std = nn.Linear(hidden_size, 3)
            # Same output limits and head initialization convention as FastDSAC/002.
            nn.init.uniform_(self.mu.weight, -0.001, 0.001)
            nn.init.zeros_(self.mu.bias)
            nn.init.uniform_(self.log_std.weight, -0.001, 0.001)
            nn.init.constant_(self.log_std.bias, -1.53601211637719)
        else:
            self.heads = nn.ModuleList([nn.Linear(hidden_size, s) for s in output_sizes])

    def encode_observations(self, observations, state=None):
        ego_dim = self.ego_dim
        partner_dim = self.max_partner_objects * self.partner_features
        ego_obs = observations[:, :ego_dim]
        partner_obs = observations[:, ego_dim : ego_dim + partner_dim]
        road_obs = observations[:, ego_dim + partner_dim :]

        partner_objects = partner_obs.view(-1, self.max_partner_objects, self.partner_features)
        road_objects = road_obs.view(-1, self.max_road_objects, self.road_features)
        road_continuous = road_objects[:, :, : self.road_features - 1]
        road_categorical = road_objects[:, :, self.road_features - 1]
        road_onehot = F.one_hot(road_categorical.long(), num_classes=7)
        road_objects = torch.cat([road_continuous, road_onehot], dim=2)

        ego_features = self.ego_encoder(ego_obs)
        partner_embeddings = self.partner_encoder(partner_objects)
        if getattr(self, "mask_partner_padding", False):
            valid = partner_objects.ne(0).any(dim=-1, keepdim=True)
            partner_embeddings = partner_embeddings.masked_fill(~valid, torch.finfo(partner_embeddings.dtype).min)
            partner_features = partner_embeddings.max(dim=1).values.masked_fill(~valid.any(dim=1), 0)
        else:
            partner_features = partner_embeddings.max(dim=1).values
        road_features, _ = self.road_encoder(road_objects).max(dim=1)

        concat_features = torch.cat([ego_features, road_features, partner_features], dim=1)
        return F.relu(self.shared_embedding(concat_features))

    def dist(self, obs):
        hidden = self.encode_observations(obs.float())
        if self.action_type == "continuous":
            mu = self.mu(hidden).clamp(-1, 1)
            std = self.log_std(hidden).clamp(self.log_std_min, self.log_std_max).exp()
            return [Normal(mu[:, i], std[:, i]) for i in range(3)]
        return [Categorical(logits=head(hidden)) for head in self.heads]

    def forward(self, obs, deterministic=False):
        dists = self.dist(obs)
        if self.action_type == "continuous":
            return torch.stack([d.loc if deterministic else d.sample() for d in dists], dim=-1)
        actions = [d.logits.argmax(dim=-1) if deterministic else d.sample() for d in dists]
        return actions[0] if self.num_heads == 1 else torch.stack(actions, dim=-1)

    def get_action_dist_logits(self, obs):
        """Discrete head logits, or a diagonal Normal for the continuous adapter."""
        dists = self.dist(obs)
        if self.action_type == "continuous":
            return Normal(torch.stack([d.loc for d in dists], -1), torch.stack([d.scale for d in dists], -1))
        return [d.logits for d in dists]

    def _log_prob(self, obs, expert_actions):
        dists = self.dist(obs)
        if self.action_type == "continuous":
            return sum(d.log_prob(expert_actions[:, i]).mean() for i, d in enumerate(dists)) / self.num_heads
        if self.num_heads == 1:
            return dists[0].log_prob(expert_actions.squeeze(-1).long()).mean()
        log_prob = sum(d.log_prob(expert_actions[:, i].long()).mean() for i, d in enumerate(dists))
        return log_prob / self.num_heads

    def _entropy(self, obs):
        dists = self.dist(obs)
        if self.num_heads == 1:
            return dists[0].entropy().mean().item()
        return {f"entropy_head_{i}": d.entropy().mean().item() for i, d in enumerate(dists)}


def save_checkpoint(path: str, policy: BCPolicy, metrics: dict):
    """Save model weights and performance metrics together.

    The checkpoint dict contains:
        "model_state_dict" : policy.state_dict()
        "metrics"          : {
            "num_maps"         : int,
            "val_accuracy"     : float,
            "train_accuracy"   : float,
            "train_loss"       : float,
            "val_loss"         : float,
        }

    Metrics are explicitly cast to plain Python scalars so the checkpoint
    is safe to load with weights_only=True (numpy scalars are not allowlisted
    by default in PyTorch >= 2.6).
    """
    clean_metrics = {k: v.item() if hasattr(v, "item") else v for k, v in metrics.items()}
    checkpoint = {
        "model_state_dict": policy.state_dict(),
        "metrics": clean_metrics,
    }
    if policy.action_type == "continuous":
        checkpoint["action_type"] = "continuous"
        checkpoint["action_schema"] = "delta_local_normalized_3.5_0.1_pi_over_6"
        checkpoint["log_std_bounds"] = [policy.log_std_min, policy.log_std_max]
        checkpoint["expert_action_clipped"] = True
        checkpoint["valid_transition_pairs"] = True
        checkpoint["mask_partner_padding"] = getattr(policy, "mask_partner_padding", False)
    torch.save(checkpoint, path)


def load_bc_policy(
    checkpoint_path: str,
    obs_dim: int,
    input_size: int,
    max_partner_objects: int,
    partner_features: int,
    max_road_objects: int,
    road_features: int,
    ego_dim: int,
    hidden_size: int,
    output_sizes: list,
    device: str = "cpu",
    action_type: str = "discrete",
) -> tuple[BCPolicy, dict]:
    """Load a BCPolicy from a checkpoint file.

    Supports both the legacy format (bare state_dict) and the new format
    (dict with 'model_state_dict' and 'metrics' keys).

    Returns:
        policy  : BCPolicy with weights loaded, set to eval() and frozen.
        metrics : Performance metrics dict (empty dict for legacy checkpoints).
    """
    import numpy as np

    # weights_only=True is the safe default in PyTorch >= 2.6. Legacy checkpoints
    # may contain numpy scalars in the metrics dict, so we allowlist that type.
    with torch.serialization.safe_globals([np.core.multiarray.scalar]):
        raw = torch.load(checkpoint_path, map_location=device, weights_only=True)

    if raw.get("action_type", "discrete") != action_type:
        raise ValueError("BC checkpoint action_type differs from requested policy")
    mask_partner_padding = False
    if action_type == "continuous":
        if raw.get("action_schema") != "delta_local_normalized_3.5_0.1_pi_over_6":
            raise ValueError("BC anchor requires normalized continuous delta_local actions")
        bounds = raw.get("log_std_bounds")
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or not all(np.isfinite(value) for value in bounds) or bounds[0] >= bounds[1]):
            raise ValueError("Invalid BC checkpoint log_std_bounds")
        if obs_dim != ego_dim + max_partner_objects * partner_features + max_road_objects * road_features:
            raise ValueError("BC observation layout differs from environment dimensions")
        mask_partner_padding = raw.get("mask_partner_padding", False)
        if type(mask_partner_padding) is not bool:
            raise ValueError("Invalid BC checkpoint mask_partner_padding flag")

    policy = BCPolicy(
        obs_dim=obs_dim,
        input_size=input_size,
        max_partner_objects=max_partner_objects,
        partner_features=partner_features,
        max_road_objects=max_road_objects,
        road_features=road_features,
        ego_dim=ego_dim,
        hidden_size=hidden_size,
        output_sizes=output_sizes,
        action_type=action_type,
        mask_partner_padding=mask_partner_padding,
    ).to(device)

    if action_type == "continuous":
        policy.log_std_min, policy.log_std_max = map(float, bounds)

    if isinstance(raw, dict) and "model_state_dict" in raw:
        # New format
        policy.load_state_dict(raw["model_state_dict"])
        metrics = raw.get("metrics", {})
    else:
        # Legacy format: raw is the state_dict itself
        policy.load_state_dict(raw)
        metrics = {}

    policy.eval()
    for p in policy.parameters():
        p.requires_grad = False

    if metrics:
        print(
            f"Loaded BC policy from {checkpoint_path} | "
            f"num_maps={metrics.get('num_maps', 'N/A')}  "
            f"val_acc={metrics.get('val_accuracy', float('nan')):.4f}  "
            f"val_loss={metrics.get('val_loss', float('nan')):.4f}"
        )
    else:
        print(f"Loaded BC policy from {checkpoint_path} (legacy checkpoint, no metrics)")

    return policy, metrics
