"""
BC Policy training script with SwanLab logging.

Usage:
    python examples/train_bc_policy.py train                        # single run, default config
    python examples/train_bc_policy.py train --dynamics classic     # single run, classic dynamics
    python examples/train_bc_policy.py train --map-dir path/to/maps --num-maps 25000
    python examples/train_bc_policy.py --dynamics classic
"""

import argparse
import os
import swanlab
import json
import tempfile
import shutil
import random
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
from torch.distributions.categorical import Categorical
from torch.distributions import Normal
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pufferlib.pufferl import load_config, load_env
from pufferlib.ocean.drive import binding
import pufferlib
import pufferlib.models

CHECKPOINT_PATH = "models/anchors"
os.makedirs(CHECKPOINT_PATH, exist_ok=True)
NUM_MAPS = 12000
MAP_DIR = "resources/drive/binaries/training"

# Defined in drive.h
NUM_DX = binding.NUM_DX_BINS
NUM_DY = binding.NUM_DY_BINS
NUM_YAW = binding.NUM_YAW_BINS
MAX_DX = 3.5
MAX_DY = 0.1
MAX_DYAW = np.pi / 6.0

DX_STEP = 2 * MAX_DX / (NUM_DX - 1)
DY_STEP = 2 * MAX_DY / (NUM_DY - 1)
YAW_STEP = 2 * MAX_DYAW / (NUM_YAW - 1)

HEAD_STEP_SIZES = {"dx": DX_STEP, "dy": DY_STEP, "dyaw": YAW_STEP}

_log_step = 0


def log(data):
    global _log_step
    swanlab.log(data, step=_log_step)
    _log_step += 1


def log_video(path, caption):
    # SwanLab accepts GIF: retain all frames and timing from the original MP4.
    import subprocess
    with tempfile.TemporaryDirectory() as directory:
        gif = os.path.join(directory, "rollout.gif")
        subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-loop", "0", gif], check=True)
        log({"rollout_video": swanlab.Video(gif, caption=caption)})


# ---------------------------------------------------------------------------
# Multi-run config
# ---------------------------------------------------------------------------
NUM_MAPS_SWEEP = [67, 200, 1200, 12_000]  # 10 min, 30 min, 3 hr, 30 hr

TRAIN_DEFAULTS = {
    "learning_rate": 1e-4,
    "log_std_min": -5.0,
    "input_size": 128,
    "hidden_size": 512,
    "batch_size": 2048,
    "resample_every_n_epochs": 2,  # Resample after k full passes through the dataset
    "epochs": 5000,
    "num_maps": NUM_MAPS,
    "eval_frequency": 100,  # Validation dataset
    "val_patience": 3,  # Stop if val loss doesn't improve for this many eval checks
}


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
        log_std_min=-5.0,
    ):
        super().__init__()

        if not np.isfinite(log_std_min) or log_std_min >= 0.4:
            raise ValueError("log_std_min must be finite and below 0.4")
        self.log_std_min = float(log_std_min)
        self.log_std_max = 0.4
        self.action_type = action_type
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
        partner_features, _ = self.partner_encoder(partner_objects).max(dim=1)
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


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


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
    ).to(device)

    import numpy as np

    # weights_only=True is the safe default in PyTorch >= 2.6. Legacy checkpoints
    # may contain numpy scalars in the metrics dict, so we allowlist that type.
    with torch.serialization.safe_globals([np.core.multiarray.scalar]):
        raw = torch.load(checkpoint_path, map_location=device, weights_only=True)

    if raw.get("action_type", "discrete") != action_type:
        raise ValueError("BC checkpoint action_type differs from requested policy")
    if action_type == "continuous":
        bounds = raw.get("log_std_bounds", [-5.0, 0.4])
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or not all(np.isfinite(value) for value in bounds) or bounds[0] >= bounds[1]):
            raise ValueError("Invalid BC checkpoint log_std_bounds")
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_output_sizes(dynamics_model):
    if dynamics_model == "classic":
        return [binding.NUM_ACCEL_BINS * binding.NUM_STEER_BINS]
    if dynamics_model == "delta_local":
        return [binding.NUM_DX_BINS, binding.NUM_DY_BINS, binding.NUM_YAW_BINS]
    raise ValueError(f"Unknown dynamics model: {dynamics_model}")


def build_env_args(dynamics_model, num_maps, action_type="discrete"):
    args = load_config("puffer_drive")
    args["vec"]["backend"] = "Serial"
    args["env"]["num_maps"] = num_maps
    args["env"]["map_dir"] = MAP_DIR
    args["env"]["reg_mode"] = "log_prob_direct"
    args["env"]["dynamics_model"] = dynamics_model
    if action_type == "continuous":
        if dynamics_model != "delta_local":
            raise ValueError("FastDSAC BC supports continuous delta_local only")
        args["env"]["action_type"] = "continuous"
        args["env"]["reg_mode"] = "None"  # Collect explicitly in load_data; no discrete regularizer.
    args["rnn_name"] = None
    args["env"]["fix_lambdas"] = True
    args["env"]["fix_rewards"] = True
    args["env"]["lambda_value"] = 0.0
    args["env"]["control_mode"] = "control_sdc_only"
    args["env"]["episode_length"] = 91
    args["env"]["num_agents"] = 128
    return args


_cumulative_unique_hashes: set = set()


def load_data(driver_env, sequence_length=0):
    driver_env.resample_maps()
    continuous = driver_env._action_type_flag == 1
    total_samples, unique_samples = driver_env._prepare_human_data(continuous=continuous, sequence_length=sequence_length)
    expert_actions = driver_env.expert_actions_continuous if continuous else driver_env.expert_actions_discrete

    obs_np = driver_env.expert_observations_full.numpy()
    act_np = expert_actions.numpy()
    batch_hashes = {driver_env._hash_pair(obs_np[i], act_np[i]) for i in range(len(obs_np))}
    _cumulative_unique_hashes.update(batch_hashes)

    print(
        f"Resampled: {total_samples} samples ({unique_samples} unique, {len(_cumulative_unique_hashes)} cumulative unique)"
    )
    log(
        {
            "data/total_samples": total_samples,
            "data/unique_samples": unique_samples,
            "data/cumulative_unique_samples": len(_cumulative_unique_hashes),
        }
    )
    obs = driver_env.expert_observations_full.float()
    actions = expert_actions.float() if continuous else expert_actions.long()

    return TensorDataset(obs, actions)


def compute_head_metrics(policy, batch_obs, batch_actions, bin_tolerance=5):
    """Per-head accuracy within k bins and mean absolute error in physical units."""
    head_names = ["dx", "dy", "dyaw"]
    with torch.no_grad():
        dists = policy.dist(batch_obs)
        result = {}
        for i, d in enumerate(dists):
            name = head_names[i] if i < len(head_names) else f"head_{i}"
            step = HEAD_STEP_SIZES.get(name, 1.0)

            target = batch_actions[:, i] if batch_actions.dim() > 1 else batch_actions.squeeze(-1)
            if policy.action_type == "continuous":
                bins = [NUM_DX, NUM_DY, NUM_YAW][i]
                pred = ((d.loc.clamp(-1, 1) + 1) * (bins - 1) / 2).round()
                target_bins = ((target.clamp(-1, 1) + 1) * (bins - 1) / 2).round()
                abs_bin_err = (pred - target_bins).abs()
                physical_mae = (d.loc - target).abs().mean().item() * [MAX_DX, MAX_DY, MAX_DYAW][i]
            else:
                pred = d.logits.argmax(dim=-1)
                abs_bin_err = (pred - target.long()).abs().float()
                physical_mae = (abs_bin_err * step).mean().item()

            # Tolerance is in bin space; label shows equivalent physical value
            phys_tol = bin_tolerance * step
            result[f"acc_within_{bin_tolerance}bins_{name}"] = (abs_bin_err <= bin_tolerance).float().mean().item()
            result[f"mean_abs_err_{name}"] = physical_mae

    return result


def compute_accuracy(policy, batch_obs, batch_actions):
    with torch.no_grad():
        pred = policy(batch_obs, deterministic=True)
        if policy.action_type == "continuous":
            bins = pred.new_tensor([NUM_DX, NUM_DY, NUM_YAW]) - 1
            pred = ((pred.clamp(-1, 1) + 1) * bins / 2).round()
            batch_actions = ((batch_actions.clamp(-1, 1) + 1) * bins / 2).round()
        if policy.num_heads == 1:
            return (batch_actions.squeeze(-1) == pred).float().mean().item()
        return (batch_actions == pred).float().mean(dim=0).mean().item()


def save_action_distribution_plot(policy, dataset, dynamics_model, num_maps, run_id, device):
    for batch_obs, batch_actions in DataLoader(dataset, batch_size=len(dataset)):
        all_obs = batch_obs
        all_actions = batch_actions.numpy()

    EXPERT_COLOR = "tab:green"
    LEARNED_COLOR = "tab:blue"
    GRID_KW = dict(alpha=0.25, linestyle="--", linewidth=0.6)

    sns.set_theme(style="white", context="notebook")

    def style_axis(ax, title, xlabel, color):
        ax.set_title(title, fontsize=11, color=color, pad=8)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.axvline(x=0, color="#888", linestyle=":", linewidth=1, alpha=0.7, zorder=1)
        ax.grid(True, **GRID_KW)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=11)

    def plot_dist(ax, vals, color, bins, rng):
        ax.hist(
            vals,
            bins=bins,
            range=rng,
            color=color,
            alpha=1.0,
            edgecolor="white",
            linewidth=0.2,
            zorder=2,
        )

    if dynamics_model == "classic":
        NUM_STEER = binding.NUM_STEER_BINS
        NUM_ACCEL = binding.NUM_ACCEL_BINS
        accel_step = 8.0 / (NUM_ACCEL - 1)
        steer_step = 2.0 / (NUM_STEER - 1)

        accel_idx = all_actions.flatten().astype(int) // NUM_STEER
        steer_idx = all_actions.flatten().astype(int) % NUM_STEER
        accel_vals = -4.0 + accel_idx * accel_step
        steer_vals = -1.0 + steer_idx * steer_step

        policy.eval()
        with torch.no_grad():
            pred = policy(all_obs.to(device), deterministic=True).cpu().numpy().flatten()
        pred_accel_idx = pred.astype(int) // NUM_STEER
        pred_steer_idx = pred.astype(int) % NUM_STEER
        pred_accel_vals = -4.0 + pred_accel_idx * accel_step
        pred_steer_vals = -1.0 + pred_steer_idx * steer_step

        n_expert_steer = (steer_idx != NUM_STEER // 2).sum()
        n_pred_steer = (pred_steer_idx != NUM_STEER // 2).sum()

        fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)
        fig.suptitle(
            f"Expert vs Learned Action Distributions  ·  {len(all_actions):,} samples  ·  "
            f"{dynamics_model}  ·  {num_maps} maps",
            fontsize=13,
            weight="semibold",
        )

        rows = [
            (
                "Steering",
                "Steering (rad)",
                NUM_STEER,
                (-1.0, 1.0),
                steer_vals,
                pred_steer_vals,
                f"non-zero: {n_expert_steer:,}",
                f"non-zero: {n_pred_steer:,}",
            ),
            ("Acceleration", "Acceleration (m/s²)", NUM_ACCEL, (-4.0, 4.0), accel_vals, pred_accel_vals, "", ""),
        ]
        for r, (name, xlabel, bins, rng, ev, lv, e_extra, l_extra) in enumerate(rows):
            e_title = f"Expert · {name}" + (f"  ({e_extra})" if e_extra else "")
            l_title = f"Learned · {name}" + (f"  ({l_extra})" if l_extra else "")
            plot_dist(axes[r, 0], ev, EXPERT_COLOR, bins, rng)
            plot_dist(axes[r, 1], lv, LEARNED_COLOR, bins, rng)
            style_axis(axes[r, 0], e_title, xlabel, EXPERT_COLOR)
            style_axis(axes[r, 1], l_title, xlabel, LEARNED_COLOR)
            # match y-limits across the row for a fair visual comparison
            ymax = max(axes[r, 0].get_ylim()[1], axes[r, 1].get_ylim()[1])
            axes[r, 0].set_ylim(0, ymax)
            axes[r, 1].set_ylim(0, ymax)

    elif dynamics_model == "delta_local":
        NUM_DX = binding.NUM_DX_BINS
        NUM_DY = binding.NUM_DY_BINS
        NUM_YAW = binding.NUM_YAW_BINS
        MAX_DX = 3.5 if policy.action_type == "continuous" else 3.0
        MAX_DY = 0.1
        MAX_DYAW = np.pi / 6.0

        dx_step = 2 * MAX_DX / (NUM_DX - 1)
        dy_step = 2 * MAX_DY / (NUM_DY - 1)
        yaw_step = 2 * MAX_DYAW / (NUM_YAW - 1)

        if policy.action_type == "continuous":
            all_actions = (all_actions + 1) * np.array([NUM_DX-1, NUM_DY-1, NUM_YAW-1]) / 2
        expert_dx_vals = -MAX_DX + all_actions[:, 0].astype(int) * dx_step
        expert_dy_vals = -MAX_DY + all_actions[:, 1].astype(int) * dy_step
        expert_yaw_vals = -MAX_DYAW + all_actions[:, 2].astype(int) * yaw_step

        policy.eval()
        with torch.no_grad():
            pred = policy(all_obs.to(device), deterministic=True).cpu().numpy()
        if policy.action_type == "continuous":
            pred = (pred + 1) * np.array([NUM_DX-1, NUM_DY-1, NUM_YAW-1]) / 2
        pred_dx_vals = -MAX_DX + pred[:, 0].astype(int) * dx_step
        pred_dy_vals = -MAX_DY + pred[:, 1].astype(int) * dy_step
        pred_yaw_vals = -MAX_DYAW + pred[:, 2].astype(int) * yaw_step
        if policy.action_type == "continuous":
            expert_dx_vals = -MAX_DX + all_actions[:, 0] * dx_step
            expert_dy_vals = -MAX_DY + all_actions[:, 1] * dy_step
            expert_yaw_vals = -MAX_DYAW + all_actions[:, 2] * yaw_step
            pred_dx_vals = -MAX_DX + pred[:, 0] * dx_step
            pred_dy_vals = -MAX_DY + pred[:, 1] * dy_step
            pred_yaw_vals = -MAX_DYAW + pred[:, 2] * yaw_step

        fig, axes = plt.subplots(3, 2, figsize=(13, 11), constrained_layout=True)
        fig.suptitle(
            f"Expert vs Learned Action Distributions  ·  {len(all_actions):,} samples  ·  "
            f"{dynamics_model}  ·  {num_maps} maps",
            fontsize=13,
        )

        rows = [
            ("ΔX", "ΔX (m)", NUM_DX, (-MAX_DX, MAX_DX), expert_dx_vals, pred_dx_vals),
            ("ΔY", "ΔY (m)", NUM_DY, (-MAX_DY, MAX_DY), expert_dy_vals, pred_dy_vals),
            ("ΔYaw", "ΔYaw (rad)", NUM_YAW, (-MAX_DYAW, MAX_DYAW), expert_yaw_vals, pred_yaw_vals),
        ]
        for r, (name, xlabel, bins, rng, ev, lv) in enumerate(rows):
            plot_dist(axes[r, 0], ev, EXPERT_COLOR, bins, rng)
            plot_dist(axes[r, 1], lv, LEARNED_COLOR, bins, rng)
            style_axis(axes[r, 0], f"Expert · {name}", xlabel, EXPERT_COLOR)
            style_axis(axes[r, 1], f"Learned · {name}", xlabel, LEARNED_COLOR)
            ymax = max(axes[r, 0].get_ylim()[1], axes[r, 1].get_ylim()[1])
            axes[r, 0].set_ylim(0, ymax)
            axes[r, 1].set_ylim(0, ymax)

    else:
        return

    sns.despine(fig=fig)
    log({"action_distribution": swanlab.Image(fig)})
    plt.close(fig)


def evaluate(policy, dataloader, device, bin_tolerance=5):
    policy.eval()
    losses, accuracies, counts = [], [], []
    entropy_accum = {}
    head_metrics_accum = {}

    with torch.no_grad():
        for batch_obs, batch_actions in dataloader:
            batch_obs = batch_obs.to(device)
            batch_actions = batch_actions.to(device)

            loss = -policy._log_prob(batch_obs, batch_actions.float())
            accuracy = compute_accuracy(policy, batch_obs, batch_actions)
            entropy = policy._entropy(batch_obs)
            head_metrics = compute_head_metrics(policy, batch_obs, batch_actions, bin_tolerance)

            counts.append(len(batch_obs))
            losses.append(loss.item())
            accuracies.append(accuracy)
            if isinstance(entropy, dict):
                for k, v in entropy.items():
                    entropy_accum.setdefault(k, []).append(v)
            else:
                entropy_accum.setdefault("entropy", []).append(entropy)
            for k, v in head_metrics.items():
                head_metrics_accum.setdefault(k, []).append(v)

    policy.train()
    return {
        "loss": np.average(losses, weights=counts),
        "accuracy": np.average(accuracies, weights=counts),
        **{k: np.average(v, weights=counts) for k, v in entropy_accum.items()},
        **{k: np.average(v, weights=counts) for k, v in head_metrics_accum.items()},
    }


def record_rollout_video(policy, dynamics_model, device, video_dir="bc_eval_videos"):
    """Run one closed-loop rollout with headless rendering and log a video per map to SwanLab."""
    import glob
    import shutil

    args = build_env_args(dynamics_model, num_maps=1, action_type=policy.action_type)
    args["env"]["map_dir"] = MAP_DIR
    args["env"]["control_mode"] = "control_sdc_only"
    args["env"]["termination_mode"] = 1
    args["env"]["obs_partner_noise_speed"] = 0.0
    args["env"]["obs_partner_noise_pos"] = 0.0
    args["env"]["async_resets"] = False
    args["env"]["resample_frequency"] = 0
    args["env"]["fix_lambdas"] = True
    args["env"]["fix_rewards"] = True
    args["env"]["num_agents"] = 64
    args["env"]["episode_length"] = 91
    args["env"]["num_maps"] = NUM_MAPS
    args["vec"] = dict(backend="PufferEnv", num_envs=1)

    env = load_env("puffer_drive", args)

    episode_length = env.driver_env.episode_length or 91
    num_maps = min(NUM_MAPS, 15)

    os.makedirs(video_dir, exist_ok=True)
    logged = 0

    # Collect (timestep, entropy) across all maps for the scatterplot
    all_timesteps = []
    all_entropies = []

    for map_idx in range(num_maps):
        obs, info = env.reset()
        print(f"Rendering map {map_idx}")
        before = set(glob.glob("*.mp4"))

        for t in range(episode_length):
            with torch.no_grad():
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device)
                actions = policy(obs_tensor, deterministic=True)
                # Entropy of the actor distribution at this timestep (mean over agents/heads)
                entropy = policy._entropy(obs_tensor)
                if isinstance(entropy, dict):
                    step_entropy = float(np.mean(list(entropy.values())))
                else:
                    step_entropy = float(entropy)
            all_timesteps.append(t)
            all_entropies.append(step_entropy)

            action_np = actions.cpu().numpy()
            if policy.action_type == "continuous":
                action_np = np.clip(action_np, -1, 1)
            if action_np.ndim == 1:
                action_np = action_np[:, None]

            obs, _, terminated, truncated, _ = env.step(action_np)

            if not terminated[map_idx]:
                env.driver_env.render(env_idx=map_idx)

            if truncated.all() or terminated.all():
                break

        env.driver_env.stop_recorder(map_idx)  # flushes ffmpeg before we look for the file

        new_files = sorted(set(glob.glob("*.mp4")) - before)
        if not new_files:
            print(f"  Warning: no video produced for map_idx={map_idx}")
            continue

        for mp4_path in new_files:
            dest = os.path.join(video_dir, os.path.basename(mp4_path))
            shutil.move(mp4_path, dest)
            scenario_id = os.path.splitext(os.path.basename(mp4_path))[0]
            caption = f"map_{map_idx}_scenario_{scenario_id}"

            # Convert only the logging representation; rollout actions are unchanged.
            log_video(dest, caption)
            print(f"  Logged map_idx={map_idx}: {dest}")
            logged += 1

            try:
                os.remove(dest)
            except OSError as e:
                print(f"  Warning: could not delete {dest}: {e}")

    # ------------------------------------------------------------------
    # Log timestep vs entropy scatterplot across all rollout maps
    # ------------------------------------------------------------------
    if all_timesteps:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.scatter(all_timesteps, all_entropies, alpha=0.2, s=10, color="steelblue")
        ax.set_xlabel("t")
        ax.set_ylabel("Entropy")
        ax.set_title(f"Policy entropy vs time ({num_maps} maps; {len(all_timesteps)} steps)")
        log({"entropy_vs_timestep": swanlab.Image(fig)})
        plt.close(fig)

    env.close()

    # Sweep up anything left behind: the moved-and-deleted dir, plus any
    # stray mp4s ffmpeg may have left in the cwd.
    if os.path.isdir(video_dir):
        try:
            shutil.rmtree(video_dir)
        except OSError as e:
            print(f"Warning: could not remove {video_dir}: {e}")

    for stray in glob.glob("*.mp4"):
        try:
            os.remove(stray)
        except OSError as e:
            print(f"Warning: could not delete {stray}: {e}")

    print(f"Logged {logged} videos across {num_maps} maps")


# ---------------------------------------------------------------------------
# Core training loop (called by both single-run and sweep agent)
# ---------------------------------------------------------------------------
def train(dynamics_model: str, map_dir: str = None, num_maps_override: int = None,
          action_type="discrete", learning_rate=None, seed=None, run_name=None,
          batch_size=None, epochs=None, val_patience=None, eval_frequency=None,
          samples_per_epoch=None, log_std_min=None, steering_weight=0.0):
    output_sizes = get_output_sizes(dynamics_model)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        _cumulative_unique_hashes.clear()

    global _log_step
    _log_step = 0
    run_config = {**TRAIN_DEFAULTS, "dynamics_model": dynamics_model,
                  "output_sizes": output_sizes, "action_type": action_type}
    if num_maps_override is not None:
        run_config["num_maps"] = num_maps_override
    if map_dir is not None:
        run_config["map_dir"] = map_dir
    if learning_rate is not None:
        run_config["learning_rate"] = learning_rate
    for key, value in (("batch_size", batch_size), ("epochs", epochs),
                       ("val_patience", val_patience), ("eval_frequency", eval_frequency)):
        if value is not None:
            if value <= 0:
                raise ValueError(f"{key} must be positive")
            run_config[key] = value
    if samples_per_epoch is not None:
        effective_batch = run_config["batch_size"]
        if samples_per_epoch <= 0 or samples_per_epoch % effective_batch:
            raise ValueError("samples_per_epoch must be positive and divisible by batch_size")
        run_config["samples_per_epoch"] = samples_per_epoch
    if not np.isfinite(steering_weight) or steering_weight < 0:
        raise ValueError("steering_weight must be finite and nonnegative")
    if steering_weight:
        if action_type != "continuous" or dynamics_model != "delta_local":
            raise ValueError("Steering sequence loss requires continuous delta_local")
        run_config.update(steering_weight=steering_weight, steering_horizon=10,
                          steering_sequences_per_update=32,
                          steering_lateral_scale_m=0.2, steering_heading_scale_deg=2.0)
    if log_std_min is not None:
        if not np.isfinite(log_std_min) or log_std_min >= 0.4:
            raise ValueError("log_std_min must be finite and below 0.4")
        run_config["log_std_min"] = log_std_min
    if seed is not None:
        run_config["seed"] = seed
    run = swanlab.init(
        project="delta_bc_corl_26",
        experiment_name=run_name or f"{dynamics_model}_{os.path.basename(run_config.get('map_dir', MAP_DIR))}_{run_config['num_maps']}maps",
        tags=["bc_policy", dynamics_model],
        config=run_config,
    )
    config = swanlab.config

    lr = config.learning_rate
    hidden_size = config.hidden_size
    batch_size = config.batch_size
    resample_every = config.resample_every_n_epochs
    epochs = config.epochs
    num_maps = config.num_maps
    eval_frequency = config.eval_frequency
    val_patience = config.val_patience

    print(
        f"dynamics={dynamics_model}  lr={lr}  hidden={hidden_size}  num_maps={num_maps}  "
        f"batch={batch_size}  resample_every={resample_every}  val_patience={val_patience}"
    )

    # Train env
    args = build_env_args(dynamics_model, num_maps=num_maps, action_type=action_type)
    if seed is not None:
        args["vec"]["seed"] = seed
    if hasattr(config, "map_dir") and config.map_dir is not None:
        args["env"]["map_dir"] = config.map_dir

    effective_map_dir = args["env"]["map_dir"]
    checkpoint_path = f"{CHECKPOINT_PATH}/bc_{dynamics_model}_{num_maps}maps_{run.id}{'_gaussian' if action_type == 'continuous' else ''}.pt"
    best_checkpoint = checkpoint_path[:-3] + "_best.pt"
    checkpoint_save_frequency = 250

    env = load_env("puffer_drive", args)
    driver_env = env.driver_env

    # Validation env: same config but uses a held-out set of maps
    val_args = build_env_args(dynamics_model, num_maps=10000, action_type=action_type)
    if seed is not None:
        val_args["vec"]["seed"] = seed
    val_args["env"]["map_dir"] = "resources/drive/binaries/validation"
    val_env = load_env("puffer_drive", val_args)
    val_driver_env = val_env.driver_env

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if seed is not None:
        # Reset immediately before model initialization, independent of logger/env setup.
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    policy = BCPolicy(
        obs_dim=driver_env.num_obs,
        input_size=config.input_size,
        max_partner_objects=driver_env.max_partner_objects,
        partner_features=driver_env.partner_features,
        max_road_objects=driver_env.max_road_objects,
        road_features=driver_env.road_features,
        ego_dim=driver_env.ego_features,
        hidden_size=config.hidden_size,
        output_sizes=output_sizes,
        action_type=action_type,
        log_std_min=config.log_std_min,
    ).to(device)

    param_count = sum(p.numel() for p in policy.parameters())
    print(f"Parameters: {param_count:,}")
    log({"model/param_count": param_count})

    optimizer = Adam(policy.parameters(), lr=lr)

    sampling_rng = np.random.default_rng(seed)
    sequence_rng = np.random.default_rng(seed)
    if steering_weight:
        from pufferlib.bc_steering import sample_sequences, steering_consistency

    def load_training_data():
        dataset = load_data(driver_env, sequence_length=10 if steering_weight else 0)
        if samples_per_epoch is not None:
            if len(dataset) < samples_per_epoch:
                raise ValueError("Collected dataset is smaller than samples_per_epoch")
            indices = sampling_rng.choice(len(dataset), samples_per_epoch, replace=False)
            dataset = TensorDataset(*(tensor[indices] for tensor in dataset.tensors))
        return dataset

    # Train data
    dataset = load_training_data()
    minibatches = len(dataset) // batch_size
    if minibatches == 0:
        raise ValueError("Training dataset must contain at least one full batch")
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    data_iter = iter(dataloader)

    # Validation data
    val_dataset = load_data(val_driver_env, sequence_length=10 if steering_weight else 0)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    best_avg_loss = float("inf")
    global_step = 0

    # Metrics tracked for the final checkpoint
    last_train_accuracy = float("nan")
    last_train_loss = float("nan")
    last_val_accuracy = float("nan")
    last_val_loss = float("nan")

    # Early stopping state (tracked in units of eval checks, not epochs)
    best_val_loss = float("inf")
    best_steering_loss = float("inf")
    val_patience_counter = 0
    stop_training = False

    for epoch in range(epochs):
        if epoch > 0 and epoch % resample_every == 0:
            dataset = load_training_data()
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            data_iter = iter(dataloader)

        epoch_losses = []
        epoch_accuracies = []
        for _ in range(minibatches):
            try:
                batch_obs, batch_actions = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch_obs, batch_actions = next(data_iter)

            batch_obs = batch_obs.to(device)
            batch_actions = batch_actions.to(device)

            loss = -policy._log_prob(batch_obs, batch_actions.float())
            steering_metrics = {}
            if steering_weight:
                seq_obs, seq_actions = sample_sequences(
                    driver_env.expert_sequence_data, 32, 10, sequence_rng, device)
                means = policy(seq_obs.flatten(0, 1), deterministic=True).reshape(32, 10, 3)
                sequence_loss, lateral_error, heading_error = steering_consistency(means, seq_actions)
                steering_metrics = {
                    "steering_sequence_loss": sequence_loss.detach().item(),
                    "steering_lateral_error_m": lateral_error.item(),
                    "steering_heading_error_rad": heading_error.item(),
                    "nll_loss": loss.detach().item(),
                }
                loss = loss + steering_weight * sequence_loss
            entropy = policy._entropy(batch_obs)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            accuracy = compute_accuracy(policy, batch_obs, batch_actions)

            epoch_losses.append(loss.item())
            epoch_accuracies.append(accuracy)

            # Log statistics
            head_metrics = compute_head_metrics(policy, batch_obs, batch_actions)
            log(
                {
                    f"train/{k}": v
                    for k, v in {
                        "loss": loss.item(),
                        **steering_metrics,
                        "accuracy": accuracy,
                        "epoch": epoch,
                        "global_step": global_step,
                        **(entropy if isinstance(entropy, dict) else {"entropy": entropy}),
                        **head_metrics,
                    }.items()
                }
            )

            global_step += 1

        avg_loss = np.mean(epoch_losses)
        last_train_loss = avg_loss
        last_train_accuracy = np.mean(epoch_accuracies)

        if avg_loss < best_avg_loss:
            best_avg_loss = avg_loss

        log({"train/avg_loss": avg_loss, "train/best_avg_loss": best_avg_loss})

        # ------------------------------------------------------------------
        # Validation + patience-based early stopping
        # ------------------------------------------------------------------
        if epoch % eval_frequency == 0 or stop_training:
            val_metrics = evaluate(policy, val_dataloader, device)
            if steering_weight:
                policy.eval()
                with torch.no_grad():
                    seq_obs, seq_actions = sample_sequences(
                        val_driver_env.expert_sequence_data, 128, 10,
                        np.random.default_rng(seed), device)
                    means = policy(seq_obs.flatten(0, 1), deterministic=True).reshape(128, 10, 3)
                    sequence_loss, lateral_error, heading_error = steering_consistency(means, seq_actions)
                policy.train()
                if not torch.isfinite(sequence_loss):
                    raise RuntimeError("Non-finite validation steering loss")
                val_metrics.update(steering_sequence_loss=sequence_loss.item(),
                                   steering_lateral_error_m=lateral_error.item(),
                                   steering_heading_error_rad=heading_error.item())
                if sequence_loss.item() < best_steering_loss:
                    best_steering_loss = sequence_loss.item()
                    save_checkpoint(checkpoint_path[:-3] + "_steering_best.pt", policy, {
                        "num_maps": num_maps, "epoch": epoch + 1, "gradient_steps": global_step,
                        "val_loss": val_metrics["loss"], "val_accuracy": val_metrics["accuracy"],
                        "steering_sequence_loss": best_steering_loss,
                        "steering_lateral_error_m": lateral_error.item(),
                        "steering_heading_error_rad": heading_error.item(),
                    })
            last_val_loss = val_metrics["loss"]
            if not np.isfinite(last_val_loss):
                raise RuntimeError("Non-finite validation NLL")
            last_val_accuracy = val_metrics["accuracy"]

            if last_val_loss < best_val_loss:
                best_val_loss = last_val_loss
                val_patience_counter = 0
                save_checkpoint(best_checkpoint, policy, {
                    "num_maps": num_maps, "epoch": epoch + 1,
                    "train_accuracy": last_train_accuracy, "train_loss": last_train_loss,
                    "val_accuracy": last_val_accuracy, "val_loss": last_val_loss,
                })
                print(f"  [best anchor] epoch {epoch + 1} -> {best_checkpoint}")
            else:
                val_patience_counter += 1

            log(
                {
                    **{"val/" + k: v for k, v in val_metrics.items()},
                    "early_stopping/patience_counter": val_patience_counter,
                    "early_stopping/best_val_loss": best_val_loss,
                }
            )
            print(
                f"  val: loss={last_val_loss:.4f}  acc={last_val_accuracy:.4f}  "
                f"patience={val_patience_counter}/{val_patience}"
            )

            if val_patience_counter >= val_patience:
                print(
                    f"Early stopping at epoch {epoch + 1}: val loss has not improved for "
                    f"{val_patience} consecutive eval checks (best val loss={best_val_loss:.4f})"
                )
                stop_training = True

        print(f"Epoch {epoch + 1}/{epochs}: loss={avg_loss:.4f}  best={best_avg_loss:.4f}")

        # Periodic checkpoint save (overwrites previous)
        if (epoch + 1) % checkpoint_save_frequency == 0:
            periodic_metrics = {
                "num_maps": num_maps,
                "val_accuracy": last_val_accuracy,
                "train_accuracy": last_train_accuracy,
                "train_loss": last_train_loss,
                "val_loss": last_val_loss,
                "epoch": epoch + 1,
            }
            save_checkpoint(checkpoint_path, policy, periodic_metrics)
            print(f"  [checkpoint] saved at epoch {epoch + 1} -> {checkpoint_path}")

        if stop_training:
            break

        # Hard floor on train loss (original safety-net criterion)
        if action_type == "discrete" and avg_loss < 0.001:
            print(f"Early stopping at epoch {epoch + 1}: train loss below threshold")
            break

    # Final validation pass so saved metrics always reflect the last weights
    final_val_metrics = evaluate(policy, val_dataloader, device)
    last_val_loss = final_val_metrics["loss"]
    if not np.isfinite(last_val_loss):
        raise RuntimeError("Non-finite final validation NLL")
    last_val_accuracy = final_val_metrics["accuracy"]

    # ------------------------------------------------------------------
    # Save checkpoint: weights + performance metrics
    # ------------------------------------------------------------------
    checkpoint_metrics = {
        "epoch": epoch + 1,
        "gradient_steps": global_step,
        "num_maps": num_maps,
        "val_accuracy": last_val_accuracy,
        "train_accuracy": last_train_accuracy,
        "train_loss": last_train_loss,
        "val_loss": last_val_loss,
    }

    if last_val_loss < best_val_loss:
        best_val_loss = last_val_loss
        save_checkpoint(best_checkpoint, policy, checkpoint_metrics)
    if not os.path.isfile(best_checkpoint):
        raise RuntimeError("No finite validation loss produced a best checkpoint")
    save_checkpoint(checkpoint_path, policy, checkpoint_metrics)
    # Public SwanLab has no model-file upload API. Preserve the checkpoint in
    # both its original location and the local experiment directory.
    saved_paths = [checkpoint_path, best_checkpoint]
    if steering_weight:
        saved_paths.append(checkpoint_path[:-3] + "_steering_best.pt")
    for saved_path in saved_paths:
        shutil.copy2(saved_path, os.path.join(str(run.dir), os.path.basename(saved_path)))
    print(
        f"Saved final checkpoint: {checkpoint_path}\n"
        f"  num_maps={num_maps}  val_acc={last_val_accuracy:.4f}  val_loss={last_val_loss:.4f}  "
        f"  train_acc={last_train_accuracy:.4f}  train_loss={last_train_loss:.4f}"
    )
    summary = {"best_avg_loss": best_avg_loss, "best_val_loss": best_val_loss,
               **{"checkpoint_metrics/" + k: v for k, v in checkpoint_metrics.items()}}
    # Keep original summary keys/values. Do not advance the history event clock.
    with open(os.path.join(str(run.dir), "bc_summary.json"), "w") as file:
        json.dump(summary, file)
    swanlab.log(summary, step=_log_step - 1)

    save_action_distribution_plot(
        policy,
        dataset,
        dynamics_model,
        num_maps=num_maps,
        run_id=run.id,
        device=device,
    )

    # Visual sanity check rollout
    # On train maps
    try:
        record_rollout_video(policy, dynamics_model, device)
    except Exception as e:
        print(f"Video recording failed (non-fatal): {e}")

    env.close()
    val_env.close()
    swanlab.finish()
    return {"run_id": run.id, "learning_rate": lr, "seed": seed,
            "best_val_loss": float(best_val_loss),
            "best_checkpoint": best_checkpoint, "batch_size": batch_size,
            "epochs_completed": epoch + 1, "gradient_steps": global_step,
            "samples_per_epoch": samples_per_epoch,
            "final_val_loss": float(last_val_loss)}


def learning_rate_trials(low, high, trials, seed):
    if not 0 < low <= 3e-5 <= 1e-4 <= high or trials < 2:
        raise ValueError("Range must contain 3e-5 and 1e-4, with at least two trials")
    rng = np.random.default_rng(seed)
    # Cover the full log range instead of clustering a small random budget at one end.
    edges = np.linspace(np.log(low), np.log(high), trials - 1)
    return [1e-4, 3e-5] + np.exp(rng.uniform(edges[:-1], edges[1:])).tolist()


def lr_sweep(args):
    rates = learning_rate_trials(args.lr_min, args.lr_max, args.trials, args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    results = {"seed": args.seed, "lr_min": args.lr_min, "lr_max": args.lr_max,
               "learning_rates": rates, "trials": [], "selection": "minimum_best_validation_nll"}
    result_path = output / "results.json"
    result_path.write_text(json.dumps(results, indent=2))
    for i, lr in enumerate(rates, 1):
        name = f"anchor30-lr-{output.name}-trial{i:02d}-lr{lr:.6g}-seed{args.seed}"
        print(f"Learning-rate trial {i}/{len(rates)}: {lr:.12g}", flush=True)
        result = train("delta_local", map_dir=args.map_dir, num_maps_override=200,
                       action_type="continuous", learning_rate=lr, seed=args.seed, run_name=name)
        results["trials"].append(result)
        results["best"] = min(results["trials"], key=lambda row: row["best_val_loss"])
        result_path.write_text(json.dumps(results, indent=2))
    print("Best tested learning rate and anchor:", json.dumps(results["best"], indent=2), flush=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def batch_sweep(args):
    sizes = args.batch_sizes
    if (len(set(sizes)) != len(sizes) or any(size <= 0 for size in sizes)
            or args.samples_per_epoch <= 0
            or any(args.samples_per_epoch % size for size in sizes)
            or not np.isfinite(args.learning_rate) or args.learning_rate <= 0
            or min(args.epochs, args.eval_frequency, args.val_patience) <= 0):
        raise ValueError("Invalid batch sweep parameters; sample budget must divide into full batches")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    results = {"learning_rate": args.learning_rate, "seed": args.seed,
               "batch_sizes": sizes, "samples_per_epoch": args.samples_per_epoch,
               "max_epochs": args.epochs, "eval_frequency": args.eval_frequency,
               "val_patience": args.val_patience,
               "selection": "minimum_best_validation_nll", "trials": []}
    result_path = output / "results.json"
    result_path.write_text(json.dumps(results, indent=2))
    for size in sizes:
        result = train(
            "delta_local", map_dir=args.map_dir, num_maps_override=200,
            action_type="continuous", learning_rate=args.learning_rate, seed=args.seed,
            run_name=f"anchor30-batch-{output.name}-bs{size}-seed{args.seed}",
            batch_size=size, epochs=args.epochs, val_patience=args.val_patience,
            eval_frequency=args.eval_frequency, samples_per_epoch=args.samples_per_epoch,
        )
        results["trials"].append(result)
        results["best"] = min(results["trials"], key=lambda row: row["best_val_loss"])
        result_path.write_text(json.dumps(results, indent=2))
    print("Best tested batch candidate:", json.dumps(results["best"], indent=2), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="BC policy training")
    sub = parser.add_subparsers(dest="mode", required=True)

    for name, help_text in [
        ("train", "Single training run"),
        ("multi", "Sequentially train one run per value in NUM_MAPS_SWEEP"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--action-type", choices=["discrete", "continuous"], default="discrete")
        p.add_argument("--dynamics", choices=["classic", "delta_local"], default="delta_local")
        if name == "train":
            p.add_argument("--map-dir", type=str, default=None, help="Override map_dir")
            p.add_argument("--num-maps", type=int, default=None, help="Override num_maps")
            p.add_argument("--val-patience", type=int, default=None, help="Override val_patience")
            p.add_argument("--samples-per-epoch", type=int, default=None)
            p.add_argument("--steering-weight", type=float, default=0.0)
            p.add_argument("--log-std-min", type=float, default=None)
            p.add_argument("--run-name", default=None)
            p.add_argument("--batch-size", type=int, default=None)
            p.add_argument("--epochs", type=int, default=None)
            p.add_argument("--eval-frequency", type=int, default=None)
            p.add_argument("--learning-rate", type=float, default=None)
            p.add_argument("--seed", type=int, default=None)
        if name == "multi":
            p.add_argument("--map-dir", type=str, default=None, help="Override map_dir for all runs")

    p = sub.add_parser("lr-sweep", help="Sequential anchor30 learning-rate trials; all other settings fixed")
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--lr-max", type=float, default=3e-4)
    p.add_argument("--trials", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--map-dir", default=None)
    p.add_argument("--output", required=True, help="New directory for the trial plan and best result")
    p = sub.add_parser("batch-sweep", help="Controlled anchor30 batch-size trials")
    p.add_argument("--learning-rate", type=float, required=True)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[512, 1024, 2048])
    p.add_argument("--samples-per-epoch", type=int, default=10240)
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--eval-frequency", type=int, default=100)
    p.add_argument("--val-patience", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--map-dir", default=None)
    p.add_argument("--output", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import sys

    args = parse_args()
    sys.argv = sys.argv[:1]  # strip before load_config sees them

    if args.mode == "batch-sweep":
        batch_sweep(args)

    elif args.mode == "lr-sweep":
        lr_sweep(args)

    elif args.mode == "train":
        train(
            dynamics_model=args.dynamics,
            action_type=args.action_type,
            map_dir=args.map_dir,
            num_maps_override=args.num_maps,
            learning_rate=args.learning_rate,
            seed=args.seed,
            batch_size=args.batch_size,
            epochs=args.epochs,
            val_patience=args.val_patience,
            eval_frequency=args.eval_frequency,
            samples_per_epoch=args.samples_per_epoch,
            log_std_min=args.log_std_min,
            steering_weight=args.steering_weight,
            run_name=args.run_name,
        )

    elif args.mode == "multi":
        for i, n in enumerate(NUM_MAPS_SWEEP, start=1):
            print(f"\n{'=' * 60}\nRun {i}/{len(NUM_MAPS_SWEEP)}: num_maps={n}\n{'=' * 60}")
            train(
                dynamics_model=args.dynamics,
                action_type=args.action_type,
                map_dir=args.map_dir,
                num_maps_override=n,
            )
