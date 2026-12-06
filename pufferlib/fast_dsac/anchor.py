"""Frozen BC inference on raw current replay observations."""
import hashlib
import io
import math
from pathlib import Path

import torch
from torch.nn.utils.rnn import PackedSequence


def load_anchor(args, env, device):
    if not math.isfinite(args.anchor_lambda) or args.anchor_lambda < 0:
        raise ValueError("anchor_lambda must be finite and nonnegative")
    if args.anchor_lambda == 0:
        return None, None
    if not args.anchor_path:
        raise ValueError("Positive anchor_lambda requires anchor_path")
    if env.dynamics_model != "delta_local" or env.single_action_space.shape != (3,):
        raise ValueError("BC anchor requires continuous three-dimensional delta_local actions")
    if not ((env.single_action_space.low == -1).all() and
            (env.single_action_space.high == 1).all()):
        raise ValueError("BC anchor requires normalized action bounds [-1, 1]")
    from pufferlib.bc_policy import load_bc_policy

    extra = getattr(env, "reward_observation_extra", 0)
    ego_features = env.ego_features - extra
    observation_size = env.single_observation_space.shape[0] - extra
    projection = (tuple(range(ego_features)) +
                  tuple(range(env.ego_features, env.single_observation_space.shape[0]))) if extra else None
    content = Path(args.anchor_path).read_bytes()
    # BC layers are initialized on CPU before loading. Preserve the RL RNG stream.
    with torch.random.fork_rng(devices=[]):
        model, _ = load_bc_policy(
            io.BytesIO(content), obs_dim=observation_size,
            input_size=128, hidden_size=512, output_sizes=[], action_type="continuous",
            max_partner_objects=env.max_partner_objects, partner_features=env.partner_features,
            max_road_objects=env.max_road_objects, road_features=env.road_features,
            ego_dim=ego_features, device=device)
    spec = {"enabled": True, "lambda": args.anchor_lambda,
            "sha256": hashlib.sha256(content).hexdigest(), "direction": "anchor||actor",
            "reduction": "sum_actions/replay_mean", "distribution": "pre_clip_normal",
            "action_schema": "delta_local_normalized_3.5_0.1_pi_over_6",
            "model": {"input_size": 128, "hidden_size": 512,
                      "layout": {k: getattr(env, k) for k in ("ego_features", "partner_features",
                          "road_features", "max_partner_objects", "max_road_objects")},
                      "mean_bounds": [-1, 1],
                      "log_std_bounds": [model.log_std_min, model.log_std_max]},
            "conditioning": "BC lambda=0, collision=-1, offroad=-1, goal=1"}
    spec["model"]["layout"]["ego_features"] = ego_features
    if projection is not None:
        spec["observation_projection"] = {"rl_ego_features": env.ego_features,
                                          "bc_ego_features": ego_features,
                                          "removed_reward_features": extra}
    conditioning = (env.lambda_obs_idx, env.reward_veh_obs_idx,
                    env.reward_offroad_obs_idx, env.reward_goal_obs_idx)
    return ((model, conditioning, projection) if projection is not None else
            (model, conditioning)), spec


def current_raw(history, batch, data, *, unique=False):
    if history is None:
        return batch.unique_data["observations"] if unique and batch is not None else data["observations"]
    context = history.current_history
    indices = history.current_indices
    if batch is not None:
        context = batch.current_history
        indices = (batch.unique_current_indices if unique else
                   batch.unique_current_indices[batch.learning_inverse])
    # Reconstruct the same node ordering as ObservationMemory.sequence, without encoding.
    if context.sequence_plan is None:
        from pufferlib.observation_history import history_sequence_plan
        plan = history_sequence_plan(context.levels)
    else:
        plan = context.sequence_plan
    tokens = torch.cat([c.packed.data if isinstance(c.packed, PackedSequence)
                        else c.packed.flatten() for c in plan.chunks])
    if plan.restore is not None:
        tokens = tokens[plan.restore]
    return context.observations[context.observation_indices[tokens[indices]]]


@torch.no_grad()
def anchor_parameters(anchor, observations, mask):
    model, conditioning = anchor[:2]
    valid = observations if mask is None else observations[mask]
    if len(anchor) == 3:
        valid = valid[:, anchor[2]]
    valid = valid.float().clone()
    valid[:, list(conditioning)] = valid.new_tensor([0, -1, -1, 1])
    with torch.autocast(device_type=valid.device.type, enabled=False):
        dist = model.get_action_dist_logits(valid)
    if mask is None:
        return dist.loc, dist.scale
    # Fill padding with a harmless Normal; its loss is masked out.
    mu, std = torch.zeros_like(observations[:, :3]), torch.ones_like(observations[:, :3])
    mu[mask], std[mask] = dist.loc, dist.scale
    return mu, std


def replay_anchor_parameters(anchor, history, batch, data):
    if batch is None:
        return anchor_parameters(anchor, current_raw(history, None, data), None)
    if batch.dense_history:
        mask = batch.learning_mask
        positions = torch.arange(mask.numel(), device=mask.device)[mask]
        length = mask.numel() // batch.sample.segment_ids.numel()
        keys = (batch.sample.segment_ids[batch.position_to_segment] * length +
                batch.position_in_segment)[positions]
        unique, inverse = torch.unique(keys, sorted=True, return_inverse=True)
        first = torch.full_like(unique, mask.numel())
        first.scatter_reduce_(0, inverse, positions, reduce="amin", include_self=True)
        # Dense learning nodes are identity-ordered. Gather only BC representatives.
        from dataclasses import replace
        selected = replace(batch, unique_current_indices=batch.unique_current_indices[first])
        raw = current_raw(history, selected, data, unique=True)
        parameters = anchor_parameters(anchor, raw, None)
        mu = parameters[0].new_zeros((mask.numel(), 3))
        std = parameters[1].new_ones((mask.numel(), 3))
        mu[positions], std[positions] = (p[inverse] for p in parameters)
        return mu, std
    # Unique positions are valid replay states. Infer before expanding PER draws.
    raw = current_raw(history, batch, data, unique=True)
    parameters = anchor_parameters(anchor, raw, None)
    expanded = tuple(p[batch.learning_inverse] for p in parameters)
    if batch.learning_mask is None:
        return expanded
    mask = batch.learning_mask[:, None]
    return tuple(torch.where(mask, p, p.new_tensor(fill))
                 for p, fill in zip(expanded, (0, 1)))


def kl_anchor(parameters, target):
    mu, std = (p.float() for p in parameters)
    anchor_mu, anchor_std = target
    return (torch.log(std / anchor_std) +
            (anchor_std.square() + (anchor_mu - mu).square()) / (2 * std.square()) - 0.5).sum(-1)
