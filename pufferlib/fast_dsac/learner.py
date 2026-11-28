# Adapted from luge66/FastDSAC@7c916b430d474ee80df0dc391ddfd1c90c50bbe0.
# See LICENSE in this package for retained upstream notices.

"""Native FastDSAC computation factory; environment collection is separate."""
import math
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler
from torch.distributions import Normal
from tensordict import TensorDict

from .settings import DRIVE_ACTION_DIMS, model_spec, memory_from_spec
from .config import BaseArgs
from .networks import Actor, Critic
from .mobil import mobil_loss
from .computation import (per_inputs, prepare_actor, sample_actor, current_q,
                              successor_q, policy_q, replay_mean, target_bounds,
                              critic_means, prepare_history_actor, shared_features, shared_current_q,
                              _critic_heads, _actor_parameters)
from .utils import EmpiricalNormalization, RewardNormalizer


class IdentityWithUpdate(nn.Identity):

    def forward(self, x, update: bool = False):
        return x


def build_fastdsac(args: BaseArgs, n_obs: int, n_act: int, device, n_critic_obs=None, *, encoder_config=None, recurrent=False, memory_config=None, shared=False, anchor=None):
    """Construct native networks and updates without creating an environment/replay.

    ``args.num_envs`` and the device flags must describe the caller's vector setup.
    The caller seeds RNGs before construction, collects under no_grad/autocast,
    and supplies native replay fields. No environment or action transform lives here.
    """
    if recurrent and (encoder_config is None or args.num_steps != 1 or args.reward_normalization):
        raise ValueError("Recurrent FastDSAC requires Drive, one-step replay and reward_normalization=False")
    if type(args.joint_shared_update) is not bool or (args.joint_shared_update and not shared):
        raise ValueError("joint_shared_update requires a boolean and the shared Drive-LSTM network")
    if type(args.joint_shared_actor_grad) is not bool or (
            not args.joint_shared_actor_grad and not args.joint_shared_update):
        raise ValueError("joint_shared_actor_grad=False requires joint_shared_update")
    if type(args.td_only_updates_trunk) is not bool or (
            not args.td_only_updates_trunk and not args.joint_shared_update):
        raise ValueError("td_only_updates_trunk=False requires joint_shared_update")
    actor_updates_trunk = args.joint_shared_update and args.joint_shared_actor_grad
    if not math.isfinite(args.idm_lambda) or args.idm_lambda < 0:
        raise ValueError("idm_lambda must be finite and nonnegative")
    use_idm = args.idm_lambda > 0
    if not math.isfinite(args.mobil_lambda) or args.mobil_lambda < 0:
        raise ValueError("mobil_lambda must be finite and nonnegative")
    use_mobil = args.mobil_lambda > 0
    if use_mobil and (not actor_updates_trunk or not recurrent or n_act != 3 or anchor is not None or
                      args.anchor_lambda != 0 or
                      not math.isfinite(args.mobil_safe_braking) or args.mobil_safe_braking <= 0):
        raise ValueError("MOBIL requires recurrent Mode B, continuous delta_local, positive safe braking and no BC anchor")
    if use_idm and (not actor_updates_trunk or not recurrent or n_act not in DRIVE_ACTION_DIMS.values()
                    or anchor is not None or args.anchor_lambda != 0):
        raise ValueError("IDM requires Mode B shared Drive-LSTM, continuous classic or delta_local and no BC anchor")
    grad_log_interval = args.shared_grad_log_interval
    if type(grad_log_interval) is not int or grad_log_interval < 0:
        raise ValueError("shared_grad_log_interval must be a nonnegative integer")
    if grad_log_interval and not args.joint_shared_update:
        raise ValueError("shared gradient diagnostics require joint_shared_update")
    if args.anchor_lambda > 0 and anchor is None:
        raise ValueError("Enabled BC regularization requires a frozen anchor")
    if shared and not recurrent:
        raise ValueError("Shared FastDSAC requires recurrent=True")
    network = model_spec(args, n_obs, encoder_config, recurrent=recurrent, memory_config=memory_config)
    if encoder_config is not None and n_critic_obs is not None:
        raise ValueError("Drive integration supports symmetric SPiCED observations only")
    device = torch.device(device)
    torch.set_float32_matmul_precision("high")
    envs = SimpleNamespace(asymmetric_obs=n_critic_obs is not None)
    if n_critic_obs is None:
        n_critic_obs = n_obs
    amp_enabled = args.amp and args.cuda and torch.cuda.is_available()
    amp_device_type = (
        "cuda"
        if args.cuda and torch.cuda.is_available()
        else "mps" if args.cuda and torch.backends.mps.is_available() else "cpu"
    )
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    scaler = GradScaler(enabled=amp_enabled and amp_dtype == torch.float16)
    if args.obs_normalization:
        obs_normalizer = EmpiricalNormalization(shape=n_obs, device=device)
        critic_obs_normalizer = EmpiricalNormalization(
            shape=n_critic_obs, device=device
        )
    else:
        obs_normalizer = IdentityWithUpdate()
        critic_obs_normalizer = IdentityWithUpdate()
    if args.reward_normalization:
        reward_normalizer = RewardNormalizer(
            gamma=args.gamma, device=device, g_max=min(abs(args.v_min), abs(args.v_max))
        )
    else:
        reward_normalizer = nn.Identity()
    actor_kwargs = {
        "n_obs": n_obs,
        "n_act": n_act,
        "num_envs": args.num_envs,
        "device": device,
        "std_min": args.std_min,
        "std_max": args.std_max,
        "log_std_init": args.log_std_init,
        "hidden_dim": args.actor_hidden_dim,
    }
    critic_kwargs = {
        "n_obs": n_critic_obs,
        "n_act": n_act,
        "hidden_dim": args.critic_hidden_dim,
        "v_min": args.v_min,
        "v_max": args.v_max,
        "device": device,
    }
    actor_cls = Actor
    critic_cls = Critic
    if encoder_config is not None:
        from .models import DriveActor, DriveCritic
        actor_cls, critic_cls = DriveActor, DriveCritic
        actor_kwargs["encoder_config"] = network["actor_encoder"]
        critic_kwargs["encoder_config"] = network["critic_encoder"]
    if recurrent:
        from .models import RecurrentActor, RecurrentCritic
        actor_cls, critic_cls = RecurrentActor, RecurrentCritic
        memory = memory_from_spec(network)
        actor_kwargs["memory_config"] = memory["actor"]
        critic_kwargs["memory_config"] = memory["critic"]
    shared_model = target_model = None
    if shared:
        from .models import SharedRecurrentModel
        shared_model = SharedRecurrentModel(args, n_obs, n_act, encoder_config,
                                            device, memory_config=memory_config)
        target_model = shared_model.make_target()
        network = shared_model.model_spec
        actor = actor_detach = shared_model.actor_head
        qnet, qnet_target = shared_model.critic_head, target_model.critic_head
        policy = shared_model.collect_actions
    else:
        actor = actor_cls(**actor_kwargs)
        from tensordict import from_module

        if recurrent:
            # Like the reference recurrent branch: one Actor, collection under no_grad.
            # Preserve LSTM/Cell Parameter aliases instead of injecting another module's tensors.
            actor_detach = actor
            policy = actor.collect_actions
        else:
            actor_detach = actor_cls(**actor_kwargs)
            from_module(actor).data.to_module(actor_detach)
            policy = actor_detach.get_actions
        qnet = critic_cls(**critic_kwargs)
        qnet_target = critic_cls(**critic_kwargs)
        qnet_target.load_state_dict(qnet.state_dict())
    log_alpha = nn.Parameter(
        torch.log(torch.tensor(0.0001, dtype=torch.float32, device=device))
    )

    target_entropy = -n_act

    q_optimizer = optim.AdamW(
        list(qnet.parameters()),
        lr=torch.tensor(args.critic_learning_rate, device=device),
        weight_decay=args.weight_decay,
        fused=device.type == "cuda",
    )
    actor_optimizer = optim.AdamW(
        list(actor.parameters()),
        lr=torch.tensor(args.actor_learning_rate, device=device),
        weight_decay=args.weight_decay,
        fused=device.type == "cuda",
    )
    alpha_optimizer = optim.AdamW(
        [log_alpha],
        lr=torch.tensor(args.critic_learning_rate, device=device),
        weight_decay=args.weight_decay,
        fused=device.type == "cuda",
    )
    q_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        q_optimizer,
        T_max=args.total_timesteps,
        eta_min=torch.tensor(args.critic_learning_rate_end, device=device),
    )
    actor_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        actor_optimizer,
        T_max=args.total_timesteps,
        eta_min=torch.tensor(args.actor_learning_rate_end, device=device),
    )
    alpha_horizon = args.total_timesteps
    if args.alpha_lr_anneal_steps:
        alpha_horizon = (args.alpha_lr_anneal_steps + args.num_envs - 1) // args.num_envs
    alpha_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        alpha_optimizer,
        T_max=alpha_horizon,
        eta_min=torch.tensor(args.actor_learning_rate_end, device=device),
    )
    shared_parameters = list(shared_model.memory.parameters()) if shared else []
    shared_optimizer = (optim.AdamW(
        shared_parameters, lr=torch.tensor(args.critic_learning_rate, device=device),
        weight_decay=args.weight_decay, fused=device.type == "cuda") if shared else None)
    shared_scheduler = (optim.lr_scheduler.CosineAnnealingLR(
        shared_optimizer, T_max=args.total_timesteps,
        eta_min=torch.tensor(args.critic_learning_rate_end, device=device)) if shared else None)

    if shared:
        owned = [parameter for optimizer in
                 (shared_optimizer, actor_optimizer, q_optimizer, alpha_optimizer)
                 for group in optimizer.param_groups for parameter in group["params"]]
        identities = set(map(id, owned))
        expected = set(map(id, shared_model.parameters())) | {id(log_alpha)}
        if len(owned) != len(identities) or identities != expected:
            raise ValueError("Shared learner optimizer ownership overlaps or misses online parameters")
        if identities & set(map(id, target_model.parameters())) or any(
                parameter.requires_grad for parameter in target_model.parameters()):
            raise ValueError("Shared Target must be independent and frozen")

    def shared_grad_norm():
        # Read detached, unscaled gradients before clipping; never mutate them.
        norms = [parameter.grad.detach().float().norm(2)
                 for parameter in shared_parameters if parameter.grad is not None]
        return torch.stack(norms).norm(2) if norms else torch.zeros((), device=device)

    def clear_shared_phase():
        # Clear inactive heads too: stale Q gradients must not look like Actor gradients.
        if shared:
            for optimizer in (shared_optimizer, q_optimizer, actor_optimizer, alpha_optimizer):
                optimizer.zero_grad(set_to_none=True)

    policy_noise = args.policy_noise

    def q_evaluate(mean, std):
        normal = Normal(torch.zeros_like(mean), torch.ones_like(std))
        z = normal.sample()
        z = torch.clamp(z, -3, 3)
        q_value = mean + torch.mul(z, std)
        return (mean, std, q_value)


    @torch.no_grad()
    @torch._dynamo.disable
    def ema_update_tensor(
        prev: torch.Tensor | None,
        x: torch.Tensor,
        tau: float,
        device: torch.device,
        dtype: torch.dtype,
        mask=None,
    ) -> torch.Tensor:
        cur = replay_mean(x.detach(), mask=mask).clone().to(device=device, dtype=dtype)
        if prev is None:
            return cur
        return prev.mul_(1 - tau).add_(tau * cur)


    if grad_log_interval:
        memory = shared_model.memory
        grad_groups = {"drive_encoder": tuple(memory.encoder.parameters()),
                       "lstm": tuple(memory.lstm.parameters())}
        diagnostic_parameters = tuple(p for group in grad_groups.values() for p in group)
    grad_log_countdown = grad_log_interval

    def measure_shared_gradients(td_loss, terms, logs_dict):
        # Diagnostic VJPs never accumulate into .grad; retain the graph for the real backward.
        gradients = {
            key: torch.autograd.grad(scaler.scale(loss), diagnostic_parameters,
                                     retain_graph=True, materialize_grads=True)
            for key, loss in {"td": td_loss, **terms}.items()
        }
        scale = scaler.scale(torch.ones_like(td_loss.detach()))
        offset = 0
        for name, group in grad_groups.items():
            end = offset + len(group)
            vectors = {key: torch.cat([g.detach().flatten().float() for g in grads[offset:end]]) / scale
                       for key, grads in gradients.items()}
            q = vectors["td"]
            a = sum(vectors[key] for key in terms)
            joint = q + a
            joint_squared = (joint @ joint).clamp_min(1e-24)
            q_norm, a_norm = q.norm(), a.norm()
            prefix = f"shared_gradients/{name}"
            for key, vector in vectors.items():
                metric = key + "_weighted" if key in ("bc", "idm", "mobil") else key
                logs_dict[f"{prefix}_{metric}_norm"] = vector.norm()
                logs_dict[f"{prefix}_{key}_joint_share"] = (vector @ joint) / joint_squared
            logs_dict[f"{prefix}_actor_norm"] = a_norm
            logs_dict[f"{prefix}_td_to_actor_norm"] = q_norm / a_norm.clamp_min(1e-12)
            logs_dict[f"{prefix}_cosine"] = ((q / q_norm.clamp_min(1e-12)) @
                                            (a / a_norm.clamp_min(1e-12))).clamp(-1, 1)
            offset = end

    def update_main(data, meanstd, logs_dict, history=None, return_td_errors=False, inputs=None, prepared=None,
                    *, joint=False, anchor_target=None, measure_gradients=False):
        with autocast(
            device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
        ):
            compact_history = inputs is not None and history is not None
            observations = None if compact_history else data["observations"]
            next_observations = None if compact_history else data["next"]["observations"]
            if envs.asymmetric_obs:
                critic_observations = data["critic_observations"]
                next_critic_observations = data["next"]["critic_observations"]
            else:
                critic_observations = observations
                next_critic_observations = next_observations
            actions = data["actions"]
            rewards = data["next"]["rewards"]
            dones = data["next"]["dones"].bool()
            truncations = data["next"]["truncations"].bool()
            if args.disable_bootstrap:
                bootstrap = (~dones).float()
            else:
                bootstrap = (truncations | ~dones).float()
            discount = args.gamma ** data["next"]["effective_n_steps"]
            per_weights = None if inputs is None else inputs.weights
            learning_mask = None if inputs is None else inputs.batch.learning_mask
            with torch.no_grad():
                if shared:
                    # These online weights are reused below with gradients enabled.
                    # Older AMP versions can cache their no-grad casts until autocast exits.
                    with autocast(device_type=amp_device_type, dtype=amp_dtype,
                                  enabled=amp_enabled, cache_enabled=False):
                        next_features, next_inverse = shared_features(
                            shared_model.memory, history, inputs, successor=True, unique=True)
                        next_state_actions, next_log_prob = sample_actor(
                            actor, _actor_parameters(actor, next_features), next_inverse, clip=policy_noise)
                elif prepared is not None:
                    next_state_actions, next_log_prob = sample_actor(
                        actor, prepared.successor,
                        None if inputs is None else inputs.successor_inverse, clip=policy_noise)
                elif history is None:
                    next_state_actions, next_log_prob = actor(
                        next_observations, clip=policy_noise
                    )
                else:
                    next_state_actions, next_log_prob = actor.sequence_actions(
                        history.successor_history, history.successor_indices, clip=policy_noise
                    )
            with torch.no_grad():
                (qf1_target_next_value, qf1_target_next_std), (
                    qf2_target_next_value,
                    qf2_target_next_std,
                ) = (_critic_heads(qnet_target, shared_features(
                         target_model.memory, history, inputs, successor=True), next_state_actions) if shared else
                     successor_q(qnet_target, inputs, next_state_actions) if inputs is not None else
                     (qnet_target(next_critic_observations, next_state_actions) if history is None
                      else qnet_target.sequence_values(history.successor_history,
                                                       history.successor_indices, next_state_actions)))
                (
                    qf1_target_next_value,
                    qf1_target_next_std,
                    qf1_target_next_value_sample,
                ) = q_evaluate(qf1_target_next_value, qf1_target_next_std)
                (
                    qf2_target_next_value,
                    qf2_target_next_std,
                    qf2_target_next_value_sample,
                ) = q_evaluate(qf2_target_next_value, qf2_target_next_std)
                if args.use_cdq:
                    qf_target_next_value_sample = torch.where(
                        qf1_target_next_value < qf2_target_next_value,
                        qf1_target_next_value_sample,
                        qf2_target_next_value_sample,
                    )
                    qf_target_next_value = torch.min(
                        qf1_target_next_value, qf2_target_next_value
                    )
                else:
                    qf_target_next_value = 0.5 * (
                        qf1_target_next_value + qf2_target_next_value
                    )
                    qf_target_next_value_sample = 0.5 * (
                        qf1_target_next_value_sample + qf2_target_next_value_sample
                    )
            update_trunk = shared and (joint or args.td_only_updates_trunk)
            encoded = None
            if joint:
                encoded = shared_features(shared_model.memory, history, inputs, unique=True)
            elif shared and not update_trunk:
                with torch.no_grad():
                    encoded = shared_features(shared_model.memory, history, inputs, unique=True)
            (qf1, qf1_std), (qf2, qf2_std) = (
                shared_current_q(qnet, shared_model.memory, history, inputs, encoded=encoded) if shared else
                current_q(qnet, inputs) if inputs is not None else
                (qnet(critic_observations, actions) if history is None else
                 qnet.sequence_values(history.current_history, history.current_indices, actions)))
            with torch.no_grad():
                tau_b = 0.005
                oldmean_std1 = meanstd["mean_std1"]
                oldmean_std2 = meanstd["mean_std2"]
                mean_std1 = ema_update_tensor(
                    oldmean_std1, qf1_std, tau_b, qf1_std.device, qf1_std.dtype, learning_mask
                )
                mean_std2 = ema_update_tensor(
                    oldmean_std2, qf2_std, tau_b, qf2_std.device, qf2_std.dtype, learning_mask
                )
                meanstd["mean_std1"] = mean_std1.detach()
                meanstd["mean_std2"] = mean_std2.detach()
                target_q1, target_q1_bound, target_q2_bound = target_bounds(
                    rewards, bootstrap, discount, qf1.detach(), qf2.detach(),
                    mean_std1.detach(), mean_std2.detach(),
                    qf_target_next_value.detach(), qf_target_next_value_sample.detach(),
                    next_log_prob.detach(), log_alpha)
                target_q2 = target_q1
                qf1_std_detach = torch.clamp(qf1_std, min=0.0).detach()
                qf2_std_detach = torch.clamp(qf2_std, min=0.0).detach()
                bias = args.bias
                if return_td_errors:
                    # Reuse this update's pre-optimizer means and unbounded mean
                    # targets, including entropy. No extra network/target forward.
                    logs_dict["_per_td_errors"] = (
                        (qf1.detach() - target_q1).abs()
                        + (qf2.detach() - target_q2).abs()
                    ) / 2
            qf1_loss = (torch.pow(mean_std1, 2) + bias) * replay_mean(
                -(target_q1 - qf1).detach()
                / (torch.pow(qf1_std_detach, 2) + bias)
                * qf1
                - (torch.pow(qf1.detach() - target_q1_bound, 2) - qf1_std_detach.pow(2))
                / (torch.pow(qf1_std_detach, 3) + bias)
                * qf1_std, per_weights, learning_mask
            )
            qf2_loss = (torch.pow(mean_std2, 2) + bias) * replay_mean(
                -(target_q2 - qf2).detach()
                / (torch.pow(qf2_std_detach, 2) + bias)
                * qf2
                - (torch.pow(qf2.detach() - target_q2_bound, 2) - qf2_std_detach.pow(2))
                / (torch.pow(qf2_std_detach, 3) + bias)
                * qf2_std, per_weights, learning_mask
            )
            qf_loss = qf1_loss + qf2_loss
            total_loss = qf_loss
            if joint:
                actor_loss, alpha_loss, terms = policy_losses(
                    data, logs_dict, history, inputs, anchor_target=anchor_target, encoded=encoded)
                total_loss = total_loss + (actor_loss + alpha_loss)
        if measure_gradients:
            measure_shared_gradients(qf_loss, terms, logs_dict)
        if shared:
            clear_shared_phase()
        else:
            q_optimizer.zero_grad(set_to_none=True)
        scaler.scale(total_loss).backward()
        scaler.unscale_(q_optimizer)
        if update_trunk:
            scaler.unscale_(shared_optimizer)
        if shared:
            norm_key = "shared_joint_grad_norm" if args.joint_shared_update else "shared_critic_grad_norm"
            logs_dict[norm_key] = shared_grad_norm()
        if args.use_grad_norm_clipping:
            critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                list(qnet.parameters()) + shared_parameters,
                max_norm=args.max_grad_norm if args.max_grad_norm > 0 else float("inf"),
            )
        else:
            critic_grad_norm = torch.tensor(0.0, device=device)
        if measure_gradients:
            clip_scale = (args.max_grad_norm / (critic_grad_norm + 1e-6)).clamp(max=1.0) if (
                args.use_grad_norm_clipping and args.max_grad_norm > 0) else critic_grad_norm.new_ones(())
            logs_dict["shared_gradients/q_and_trunk_clip_scale"] = clip_scale.detach()
        if update_trunk:
            scaler.step(shared_optimizer)
        scaler.step(q_optimizer)
        if joint:
            step_policy(logs_dict)
        scaler.update()
        logs_dict["critic_grad_norm"] = critic_grad_norm.detach()
        logs_dict["qf_loss"] = qf_loss.detach()
        if learning_mask is None:
            logs_dict["qf_max"] = qf1_target_next_value.max().detach()
            logs_dict["qf_min"] = qf1_target_next_value.min().detach()
        else:
            logs_dict["qf_max"] = torch.where(learning_mask, qf1_target_next_value, -torch.inf).max().detach()
            logs_dict["qf_min"] = torch.where(learning_mask, qf1_target_next_value, torch.inf).min().detach()
        logs_dict["qf"] = replay_mean(qf1_target_next_value, mask=learning_mask).detach()
        logs_dict["mean_std1"] = mean_std1.detach()
        logs_dict["mean_std2"] = mean_std2.detach()
        return logs_dict


    def policy_losses(data, logs_dict, history, inputs, prepared=None, anchor_target=None, *, encoded=None):
        with autocast(
            device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
        ):
            critic_observations = (
                data["critic_observations"]
                if envs.asymmetric_obs
                else (None if inputs is not None and history is not None else data["observations"])
            )
            per_weights = None if inputs is None else inputs.weights
            learning_mask = None if inputs is None else inputs.batch.learning_mask
            if shared:
                if encoded is None:
                    # The sequential policy update runs after the Q step.
                    with torch.no_grad():
                        features, inverse = shared_features(shared_model.memory, history, inputs, unique=True)
                else:
                    features, inverse = encoded
                actor_features = features if actor_updates_trunk else features.detach()
                parameters = _actor_parameters(actor, actor_features)
                new_actions, new_log_prob = sample_actor(actor, parameters, inverse)
                if anchor_target is not None:
                    parameters = tuple(p[inverse] for p in parameters)
            elif prepared is not None:
                if anchor_target is not None:
                    parameters = prepared.current
                    if inputs is not None:
                        parameters = tuple(p[inputs.batch.learning_inverse] for p in parameters)
                new_actions, new_log_prob = sample_actor(
                    actor, prepared.current, None if inputs is None else inputs.batch.learning_inverse)
            elif anchor_target is not None:
                features = (actor.net(data["observations"]) if history is None else
                            actor.memory.sequence(history.current_history)[history.current_indices])
                parameters = _actor_parameters(actor, features)
                new_actions, new_log_prob = sample_actor(actor, parameters)
            elif history is None:
                new_actions, new_log_prob = actor(data["observations"])
            else:
                new_actions, new_log_prob = actor.sequence_actions(
                    history.current_history, history.current_indices)
            if shared:
                qf1_value, qf2_value = _critic_heads(
                    qnet, features.detach()[inverse], new_actions, mean_only=True, frozen=encoded is not None)
            elif inputs is not None:
                qf1_value, qf2_value = policy_q(qnet, inputs, new_actions)
            else:
                qf1_value, qf2_value = critic_means(
                    qnet, critic_observations, new_actions,
                    None if history is None else history.current_history,
                    None if history is None else history.current_indices)
            if args.use_cdq:
                qf_value = torch.minimum(qf1_value, qf2_value)
            else:
                qf_value = (qf1_value + qf2_value) / 2.0
            actor_loss = replay_mean(-qf_value + log_alpha.exp().detach() * new_log_prob, per_weights, learning_mask)
            logs_dict["actor_loss"] = actor_loss.detach()
            alpha_loss = -log_alpha * replay_mean(new_log_prob.detach() + target_entropy, per_weights, learning_mask)
            terms = {"fastdsac_actor": actor_loss}
            if anchor_target is not None:
                from .anchor import kl_anchor
                with autocast(device_type=amp_device_type, enabled=False):
                    raw_kl = replay_mean(kl_anchor(parameters, anchor_target), per_weights, learning_mask)
                logs_dict["anchor/base_actor_loss"] = actor_loss.detach()
                logs_dict["anchor/raw_kl"] = raw_kl.detach()
                weighted_regularizer = args.anchor_lambda * raw_kl
                terms["bc"] = weighted_regularizer
                logs_dict["anchor/weighted_kl"] = weighted_regularizer.detach()
                logs_dict["anchor/lambda"] = raw_kl.new_tensor(args.anchor_lambda)
                actor_loss = actor_loss + weighted_regularizer
                logs_dict["anchor/total_actor_loss"] = actor_loss.detach()
            if use_idm:
                mean_dx = parameters[0][inverse, 0].float()
                upper = data["idm_dx_limit"].detach()
                eligible = (upper >= -1.0) & (upper <= 1.0)
                upper = torch.where(eligible, upper, 1.0)
                excess = (mean_dx - upper).clamp_min(0.0)
                penalty = nn.functional.smooth_l1_loss(excess, torch.zeros_like(excess),
                                                       reduction="none", beta=0.01)
                raw_idm = replay_mean(penalty, per_weights, learning_mask)
                weighted_regularizer = args.idm_lambda * raw_idm
                terms["idm"] = weighted_regularizer
                actor_loss = actor_loss + weighted_regularizer
                has_bound = eligible if learning_mask is None else learning_mask & eligible
                violations = eligible & (excess > 0)
                logs_dict["idm/eligible_fraction"] = replay_mean(eligible.float(), mask=learning_mask)
                logs_dict["idm/violation_fraction"] = replay_mean(violations.float(), mask=learning_mask)
                logs_dict["idm/mean_violation_rate"] = replay_mean(violations.float(), mask=has_bound)
                logs_dict["idm/raw_loss"] = raw_idm.detach()
                logs_dict["idm/weighted_loss"] = weighted_regularizer.detach()
            if use_mobil:
                raw_mobil = mobil_loss(parameters[0][inverse], data["mobil_boundaries"],
                                      per_weights, learning_mask, logs_dict)
                weighted_mobil = args.mobil_lambda * raw_mobil
                terms["mobil"] = weighted_mobil
                actor_loss = actor_loss + weighted_mobil
                logs_dict["mobil/raw_loss"] = raw_mobil.detach()
                logs_dict["mobil/weighted_loss"] = weighted_mobil.detach()
            entropy = replay_mean(-new_log_prob, mask=learning_mask)
        logs_dict["entropy"] = entropy.detach()
        logs_dict["alpha_loss"] = alpha_loss.detach()
        return actor_loss, alpha_loss, terms

    def step_policy(logs_dict):
        scaler.unscale_(actor_optimizer)
        if args.use_grad_norm_clipping:
            actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                list(actor.parameters()),
                max_norm=args.max_grad_norm if args.max_grad_norm > 0 else float("inf"),
            )
        else:
            actor_grad_norm = torch.tensor(0.0, device=device)
        scaler.unscale_(alpha_optimizer)
        if args.use_grad_norm_clipping:
            alpha_grad_norm = torch.nn.utils.clip_grad_norm_(
                [log_alpha],
                max_norm=args.max_grad_norm if args.max_grad_norm > 0 else float("inf"),
            )
        else:
            alpha_grad_norm = torch.tensor(0.0, device=device)
        scaler.step(actor_optimizer)
        scaler.step(alpha_optimizer)
        logs_dict["actor_grad_norm"] = actor_grad_norm.detach()
        logs_dict["alpha_grad_norm"] = alpha_grad_norm.detach()

    def update_pol(data, logs_dict, history=None, inputs=None, prepared=None, anchor_target=None):
        actor_loss, alpha_loss, _ = policy_losses(data, logs_dict, history, inputs, prepared, anchor_target)
        total_loss = actor_loss + alpha_loss
        if shared:
            clear_shared_phase()
        else:
            actor_optimizer.zero_grad(set_to_none=True)
            alpha_optimizer.zero_grad(set_to_none=True)
        scaler.scale(total_loss).backward()
        if shared:
            logs_dict["shared_actor_grad_norm"] = shared_grad_norm()
        step_policy(logs_dict)
        scaler.update()
        return logs_dict


    @torch.no_grad()
    def soft_update(src, tgt, tau: float):
        src_ps = [p.data for p in src.parameters()]
        tgt_ps = [p.data for p in tgt.parameters()]
        torch._foreach_mul_(tgt_ps, 1.0 - tau)
        torch._foreach_add_(tgt_ps, src_ps, alpha=tau)

    update_main_eager = update_main
    if args.compile:
        compile_mode = args.compile_mode
        update_main = torch.compile(update_main, mode=compile_mode)
        update_pol = torch.compile(update_pol, mode=compile_mode)
        policy = torch.compile(policy, mode=None)
        normalize_obs = torch.compile(obs_normalizer.forward, mode=None)
        normalize_critic_obs = torch.compile(critic_obs_normalizer.forward, mode=None)
        if args.reward_normalization:
            update_stats = torch.compile(reward_normalizer.update_stats, mode=None)
        normalize_reward = torch.compile(reward_normalizer.forward, mode=None)
    else:
        normalize_obs = obs_normalizer.forward
        normalize_critic_obs = critic_obs_normalizer.forward
        if args.reward_normalization:
            update_stats = reward_normalizer.update_stats
        normalize_reward = reward_normalizer.forward

    meanstd = TensorDict({"mean_std1": None, "mean_std2": None})

    def update(data, global_step, update_index, logs_dict=None, *, priority_feedback=None):
        """One native replay update; the caller owns warmup and the outer loop.

        ``update_index`` is zero-based within the current num_updates block.
        This mutates the sampled batch's normalized fields, as upstream does.
        Pass only valid learning transitions; collection performs platform filtering.
        PER additionally supplies replay.update_priorities as priority_feedback;
        the training entry does not enable PER until its lifecycle wiring is ready.
        """
        nonlocal grad_log_countdown
        from .prioritized_replay import PrioritizedBatch
        prioritized = data if isinstance(data, PrioritizedBatch) else None
        if prioritized is not None:
            if not callable(priority_feedback) or prioritized.numel() == 0:
                raise ValueError("PER learning requires a nonempty batch and priority feedback callback")
            if recurrent != (prioritized.current_history is not None) or envs.asymmetric_obs:
                raise ValueError("PER batch history must match the symmetric learner architecture")
        elif priority_feedback is not None:
            raise ValueError("Priority feedback requires a PrioritizedBatch")
        history = None
        if recurrent:
            from .recurrent_replay import RecurrentBatch
            if not isinstance(data, RecurrentBatch) or data.numel() == 0:
                raise ValueError("Recurrent learning requires a nonempty RecurrentBatch")
            history, data = data, data.data
            if history.current_history is None or history.successor_history is None:
                raise ValueError("Recurrent learning batch is missing raw observation histories")
        elif prioritized is not None:
            data = prioritized.data
        if logs_dict is None:
            logs_dict = TensorDict()
        anchor_target = None
        actor_due = (update_index % args.policy_frequency == 1 if args.num_updates > 1
                     else global_step % args.policy_frequency == 0)
        if args.anchor_lambda > 0 and actor_due:
            from .anchor import replay_anchor_parameters
            anchor_target = replay_anchor_parameters(anchor, history, prioritized, data)
        if prioritized is None or not recurrent:
            data["observations"] = normalize_obs(data["observations"])
            data["next"]["observations"] = normalize_obs(
                data["next"]["observations"]
            )
        if envs.asymmetric_obs:
            data["critic_observations"] = normalize_critic_obs(
                data["critic_observations"]
            )
            data["next"]["critic_observations"] = normalize_critic_obs(
                data["next"]["critic_observations"]
            )
        raw_rewards = data["next"]["rewards"]
        data["next"]["rewards"] = normalize_reward(raw_rewards)
        update_actor = actor_due
        inputs = prepared = None
        if prioritized is not None:
            inputs = per_inputs(prioritized, data, update_actor, args.obs_normalization)
            if not shared:
                with torch.set_grad_enabled(update_actor), autocast(
                    device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
                ):
                    prepared = prepare_actor(actor, inputs, update_actor, args.obs_normalization)
        elif recurrent and not shared and history.actor_plan is not None:
            with torch.set_grad_enabled(update_actor), autocast(
                device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
            ):
                prepared = prepare_history_actor(actor, history, update_actor)
        joint = args.joint_shared_update and update_actor
        measure_gradients = False
        if grad_log_interval and joint:
            grad_log_countdown -= 1
            measure_gradients = grad_log_countdown == 0
            if measure_gradients:
                grad_log_countdown = grad_log_interval
        # AOTAutograd may donate backward buffers, which forbids retain_graph.
        # Only the sampled update needs an eager graph for the diagnostic VJPs.
        main_update = update_main_eager if measure_gradients else update_main
        logs_dict = main_update(data, meanstd, logs_dict, history, prioritized is not None, inputs, prepared,
                                joint=joint, anchor_target=anchor_target if joint else None,
                                measure_gradients=measure_gradients)
        if prioritized is not None:
            # Consume graph-owned errors before another compiled update can reuse
            # their buffers. The callback owns only metadata and detached scores.
            priority_feedback(prioritized, logs_dict.pop("_per_td_errors"))
        # CUDA Graph outputs are borrowed buffers. Preserve scalar metrics
        # before another compiled update may reuse them; TD errors were already
        # consumed above, so this never copies a batch-sized feedback tensor.
        graph_metrics = args.compile and device.type == "cuda" and args.compile_mode == "reduce-overhead"
        if graph_metrics:
            logs_dict = logs_dict.clone()
        if update_actor and not joint:
            # Q has already stepped. Keep dQ/da, without unused Q-parameter grads.
            parameters = list(qnet.parameters())
            requires_grad = [parameter.requires_grad for parameter in parameters]
            try:
                for parameter in parameters:
                    parameter.requires_grad_(False)
                logs_dict = update_pol(data, logs_dict, history, inputs, prepared, anchor_target)
                if graph_metrics:
                    logs_dict = logs_dict.clone()
            finally:
                for parameter, enabled in zip(parameters, requires_grad):
                    parameter.requires_grad_(enabled)
        soft_update(qnet, qnet_target, args.tau)
        if shared:
            soft_update(shared_model.memory, target_model.memory, args.tau)
        return logs_dict

    def step_schedulers(agent_steps=None, agent_budget=None):
        """Call once at the end of each native outer vector iteration."""
        if agent_budget is not None:
            schedules = [(q_scheduler, agent_budget), (actor_scheduler, agent_budget),
                         (alpha_scheduler, args.alpha_lr_anneal_steps or agent_budget)]
            if shared:
                schedules.append((shared_scheduler, agent_budget))
            for scheduler, horizon in schedules:
                fraction = min(1.0, agent_steps / horizon)
                factor = 0.5 * (1.0 + math.cos(math.pi * fraction))
                for group, base_lr in zip(scheduler.optimizer.param_groups, scheduler.base_lrs):
                    value = scheduler.eta_min + (base_lr - scheduler.eta_min) * factor
                    if torch.is_tensor(group["lr"]):
                        group["lr"].copy_(value)
                    else:
                        group["lr"] = value
                scheduler.last_epoch = scheduler.T_max * fraction
                scheduler._last_lr = [group["lr"] for group in scheduler.optimizer.param_groups]
            return
        actor_scheduler.step()
        q_scheduler.step()
        if not args.alpha_lr_anneal_steps or alpha_scheduler.last_epoch < alpha_horizon:
            alpha_scheduler.step()
        if shared:
            shared_scheduler.step()

    return SimpleNamespace(
        # Collection dimensions belong to the recurrent policy, not its head.
        hidden_size=(shared_model.hidden_size if shared else actor.hidden_size) if recurrent else None,
        shared=shared,
        shared_trunk_gradient_owner=("actor_critic" if actor_updates_trunk else "critic") if shared else None,
        shared_model=shared_model,
        target_model=target_model,
        shared_optimizer=shared_optimizer,
        shared_scheduler=shared_scheduler,
        model_spec=network,
        recurrent=recurrent,
        args=args,
        device=device,
        asymmetric_obs=envs.asymmetric_obs,
        actor=actor,
        actor_detach=actor_detach,
        qnet=qnet,
        qnet_target=qnet_target,
        log_alpha=log_alpha,
        target_entropy=target_entropy,
        obs_normalizer=obs_normalizer,
        critic_obs_normalizer=critic_obs_normalizer,
        reward_normalizer=reward_normalizer,
        q_optimizer=q_optimizer,
        actor_optimizer=actor_optimizer,
        alpha_optimizer=alpha_optimizer,
        q_scheduler=q_scheduler,
        actor_scheduler=actor_scheduler,
        alpha_scheduler=alpha_scheduler,
        scaler=scaler,
        amp_enabled=amp_enabled,
        amp_device_type=amp_device_type,
        amp_dtype=amp_dtype,
        meanstd=meanstd,
        policy=policy,
        normalize_obs=normalize_obs,
        normalize_critic_obs=normalize_critic_obs,
        normalize_reward=normalize_reward,
        update_stats=update_stats if args.reward_normalization else None,
        update=update,
        step_schedulers=step_schedulers,
    )
