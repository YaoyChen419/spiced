# Adapted from luge66/FastDSAC@7c916b430d474ee80df0dc391ddfd1c90c50bbe0.
# See LICENSE in this package for retained upstream notices.

"""Native FastDSAC computation factory; environment collection is separate."""
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler
from torch.distributions import Normal
from tensordict import TensorDict

from .architecture import model_spec, memory_from_spec
from .config import BaseArgs
from .networks import Actor, Critic
from .per_computation import (per_inputs, prepare_actor, sample_actor, current_q,
                              successor_q, policy_q, replay_mean, target_bounds)
from .utils import EmpiricalNormalization, RewardNormalizer


class IdentityWithUpdate(nn.Identity):

    def forward(self, x, update: bool = False):
        return x


def build_fastdsac(args: BaseArgs, n_obs: int, n_act: int, device, n_critic_obs=None, *, encoder_config=None, recurrent=False, memory_config=None):
    """Construct native networks and updates without creating an environment/replay.

    ``args.num_envs`` and the device flags must describe the caller's vector setup.
    The caller seeds RNGs before construction, collects under no_grad/autocast,
    and supplies native replay fields. No environment or action transform lives here.
    """
    if recurrent and (encoder_config is None or args.num_steps != 1 or args.reward_normalization):
        raise ValueError("Recurrent FastDSAC requires Drive, one-step replay and reward_normalization=False")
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
        from .drive_networks import DriveActor, DriveCritic
        actor_cls, critic_cls = DriveActor, DriveCritic
        actor_kwargs["encoder_config"] = network["actor_encoder"]
        critic_kwargs["encoder_config"] = network["critic_encoder"]
    if recurrent:
        from .recurrent_networks import RecurrentActor, RecurrentCritic
        actor_cls, critic_cls = RecurrentActor, RecurrentCritic
        memory = memory_from_spec(network)
        actor_kwargs["memory_config"] = memory["actor"]
        critic_kwargs["memory_config"] = memory["critic"]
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
    )
    actor_optimizer = optim.AdamW(
        list(actor.parameters()),
        lr=torch.tensor(args.actor_learning_rate, device=device),
        weight_decay=args.weight_decay,
    )
    alpha_optimizer = optim.AdamW(
        [log_alpha],
        lr=torch.tensor(args.critic_learning_rate, device=device),
        weight_decay=args.weight_decay,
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
    alpha_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        alpha_optimizer,
        T_max=args.total_timesteps,
        eta_min=torch.tensor(args.actor_learning_rate_end, device=device),
    )
    policy_noise = args.policy_noise

    def q_evaluate(mean, std):
        normal = Normal(torch.zeros_like(mean), torch.ones_like(std))
        z = normal.sample()
        z = torch.clamp(z, -3, 3)
        q_value = mean + torch.mul(z, std)
        return (mean, std, q_value)


    def compute_target_q(
        r, done, bootstrap, discount, q, q_std, q_next, q_next_sample, next_log_prob
    ):
        done = done.float()
        alpha = log_alpha.exp().detach()
        target_q = r + bootstrap * discount * (q_next - alpha * next_log_prob)
        target_q_sample = r + bootstrap * discount * (
            q_next_sample - alpha * next_log_prob
        )
        td_bound = 3 * q_std
        difference = torch.clamp(target_q_sample - q, -td_bound, td_bound)
        target_q_bound = q + difference
        return (target_q.detach(), target_q_bound.detach())


    @torch.no_grad()
    @torch._dynamo.disable
    def ema_update_tensor(
        prev: torch.Tensor | None,
        x: torch.Tensor,
        tau: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        cur = x.detach().mean().clone().to(device=device, dtype=dtype)
        if prev is None:
            return cur
        return prev.mul_(1 - tau).add_(tau * cur)


    def update_main(data, meanstd, logs_dict, history=None, return_td_errors=False, inputs=None, prepared=None):
        with autocast(
            device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
        ):
            observations = data["observations"]
            next_observations = data["next"]["observations"]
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
            with torch.no_grad():
                if inputs is not None:
                    next_state_actions, next_log_prob = sample_actor(
                        actor, prepared.successor, inputs.successor_inverse, clip=policy_noise)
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
                ) = (successor_q(qnet_target, inputs, next_state_actions) if inputs is not None else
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
            (qf1, qf1_std), (qf2, qf2_std) = (
                current_q(qnet, inputs) if inputs is not None else
                (qnet(critic_observations, actions) if history is None else
                 qnet.sequence_values(history.current_history, history.current_indices, actions)))
            with torch.no_grad():
                tau_b = 0.005
                oldmean_std1 = meanstd["mean_std1"]
                oldmean_std2 = meanstd["mean_std2"]
                mean_std1 = ema_update_tensor(
                    oldmean_std1, qf1_std, tau_b, qf1_std.device, qf1_std.dtype
                )
                mean_std2 = ema_update_tensor(
                    oldmean_std2, qf2_std, tau_b, qf2_std.device, qf2_std.dtype
                )
                meanstd["mean_std1"] = mean_std1.detach()
                meanstd["mean_std2"] = mean_std2.detach()
                if inputs is not None:
                    target_q1, target_q1_bound, target_q2_bound = target_bounds(
                        rewards, bootstrap, discount, qf1.detach(), qf2.detach(),
                        mean_std1.detach(), mean_std2.detach(),
                        qf_target_next_value.detach(), qf_target_next_value_sample.detach(),
                        next_log_prob.detach(), log_alpha)
                    target_q2 = target_q1
                elif args.use_cdq:
                    target_q1, target_q1_bound = compute_target_q(
                        rewards,
                        dones,
                        bootstrap,
                        discount,
                        qf1.detach(),
                        mean_std1.detach(),
                        qf_target_next_value.detach(),
                        qf_target_next_value_sample.detach(),
                        next_log_prob.detach(),
                    )
                    target_q2, target_q2_bound = compute_target_q(
                        rewards,
                        dones,
                        bootstrap,
                        discount,
                        qf2.detach(),
                        mean_std2.detach(),
                        qf_target_next_value.detach(),
                        qf_target_next_value_sample.detach(),
                        next_log_prob.detach(),
                    )
                else:
                    target_q1, target_q1_bound = compute_target_q(
                        rewards,
                        dones,
                        bootstrap,
                        discount,
                        qf1.detach(),
                        mean_std1.detach(),
                        qf_target_next_value.detach(),
                        qf_target_next_value_sample.detach(),
                        next_log_prob.detach(),
                    )
                    target_q2, target_q2_bound = compute_target_q(
                        rewards,
                        dones,
                        bootstrap,
                        discount,
                        qf2.detach(),
                        mean_std2.detach(),
                        qf_target_next_value.detach(),
                        qf_target_next_value_sample.detach(),
                        next_log_prob.detach(),
                    )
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
                * qf1_std, per_weights
            )
            qf2_loss = (torch.pow(mean_std2, 2) + bias) * replay_mean(
                -(target_q2 - qf2).detach()
                / (torch.pow(qf2_std_detach, 2) + bias)
                * qf2
                - (torch.pow(qf2.detach() - target_q2_bound, 2) - qf2_std_detach.pow(2))
                / (torch.pow(qf2_std_detach, 3) + bias)
                * qf2_std, per_weights
            )
            qf_loss = qf1_loss + qf2_loss
        q_optimizer.zero_grad(set_to_none=True)
        scaler.scale(qf_loss).backward()
        scaler.unscale_(q_optimizer)
        if args.use_grad_norm_clipping:
            critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                qnet.parameters(),
                max_norm=args.max_grad_norm if args.max_grad_norm > 0 else float("inf"),
            )
        else:
            critic_grad_norm = torch.tensor(0.0, device=device)
        scaler.step(q_optimizer)
        scaler.update()
        logs_dict["critic_grad_norm"] = critic_grad_norm.detach()
        logs_dict["qf_loss"] = qf_loss.detach()
        logs_dict["qf_max"] = qf1_target_next_value.max().detach()
        logs_dict["qf_min"] = qf1_target_next_value.min().detach()
        logs_dict["qf"] = qf1_target_next_value.mean().detach()
        logs_dict["mean_std1"] = mean_std1.detach()
        logs_dict["mean_std2"] = mean_std2.detach()
        return logs_dict


    def update_pol(data, logs_dict, history=None, inputs=None, prepared=None):
        with autocast(
            device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
        ):
            critic_observations = (
                data["critic_observations"]
                if envs.asymmetric_obs
                else data["observations"]
            )
            per_weights = None if inputs is None else inputs.weights
            if inputs is not None:
                new_actions, new_log_prob = sample_actor(
                    actor, prepared.current, inputs.batch.learning_inverse)
            elif history is None:
                new_actions, new_log_prob = actor(data["observations"])
            else:
                new_actions, new_log_prob = actor.sequence_actions(
                    history.current_history, history.current_indices)
            # Recompute Q history after the preceding Q optimizer step.
            if inputs is not None:
                qf1_value, qf2_value = policy_q(qnet, inputs, new_actions)
            else:
                (qf1_value, qf1_std), (qf2_value, qf2_std) = (
                    qnet(critic_observations, new_actions) if history is None else
                    qnet.sequence_values(history.current_history, history.current_indices, new_actions))
            if args.use_cdq:
                qf_value = torch.minimum(qf1_value, qf2_value)
            else:
                qf_value = (qf1_value + qf2_value) / 2.0
            actor_loss = replay_mean(-qf_value + log_alpha.exp().detach() * new_log_prob, per_weights)
            alpha_loss = -log_alpha * replay_mean(new_log_prob.detach() + target_entropy, per_weights)
            total_loss = actor_loss + alpha_loss
            entropy = -new_log_prob.mean()
        actor_optimizer.zero_grad(set_to_none=True)
        alpha_optimizer.zero_grad(set_to_none=True)
        scaler.scale(total_loss).backward()
        scaler.unscale_(actor_optimizer)
        if args.use_grad_norm_clipping:
            actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                actor.parameters(),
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
        scaler.update()
        logs_dict["actor_grad_norm"] = actor_grad_norm.detach()
        logs_dict["actor_loss"] = actor_loss.detach()
        logs_dict["entropy"] = entropy.detach()
        logs_dict["alpha_grad_norm"] = alpha_grad_norm.detach()
        logs_dict["alpha_loss"] = alpha_loss.detach()
        return logs_dict


    @torch.no_grad()
    def soft_update(src, tgt, tau: float):
        src_ps = [p.data for p in src.parameters()]
        tgt_ps = [p.data for p in tgt.parameters()]
        torch._foreach_mul_(tgt_ps, 1.0 - tau)
        torch._foreach_add_(tgt_ps, src_ps, alpha=tau)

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
        update_actor = (update_index % args.policy_frequency == 1 if args.num_updates > 1
                        else global_step % args.policy_frequency == 0)
        inputs = prepared = None
        if prioritized is not None:
            inputs = per_inputs(prioritized, data, update_actor, args.obs_normalization)
            with torch.set_grad_enabled(update_actor), autocast(
                device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
            ):
                prepared = prepare_actor(actor, inputs, update_actor, args.obs_normalization)
        logs_dict = update_main(data, meanstd, logs_dict, history, prioritized is not None, inputs, prepared)
        if prioritized is not None:
            # Consume graph-owned errors before another compiled update can reuse
            # their buffers. The callback owns only metadata and detached scores.
            priority_feedback(prioritized, logs_dict.pop("_per_td_errors"))
        if update_actor:
            if prioritized is None:
                logs_dict = update_pol(data, logs_dict, history)
            else:
                # Only dQ/da is needed by the Actor; Q weights were already stepped.
                # Keep action gradients, avoid unused Q-parameter backward work,
                # and restore every original flag even when the update raises.
                parameters = list(qnet.parameters())
                requires_grad = [parameter.requires_grad for parameter in parameters]
                try:
                    for parameter in parameters:
                        parameter.requires_grad_(False)
                    logs_dict = update_pol(data, logs_dict, history, inputs, prepared)
                finally:
                    for parameter, enabled in zip(parameters, requires_grad):
                        parameter.requires_grad_(enabled)
        soft_update(qnet, qnet_target, args.tau)
        return logs_dict

    def step_schedulers():
        """Call once at the end of each native outer vector iteration."""
        actor_scheduler.step()
        q_scheduler.step()
        alpha_scheduler.step()

    return SimpleNamespace(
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
