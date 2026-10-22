"""PER-only critic reduction around pinned FlashSAC source.

Upstream: Holiday-Robot/FlashSAC@87edc9061150ae9e962dd84e6544e27a1554b3ab
flash_rl/agents/flashSAC/update.py, update_critic (MIT; see vendor LICENSE).
The official agent.update and network-update bytecode is reused with private,
per-learner function globals. No module globals or upstream files are patched.
"""
from types import FunctionType, MethodType
from typing import Optional

import torch
from torch.amp.grad_scaler import GradScaler

from flash_rl.agents.flashSAC.update import (
    _select_min_q_log_probs, _compute_categorical_td_target, add_prefix_to_keys,
)
from flash_rl.agents.utils.network import Network
from flash_rl.buffers import Batch


def update_critic_per(
    actor: Network,
    critic: Network,
    target_critic: Network,
    temperature: Network,
    batch: Batch,
    min_v: float,
    max_v: float,
    num_bins: int,
    gamma: float,
    n_step: int,
    device: torch.device,
    use_amp: bool,
    grad_scaler: Optional[GradScaler],
    importance_weights: torch.Tensor,
    priority_callback,
) -> dict[str, torch.Tensor]:
    """Update critic network.

    Args:
        actor: Actor network.
        critic: Critic network.
        target_critic: Target critic network.
        temperature: Temperature network.
        batch: Batch of transitions.
        min_v: Minimum value for categorical distribution.
        max_v: Maximum value for categorical distribution.
        num_bins: Number of bins for categorical distribution.
        gamma: Discount factor.
        n_step: N-step return.
        device: Device to use.
        use_amp: Whether to use automatic mixed precision.
        grad_scaler: GradScaler for FP16 AMP.
    """

    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        # Compute target values
        with torch.no_grad():
            next_actions, info = actor(
                observations=batch["actor_next_observation"],
                training=False,
            )
            # Clone variables to prevent overwriting
            next_actions = next_actions.clone()
            next_actor_log_probs = info["log_prob"].clone()

            temp_value = temperature()

            next_actor_entropy = temp_value * next_actor_log_probs
            obs_all = torch.cat([batch["observation"], batch["next_observation"]], dim=0)  # type: ignore
            act_all = torch.cat([batch["action"], next_actions], dim=0)  # type: ignore

            # qs_all: (2, 2*B)
            # q_infos_all['log_probs']: (2, 2*B, num_bins)
            qs_all, q_infos_all = target_critic(
                observations=obs_all,
                actions=act_all,
                training=True,
            )
            next_qs = qs_all.chunk(2, dim=1)[1]
            next_q_log_probs = q_infos_all["log_prob"].chunk(2, dim=1)[1]
            next_q_log_probs = _select_min_q_log_probs(next_qs, next_q_log_probs)

            # Compute target probs
            target_probs = _compute_categorical_td_target(
                target_log_probs=next_q_log_probs,
                reward=batch["reward"],  # type: ignore
                done=batch["terminated"],  # type: ignore
                actor_entropy=next_actor_entropy,
                gamma=gamma**n_step,
                num_bins=num_bins,
                min_v=min_v,
                max_v=max_v,
            )
            max_entropy_bonus = next_actor_entropy.max()

        # Compute predicted q-value
        pred_qs_all, pred_q_infos = critic(
            observations=obs_all,
            actions=act_all,
            training=True,
        )
        pred_log_probs = torch.chunk(pred_q_infos["log_prob"], 2, dim=1)[0]

        ce_loss = -(target_probs.unsqueeze(0) * pred_log_probs).sum(dim=-1)  # (2, B)
        critic_loss = (ce_loss * importance_weights.detach().unsqueeze(0)).mean()
        # KL(target || prediction), averaged over the two Q distributions.
        # This changes sampling priority only; native CE and TD target stay intact.
        target = target_probs.detach().float()
        negative_entropy = (target * target.clamp_min(1e-12).log()).sum(dim=-1)
        priorities = (ce_loss.detach().float().mean(dim=0) + negative_entropy).clamp_min(0).clone()

    # Gradient step
    assert critic.optimizer is not None
    critic.optimizer.zero_grad(set_to_none=True)
    if use_amp:
        assert grad_scaler is not None
        grad_scaler.scale(critic_loss).backward()  # type: ignore
        grad_scaler.step(critic.optimizer)
        grad_scaler.update()
    else:
        critic_loss.backward()  # type: ignore
        critic.optimizer.step()

    # LR scheduler
    if critic.scheduler is not None:
        critic.scheduler.step()

    # Weight Normalization
    critic.normalize_parameters()

    update_info = {
        "loss": critic_loss,
        "max_entropy_bonus": max_entropy_bonus,
    }
    update_info = add_prefix_to_keys(update_info, "critic")

    priority_callback(priorities)
    return update_info

def bind_per_update(learner):
    from flash_rl.agents.flashSAC import agent as native
    replay = learner._replay_buffer

    def actor_uniform(**kwargs):
        kwargs['batch'] = replay.uniform_actor_batch()
        try:
            return native.update_actor(**kwargs)
        finally:
            replay.bind_critic_sample()

    def critic_prioritized(**kwargs):
        return update_critic_per(**kwargs, importance_weights=replay.importance_weights,
                                 priority_callback=replay.update_priorities)

    # Dependency injection using isolated namespaces preserves the exact official
    # actor -> temperature -> critic -> target order and update/normalization code.
    dispatch = FunctionType(native._update_networks.__code__,
        dict(native._update_networks.__globals__, update_actor=actor_uniform,
             update_critic=critic_prioritized), name='_update_networks_per')
    update = FunctionType(native.FlashSACAgent.update.__code__,
        dict(native.FlashSACAgent.update.__globals__, _update_networks=dispatch),
        name='update_with_per')
    return MethodType(update, learner)
