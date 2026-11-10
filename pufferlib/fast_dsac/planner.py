"""First-action lookahead using an independent model and frozen native heads.

This module proposes a correction; readiness, quality gates and multi-agent
arbitration decide whether it may be executed. It owns no real recurrent state.
"""
import math

import torch
from torch.nn import functional as F

from .computation import _actor_parameters, _critic_heads


def expected_reward(logits, conditions, goal):
    collision, offroad, goal_reward = conditions.unbind(-1)
    bonus = goal.float() * goal_reward
    outcomes = torch.stack((bonus, collision + bonus, offroad + bonus,
                            collision + offroad + bonus), -1).clamp(-1, 1)
    return (logits.softmax(-1) * outcomes).sum(-1)


def target_action(actor, h, noise, radius):
    """Native rsample_target, with caller-owned common random numbers."""
    mean, std = _actor_parameters(actor, h)
    residual = std * noise
    raw = mean + residual
    residual = raw - mean
    # Evaluate at raw, exactly as GaussDistribution.rsample_target does.
    log_prob = (-.5 * ((raw - mean) / std).square() - std.log()
                - .5 * math.log(2 * math.pi)).sum(-1)
    jacobian = (2 * residual + 2 * F.softplus(-2 * residual)
                - math.log(4) - math.log(radius)).sum(-1)
    return mean + radius * residual.tanh(), log_prob + jacobian


class FirstActionPlanner:
    def __init__(self, state, args, env, *, samples=32, particles=4, chunk_size=64,
                 timeout_bootstrap="ppo_proxy"):
        if any(type(v) is not int or v <= 0 for v in (samples, particles, chunk_size)) or samples < 2:
            raise ValueError("Planner requires at least two candidates and positive particle/chunk counts")
        if not math.isfinite(args.policy_noise) or args.policy_noise <= 0:
            raise ValueError("Native target-action truncation radius must be positive")
        if (env["goal_behavior"] not in (0, 2) or env["collision_behavior"] != 0
                or env["offroad_behavior"] != 0):
            raise ValueError("This planner requires terminal goals and non-stopping collision/offroad rules")
        if timeout_bootstrap not in ("ppo_proxy", "final_observation"):
            raise ValueError("Unknown timeout bootstrap convention")
        if any(not math.isfinite(env[key]) or env[key] < 0 for key in ("goal_radius", "goal_speed")):
            raise ValueError("Goal geometry must be finite and nonnegative")
        if torch.tensor(env["dt"], dtype=torch.float32).item() != state.model_spec["dt"]:
            raise ValueError("Planner and world model use different delta_local dt")
        self.state, self.args = state, args
        self.horizon = state.model_spec["learning"]["horizon"]
        self.samples, self.particles, self.chunk_size = samples, particles, chunk_size
        self.goal_radius, self.goal_speed = env["goal_radius"], env["goal_speed"]
        self.timeout_bootstrap = timeout_bootstrap
        spec = dict(score="native_target_ensemble_paired_gain_v2", samples=samples, particles=particles,
                    chunk_size=chunk_size, horizon=self.horizon, gamma=args.gamma,
                    policy_noise=args.policy_noise, use_cdq=args.use_cdq,
                    disable_bootstrap=args.disable_bootstrap, timeout_bootstrap=timeout_bootstrap,
                    goal_radius=self.goal_radius, goal_speed=self.goal_speed)
        if state.planning_spec is not None and state.planning_spec != spec:
            raise ValueError("Planner settings differ from the saved decision state")
        state.planning_spec = spec

    @torch.no_grad()
    def _score(self, embedding, memory, current, conditions, candidates, resets, noise, model):
        b, k, _ = candidates.shape
        p = self.particles
        def expand(value):
            return value[:, None, None].expand(b, k, p, *value.shape[1:]).reshape(b * k * p, *value.shape[1:])
        e = expand(embedding)
        h, c = (expand(value) for value in memory)
        physical = expand(current)
        ego, goal_xy = physical[:, :8], physical[:, 8:10]
        remaining = physical[:, 13].long()
        rewards = expand(conditions)
        reset = expand(resets)
        eps = noise[:, None].expand(b, k, p, self.horizon, 3).reshape(-1, self.horizon, 3)
        action = candidates[:, :, None].expand(b, k, p, 3).reshape(-1, 3)
        alive = (physical[:, 10:13] == 0).all(-1) & (remaining > 0)
        eligible = alive.clone()
        finite = torch.ones_like(alive)
        total = torch.zeros_like(remaining, dtype=torch.float32)
        discount = torch.ones_like(total)
        tail_h = h
        tail_allowed = alive.clone()
        ref, alpha = self.state.reference, self.state.reference_alpha
        for t in range(self.horizon):
            active = alive & (t < remaining)
            entropy = torch.zeros_like(total)
            if t:
                # Conditional Q(s,a0): entropy starts at policy-chosen a1.
                action, log_prob = target_action(ref.actor_head, h, eps[:, t - 1], self.args.policy_noise)
                entropy = -alpha * log_prob
            # At t=0 particles differ only in their FUTURE continuation noise.
            # Compute the deterministic first prediction/cell once per candidate.
            stride = p if t == 0 else 1
            predicted, logits, next_ego = model(e[::stride], (h[::stride], c[::stride]),
                                                         action[::stride], ego[::stride])
            next_h, next_c = ref.memory.cell(
                predicted, (torch.where(reset[::stride, t, None], 0, h[::stride]),
                            torch.where(reset[::stride, t, None], 0, c[::stride])))
            if t == 0 and p > 1:
                predicted, logits, next_ego, next_h, next_c = (
                    value.repeat_interleave(p, dim=0)
                    for value in (predicted, logits, next_ego, next_h, next_c))
            reached = (((next_ego[:, :2] - goal_xy).square().sum(-1) < self.goal_radius ** 2)
                       & (next_ego[:, 3:5].square().sum(-1) <= self.goal_speed ** 2) & active)
            reward = expected_reward(logits, rewards, reached)
            end = active & (t + 1 == remaining)
            proxy = end & (self.timeout_bootstrap == "ppo_proxy") & (not self.args.disable_bootstrap)
            next_h = torch.where(proxy[:, None], h, next_h)
            next_c = torch.where(proxy[:, None], c, next_c)
            finite &= ~active | (torch.isfinite(predicted).all(-1) & torch.isfinite(logits).all(-1)
                                 & torch.isfinite(next_ego).all(-1) & torch.isfinite(next_h).all(-1)
                                 & torch.isfinite(next_c).all(-1) & torch.isfinite(reward + entropy))
            total += torch.where(active, discount * (reward + entropy), 0)
            discount = torch.where(active, discount * self.args.gamma, discount)
            tail_h = torch.where(active[:, None], next_h, tail_h)
            tail_allowed &= ~reached
            if self.args.disable_bootstrap:
                tail_allowed &= ~end
            alive &= ~reached
            e, ego, h, c = predicted, next_ego, next_h, next_c
        tail_action, tail_log_prob = target_action(ref.actor_head, tail_h, eps[:, -1], self.args.policy_noise)
        first, second = _critic_heads(ref.critic_head, tail_h, tail_action, mean_only=True)
        value = torch.minimum(first, second) if self.args.use_cdq else (first + second) / 2
        value = value - alpha * tail_log_prob
        finite &= ~tail_allowed | torch.isfinite(value)
        total += torch.where(tail_allowed, discount * value, 0)
        valid = finite & eligible & torch.isfinite(total)
        # Reject a candidate if any of its shared-noise particles is invalid.
        total, valid = total.reshape(b, k, p).mean(-1), valid.reshape(b, k, p).all(-1)
        return torch.where(valid, total, -torch.inf)

    @torch.no_grad()
    def propose(self, embedding, memory, current, conditions, baseline, *, memory_resets, reference_version, quality=None):
        """Inputs use the stated reference AFTER consuming the current observation.

        baseline is the live Actor's raw proposal, never resampled or clipped here.
        memory_resets[B,H] names frozen-reference context boundaries before successor
        observations. The caller, rather than the planner, owns these clocks.
        """
        if reference_version != self.state.reference_version:
            raise ValueError("Stale reference recurrent context")
        b = embedding.shape[0]
        if (embedding.shape != (b, self.state.model_spec["embedding_size"])
                or len(memory) != 2 or any(v.shape != (b, self.state.model_spec["memory_size"]) for v in memory)
                or current.shape != (b, 14) or conditions.shape != (b, 3) or baseline.shape != (b, 3)
                or memory_resets.shape != (b, self.horizon) or memory_resets.dtype != torch.bool):
            raise ValueError("Planner input shapes or memory-reset flags differ")
        if any(v.device != embedding.device for v in (*memory, current, conditions, baseline, memory_resets,
                                                      self.state.reference_alpha)):
            raise ValueError("Planner inputs and reference must share one device")
        if not torch.isfinite(baseline).all().item():
            raise FloatingPointError("Nonfinite live Actor baseline")
        if b == 0:
            empty = baseline.new_empty(0)
            return dict(action=baseline, baseline=baseline, baseline_score=empty, best_score=empty,
                        predicted_gain=empty, comparable=empty.bool(), disagreement=empty, action_support=empty, baseline_support=empty,
                        reference_version=reference_version)
        outputs, baseline_scores, best_scores, gains, disagreements, supports, base_supports = [], [], [], [], [], [], []
        with torch.autocast(device_type=embedding.device.type, enabled=False):
            for start in range(0, b, self.chunk_size):
                end = min(start + self.chunk_size, b)
                h, c = (value[start:end].float() for value in memory)
                mean, std = _actor_parameters(self.state.reference.actor_head, h)
                draws = torch.randn(end - start, self.samples - 1, 3, device=h.device,
                                    generator=self.state.planner_rng)
                candidates = torch.cat((baseline[start:end, None].float(),
                                        mean[:, None] + std[:, None] * draws), 1)
                noise = torch.randn(end - start, self.particles, self.horizon, 3,
                                    device=h.device, generator=self.state.planner_rng)
                scores = torch.stack([
                    self._score(embedding[start:end].float(), (h, c), current[start:end].float(),
                                conditions[start:end].float(), candidates, memory_resets[start:end], noise, member)
                    for member in self.state.model.members])
                valid = torch.isfinite(scores).all(0) & torch.isfinite(scores[:, :, :1]).all(0)
                paired = scores - scores[:, :, :1]
                support = ((candidates.clamp(-1, 1) - mean[:, None]) / std[:, None]).abs().amax(-1)
                allowed = valid
                if quality is not None:
                    allowed = valid & (support <= quality["support_limit"])
                    allowed &= (paired.amax(0) - paired.amin(0)) <= quality["disagreement_limit"]
                    allowed[:, 0] = valid[:, 0]  # Baseline is always retained as fallback.
                robust = torch.where(allowed, paired.amin(0), -torch.inf)
                gain, index = robust.max(-1)
                usable = torch.isfinite(gain)
                index = torch.where(usable, index, 0)
                row = torch.arange(end - start, device=h.device)
                action = candidates[row, index]
                chosen = paired[:, row, index]
                outputs.append(action)
                supports.append(support[row, index])
                base_supports.append(support[:, 0])
                disagreements.append(torch.where(usable, chosen.amax(0) - chosen.amin(0), torch.inf))
                gains.append(torch.where(usable, gain, 0))
                baseline_scores.append(scores[:, :, 0].mean(0))
                best_scores.append(scores[:, row, index].mean(0))
        base, best = torch.cat(baseline_scores), torch.cat(best_scores)
        comparable = torch.isfinite(base) & torch.isfinite(best)
        gain = torch.cat(gains)
        return dict(action=torch.cat(outputs), baseline=baseline, baseline_score=base,
                    best_score=best, predicted_gain=gain, comparable=comparable,
                    disagreement=torch.cat(disagreements), action_support=torch.cat(supports),
                    baseline_support=torch.cat(base_supports),
                    reference_version=reference_version)
