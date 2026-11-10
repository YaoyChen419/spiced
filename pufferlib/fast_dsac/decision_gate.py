"""Held-out empirical calibration and conservative scene-level arbitration.

Calibration errors on real teacher-action trajectories are diagnostics, not a
counterfactual guarantee on unseen actions. Model/Actor performance still needs
the paired real-environment acceptance in the final stage.
"""
from copy import deepcopy
import math

import torch
from torch.nn import functional as F

from .computation import _actor_parameters, _critic_heads
from .planner import expected_reward, target_action
from .world_model_data import sample_sequences
from .world_model_learning import initial_context, rollout, teacher_embeddings

REASONS = {0: "replaced", 1: "model_not_qualified", 2: "invalid_score", 3: "insufficient_gain",
           4: "model_disagreement", 5: "outside_action_support", 6: "inactive",
           7: "scene_conflict", 8: "same_physical_action"}


class DecisionGate:
    def __init__(self, state, planner, *, minimum_starts, minimum_positive_events,
                 maximum_prediction_ratio, maximum_event_brier, quantile):
        if (any(type(v) is not int or v <= 0 for v in (minimum_starts, minimum_positive_events))
                or any(not math.isfinite(v) or v <= 0 for v in
                       (maximum_prediction_ratio, maximum_event_brier, quantile))
                or not .5 < quantile < 1 or maximum_prediction_ratio >= 1 or maximum_event_brier > 2
                or minimum_starts > state.model_spec["learning"]["batch_size"]
                or minimum_positive_events > state.model_spec["learning"]["batch_size"] * planner.horizon):
            raise ValueError("Calibration counts and quality limits must be explicitly valid")
        if planner.state is not state:
            raise ValueError("Gate and planner must use the same independent decision state")
        self.state, self.planner = state, planner
        self.policy = dict(minimum_starts=minimum_starts, minimum_positive_events=minimum_positive_events,
                           maximum_prediction_ratio=maximum_prediction_ratio,
                           maximum_event_brier=maximum_event_brier, quantile=quantile)
        if state.calibration is not None and state.calibration["policy"] != self.policy:
            state.ready = False

    @torch.no_grad()
    def calibrate(self, data, *, cache=None):
        state, planner = self.state, self.planner
        state.ready = False
        state.calibration = None
        batch = sample_sequences(data, state.model_spec["learning"]["batch_size"], planner.horizon,
                                 generator=state.validation_rng, split="validation", context_length=state.model_spec["context_length"], require_full=True)
        if batch is None:
            return None
        with torch.autocast(device_type=data["observations"].device.type, enabled=False):
            record = self._calibration(data, batch, cache)
        state.calibration = record
        state.ready = record["passed"]
        return record

    def _calibration(self, data, batch, cache=None):
        state, planner = self.state, self.planner
        rows, mask, starts = batch["transitions"], batch["mask"], batch["starts"]
        wm, ref = rows["world_model"], state.reference
        embedding, memory = initial_context(ref, data, starts, state.model_spec["context_length"], cache)
        target = teacher_embeddings(ref, wm, mask, cache, starts)
        length = mask.sum(-1)
        row = torch.arange(length.numel(), device=mask.device)
        last = length - 1
        h, c = memory
        real_hidden = []
        for t in range(planner.horizon):
            nh, nc = ref.memory.cell(target[:, t],
                                     (torch.where(((wm["collection_step"][:, t] + 1).remainder(state.model_spec["context_length"]) == 0)[:, None], 0, h),
                                      torch.where(((wm["collection_step"][:, t] + 1).remainder(state.model_spec["context_length"]) == 0)[:, None], 0, c)))
            proxy = wm["truncated"][:, t] & ~wm["terminated"][:, t]
            if planner.timeout_bootstrap == "ppo_proxy" and not planner.args.disable_bootstrap:
                nh, nc = torch.where(proxy[:, None], h, nh), torch.where(proxy[:, None], c, nc)
            h, c = nh, nc
            real_hidden.append(h)
        real_hidden = torch.stack(real_hidden, 1)
        real_h = real_hidden[row, last]
        noise = torch.randn(real_h.shape[0], planner.horizon, 3, device=mask.device, generator=state.validation_rng)
        def value(h):
            action, log_prob = target_action(ref.actor_head, h, noise[:, -1], planner.args.policy_noise)
            q1, q2 = _critic_heads(ref.critic_head, h, action, mean_only=True)
            q = torch.minimum(q1, q2) if planner.args.use_cdq else (q1 + q2) / 2
            return q - state.reference_alpha * log_prob
        conditions = rows["observations"][:, 0, 1:4]
        real_reward = (wm["events"].float() * conditions[:, None]).sum(-1).clamp(-1, 1)
        powers = planner.args.gamma ** torch.arange(planner.horizon, device=mask.device)
        tail = ~wm["terminated"][row, last]
        if planner.args.disable_bootstrap:
            tail &= ~wm["truncated"][row, last]
        actual = (real_reward * mask * powers).sum(-1)
        actual += torch.where(tail, planner.args.gamma ** length * value(real_h), 0)
        for t in range(1, planner.horizon):
            _, log_prob = target_action(ref.actor_head, real_hidden[:, t - 1], noise[:, t - 1], planner.args.policy_noise)
            actual += torch.where(mask[:, t], -powers[t] * state.reference_alpha * log_prob, 0)
        persistence = (target - embedding[:, None]).square().mean(-1)[mask].mean()
        labels = wm["events"][..., 0].long() + 2 * wm["events"][..., 1].long()
        one_hot = F.one_hot(labels, 4)
        counts = torch.bincount(labels[mask], minlength=4)
        scores, errors, ratios, briers = [], [], [], []
        for member in state.model.members:
            predicted, logits, ego, hidden = rollout(member, ref.memory, embedding, memory, wm,
                                                    with_hidden=True, timeout_bootstrap=planner.timeout_bootstrap,
                                                    disable_bootstrap=planner.args.disable_bootstrap,
                                                    context_length=state.model_spec["context_length"])
            mse = (predicted - target).square().mean(-1)[mask].mean()
            ratios.append(mse / persistence.clamp_min(1e-8))
            brier = (logits.softmax(-1) - one_hot).square().sum(-1)[mask]
            sums = brier.new_zeros(4).scatter_add_(0, labels[mask], brier)
            briers.append((sums / counts.clamp_min(1)).max())
            reached = (((ego[..., :2] - wm["states"][:, :1, 0, 11:13]).square().sum(-1)
                        < planner.goal_radius ** 2)
                       & (ego[..., 3:5].square().sum(-1) <= planner.goal_speed ** 2) & mask)
            alive = torch.cat((torch.ones_like(reached[:, :1]), ~reached[:, :-1]), 1).long().cumprod(1).bool()
            reward = expected_reward(logits, conditions[:, None], reached & alive)
            score = (reward * mask * alive * powers).sum(-1)
            for t in range(1, planner.horizon):
                _, log_prob = target_action(ref.actor_head, hidden[:, t - 1], noise[:, t - 1], planner.args.policy_noise)
                score += torch.where(mask[:, t] & alive[:, t], -powers[t] * state.reference_alpha * log_prob, 0)
            score += torch.where(tail & ~reached.any(-1),
                                 planner.args.gamma ** length * value(hidden[row, last]), 0)
            scores.append(score)
            errors.append((score - actual).abs())
        q = self.policy["quantile"]
        scores = torch.stack(scores)
        support_mean, support_std = _actor_parameters(ref.actor_head, memory[0])
        support = ((wm["executed_actions"][:, 0] - support_mean) / support_std).abs().amax(-1)
        # Count unique labels, not repeated draws/overlapping rollout positions.
        ids = torch.stack((wm["agent_id"][mask], wm["collection_step"][mask]), -1)
        unique_ids, inverse = ids.unique(dim=0, return_inverse=True)
        positives = torch.zeros(unique_ids.shape[0], 2, device=mask.device)
        positives.scatter_reduce_(0, inverse[:, None].expand(-1, 2), wm["events"][mask][:, :2].float(), reduce="amax")
        metrics = dict(starts=int(starts.unique(dim=0).shape[0]),
                       positive_events=int(positives.sum(0).min().item()),
                       prediction_ratio=float(torch.stack(ratios).max().item()),
                       event_brier=float(torch.stack(briers).max().item()),
                       margin=float(2 * torch.quantile(torch.stack(errors).amax(0), q).item()),
                       disagreement_limit=float(2 * torch.quantile(scores.amax(0) - scores.amin(0), q).item()),
                       support_limit=float(torch.quantile(support, q).item()))
        passed = (state.updates > 0 and all(math.isfinite(v) for v in metrics.values())
                  and metrics["starts"] >= self.policy["minimum_starts"]
                  and metrics["positive_events"] >= self.policy["minimum_positive_events"]
                  and metrics["prediction_ratio"] <= self.policy["maximum_prediction_ratio"]
                  and metrics["event_brier"] <= self.policy["maximum_event_brier"])
        return dict(metrics, passed=passed, policy=deepcopy(self.policy),
                    reference_version=state.reference_version, updates=state.updates)

    @torch.no_grad()
    def decide(self, embedding, memory, current, conditions, baseline, *, memory_resets,
               reference_version, scene_ids, agent_ids):
        state, calibration = self.state, self.state.calibration
        actions = baseline
        selected = torch.zeros(baseline.shape[0], dtype=torch.bool, device=baseline.device)
        qualified = (state.ready and calibration is not None and calibration["passed"]
                     and calibration["reference_version"] == reference_version == state.reference_version
                     and calibration["updates"] == state.updates and calibration["policy"] == self.policy)
        if not qualified:
            return dict(action=actions, selected=selected, reason="model_not_qualified",
                        reason_code=torch.ones_like(selected, dtype=torch.long))
        if (scene_ids.shape != selected.shape or agent_ids.shape != selected.shape
                or scene_ids.dtype != torch.long or agent_ids.dtype != torch.long
                or scene_ids.device != baseline.device or agent_ids.device != baseline.device
                or agent_ids.unique().numel() != agent_ids.numel()):
            raise ValueError("Scene arbitration requires unique stable agent IDs and aligned scene IDs")
        live = (current[:, 10:13] == 0).all(-1) & (current[:, 13] > 0)
        if not live.all().item():
            rows = live.nonzero().flatten()
            actions = baseline.clone()
            reason = torch.full_like(agent_ids, 6)
            if rows.numel():
                part = self.decide(embedding[rows], tuple(v[rows] for v in memory), current[rows],
                                   conditions[rows], baseline[rows], memory_resets=memory_resets[rows],
                                   reference_version=reference_version, scene_ids=scene_ids[rows], agent_ids=agent_ids[rows])
                actions[rows], selected[rows], reason[rows] = part["action"], part["selected"], part["reason_code"]
            return dict(action=actions, selected=selected, reason="inactive_filtered", reason_code=reason)
        actions = baseline.clone()
        proposal = self.planner.propose(embedding, memory, current, conditions, baseline,
                                        memory_resets=memory_resets, reference_version=reference_version, quality=calibration)
        criteria = ((proposal["comparable"], 2),
                    ((current[:, 10:13] == 0).all(-1) & (current[:, 13] > 0), 6),
                    (proposal["predicted_gain"] > calibration["margin"], 3),
                    (proposal["disagreement"] <= calibration["disagreement_limit"], 4),
                    ((proposal["action_support"] <= calibration["support_limit"])
                     & (proposal["baseline_support"] <= calibration["support_limit"]), 5),
                    ((proposal["action"].clamp(-1, 1) != baseline.clamp(-1, 1)).any(-1), 8))
        eligible = torch.stack([condition for condition, _ in criteria]).all(0)
        reason = torch.full_like(agent_ids, 7)
        for condition, code in reversed(criteria):
            reason = torch.where(condition, reason, code)
        if baseline.shape[0]:
            scenes, group = scene_ids.unique(return_inverse=True)
            best = baseline.new_full((scenes.numel(),), -torch.inf)
            best.scatter_reduce_(0, group, torch.where(eligible, proposal["predicted_gain"], -torch.inf), reduce="amax")
            maximum_id = torch.iinfo(agent_ids.dtype).max
            winners = agent_ids.new_full((scenes.numel(),), maximum_id)
            contenders = eligible & (proposal["predicted_gain"] == best[group])
            winners.scatter_reduce_(0, group, torch.where(contenders, agent_ids, maximum_id), reduce="amin")
            selected = contenders & (agent_ids == winners[group])
            actions[selected] = proposal["action"][selected]
            reason[selected] = 0
        return dict(action=actions, selected=selected, reason="quality_and_scene_gate",
                    reason_code=reason, proposal=proposal)
