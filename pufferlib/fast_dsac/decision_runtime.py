"""Decision-layer lifecycle, separate from native SAC replay and optimization."""
from collections import deque
from copy import deepcopy
import json
import time

import torch

from .decision_gate import DecisionGate, REASONS
from .planner import FirstActionPlanner
from .world_model import build_world_model
from .world_model_learning import ReferenceCache, update_world_model
from .world_model_data import sequence_starts


def configuration(config, checkpoint=None):
    saved = checkpoint["full_args"].get("fastdsac_decision_spec") if checkpoint else None
    path = config.get("fastdsac_decision_config")
    if path == "none":
        if saved is not None and config.get("fastdsac_load_mode") == "resume":
            raise ValueError("Use weights mode to start an Actor-only run from a decision checkpoint")
        return None
    if path:
        with open(path, encoding="utf-8") as file:
            spec = json.load(file)
    else:
        spec = deepcopy(saved)
    if spec is None:
        return None
    if not isinstance(spec, dict) or set(spec) != {"model", "planner", "gate", "schedule", "data_agents"}:
        raise ValueError("Decision config requires model, planner, gate, schedule and data_agents")
    schedule = spec["schedule"]
    if (set(schedule) != {"interval", "updates", "refresh_interval"}
            or any(type(v) is not int or v <= 0 for v in (*schedule.values(), spec["data_agents"]))
            or schedule["refresh_interval"] % schedule["interval"]):
        raise ValueError("Decision schedule uses positive vector iterations; refresh must align with updates")
    if (checkpoint and config.get("fastdsac_load_mode") == "resume"
            and checkpoint.get("decision_state") is not None and spec != saved):
        raise ValueError("Decision resume requires the saved configuration")
    return spec


class DecisionRuntime:
    def __init__(self, learner, collector, spec, env):
        self.learner, self.collector, self.spec = learner, collector, spec
        self.state = build_world_model(learner, env["dt"], **spec["model"],
                                       context_length=collector.sequence_length)
        self.planner = FirstActionPlanner(self.state, learner.args, env, **spec["planner"],
                                          timeout_bootstrap=collector.timeout_bootstrap)
        self.gate = DecisionGate(self.state, self.planner, **spec["gate"])
        device = self.state.reference_alpha.device
        self.h = torch.zeros_like(collector.h)
        self.c = torch.zeros_like(collector.c)
        self.valid = torch.zeros(collector.num_agents, dtype=torch.bool, device=device)
        width = collector.transitions.agents_per_worker
        workers = collector.num_agents // width
        count = min(width, spec["data_agents"])
        self.indices = [torch.randperm(width, device=device, generator=self.state.model_rng)[:count]
                        for _ in range(workers)]
        collector.transitions.model_indices = torch.stack(self.indices).cpu().numpy()
        cache_length = max(learner.args.buffer_size, 2 * collector.sequence_length + self.planner.horizon)
        self.buffers = [deque(maxlen=cache_length) for _ in range(workers)]
        self.calls = 0
        self.corrections = torch.zeros((), dtype=torch.long, device=device)
        self.reasons = torch.zeros(len(REASONS), dtype=torch.long, device=device)
        self.seconds = 0.0
        self.last_model = {}
        print("Independent decision settings:", json.dumps(spec), flush=True)

    @torch.no_grad()
    def policy(self, observations, memory):
        # Keep native sampling/state updates exactly once, under its caller's AMP.
        baseline, next_memory = self.learner.policy(observations, memory)
        t = self.collector.transitions
        ids = torch.as_tensor(t.ids, device=self.h.device)
        if not self.state.ready:
            self.valid[ids] = False
            self.reasons[1] += ids.numel()
            return baseline, next_memory
        steps = torch.as_tensor(self.collector.worker_steps[t.ids // t.agents_per_worker], device=ids.device)
        context_length = self.state.model_spec["context_length"]
        reset = steps.remainder(context_length) == 0
        self.valid[ids] |= reset
        self.h[ids] = torch.where(reset[:, None], 0, self.h[ids])
        self.c[ids] = torch.where(reset[:, None], 0, self.c[ids])
        active = self.valid[ids].nonzero().flatten()
        if active.numel() == 0:
            return baseline, next_memory
        current = t.planning_context
        if current is None:
            raise ValueError("Decision collection requires live current-state metadata; rebuild native extension")
        started = time.perf_counter()
        with torch.autocast(device_type=ids.device.type, enabled=False):
            selected_ids = ids[active]
            ref = self.state.reference
            embedding = ref.memory.encoder(observations[active]).float()
            h, c = ref.memory.cell(embedding, (self.h[selected_ids], self.c[selected_ids]))
            self.h[selected_ids], self.c[selected_ids] = h, c
            resets = (steps[active, None] + torch.arange(1, self.planner.horizon + 1,
                                                        device=ids.device)).remainder(context_length) == 0
            result = self.gate.decide(
                embedding, (h, c), current["state"][active], observations[active, 1:4].float(), baseline[active].float(),
                memory_resets=resets, reference_version=self.state.reference_version,
                scene_ids=current["scene"][active], agent_ids=selected_ids)
            actions = baseline.float().clone()
            actions[active] = result["action"]
            self.reasons += torch.bincount(result["reason_code"], minlength=len(REASONS))
            self.corrections += result["selected"].sum()
        self.calls += 1
        self.seconds += time.perf_counter() - started
        return actions, next_memory

    def observe(self, data):
        transitions = self.collector.transitions
        data, ids = transitions.model_data, transitions.model_ids
        count = transitions.model_indices.shape[1]
        for offset in range(0, len(ids), count):
            worker = int(ids[offset] // transitions.agents_per_worker)
            packet = data[offset:offset + count].detach()
            self.buffers[worker].append(packet)

    def update(self, next_step, q_updates):
        schedule = self.spec["schedule"]
        if not q_updates or next_step % schedule["interval"] or any(not b for b in self.buffers):
            return
        if not self.state.updates or next_step % schedule["refresh_interval"] == 0:
            self.state.refresh_reference(self.learner, self.state.reference_version + 1)
            self.valid.zero_()
        length = min(len(b) for b in self.buffers)
        data = torch.cat([torch.stack(list(b)[-length:], dim=1) for b in self.buffers], dim=0)
        try:
            starts = sequence_starts(data, self.planner.horizon, split="train",
                                     context_length=self.state.model_spec["context_length"])
            cache = ReferenceCache(self.state.reference, data)
            for _ in range(schedule["updates"]):
                metrics = update_world_model(self.state, data, starts=starts, cache=cache)
                if metrics is not None:
                    self.last_model = metrics
            self.gate.calibrate(data, cache=cache)
        except (FloatingPointError, RuntimeError) as error:
            if not isinstance(error, FloatingPointError) and "non-finite" not in str(error):
                raise
            self.state.ready, self.state.calibration = False, None
            self.last_model = {"nonfinite_update": 1}
            print(f"World-model update rejected; Actor retained: {error}", flush=True)

    def metrics(self):
        logs = {"world_model/" + k: float(v.item()) if isinstance(v, torch.Tensor) else v
                for k, v in self.last_model.items()}
        logs.update({"planner/calls": self.calls, "planner/corrections": self.corrections.item(),
                     "planner/host_seconds": self.seconds, "world_model/ready": int(self.state.ready),
                     "world_model/updates": self.state.updates,
                     "world_model/reference_version": self.state.reference_version})
        logs.update({"planner/" + REASONS[i]: value for i, value in enumerate(self.reasons.cpu().tolist())})
        if self.state.calibration is not None:
            logs.update({"world_model/calibration/" + k: v for k, v in self.state.calibration.items()
                         if isinstance(v, (int, float))})
        return logs


class DecisionInference:
    def __init__(self, checkpoint, device, driver):
        from .decision_state import DecisionState
        from .config import BaseArgs
        self.state = DecisionState.inference(checkpoint, device)
        spec = checkpoint["full_args"]["fastdsac_decision_spec"]
        env = {key: getattr(driver, key) for key in
               ("dt", "goal_behavior", "collision_behavior", "offroad_behavior", "goal_radius", "goal_speed")}
        self.planner = FirstActionPlanner(self.state, BaseArgs(**checkpoint["args"]), env, **spec["planner"],
                                          timeout_bootstrap=checkpoint["collection_spec"]["timeout_bootstrap"])
        self.gate = DecisionGate(self.state, self.planner, **spec["gate"])
        self.driver = driver
        self.calls = self.corrections = 0
        self.session = object()

    @torch.no_grad()
    def act(self, observations, memory, baseline):
        if not self.state.ready:
            return baseline
        span = self.state.model_spec["context_length"]
        with torch.autocast(device_type=observations.device.type, enabled=False):
            if memory.get("decision_session") is not self.session:
                memory["decision_session"] = self.session
                memory["decision_step"] = 0
                memory["decision_h"] = observations.new_zeros(observations.shape[0], self.state.model_spec["memory_size"])
                memory["decision_c"] = torch.zeros_like(memory["decision_h"])
            step = memory["decision_step"]
            h, c = memory["decision_h"], memory["decision_c"]
            if step % span == 0:
                h, c = torch.zeros_like(h), torch.zeros_like(c)
            embedding = self.state.reference.memory.encoder(observations).float()
            h, c = self.state.reference.memory.cell(embedding, (h, c))
            memory["decision_h"], memory["decision_c"] = h, c
            memory["decision_step"] = step + 1
            values = self.driver.get_planning_context()
            current = {k: torch.as_tensor(v, device=observations.device) for k, v in values.items()}
            resets = ((step + torch.arange(1, self.planner.horizon + 1, device=observations.device)) % span == 0)
            result = self.gate.decide(embedding, (h, c), current["state"], observations[:, 1:4].float(), baseline,
                memory_resets=resets[None].expand(observations.shape[0], -1),
                reference_version=self.state.reference_version, scene_ids=current["scene"],
                agent_ids=torch.arange(observations.shape[0], device=observations.device))
        self.calls += 1
        self.corrections += int(result["selected"].sum().item())
        return result["action"]
