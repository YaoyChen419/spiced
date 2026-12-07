"""Segment metadata and proportional PER, independent of raw replay and learners.

Adapted from the PER semantics in SPiCED ftlstm-sharedQ@0a9ffcefee3ee0f2893967b96ad323356e5ca3ec.
Only metadata is owned here. The caller stores each stable-ID vector once, then
records the same logical step. History construction and loss weighting are separate.
"""
from dataclasses import dataclass
import math

import torch

import pufferlib


@dataclass(frozen=True)
class SegmentSample:
    """One row per sampled segment; starts/generations are absolute replay times.

    probabilities and weights describe the draw, before any priority feedback.
    weights=None disables IS without disabling prioritized sampling. Short segment
    tails and loss-invalid context must be excluded by the raw-data adapter.
    """
    segment_ids: torch.Tensor
    generations: torch.Tensor
    agents: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    probabilities: torch.Tensor
    weights: torch.Tensor | None
    source: object


class PrioritizedSegments:
    """Full-vector, same-agent segments over an existing ring of raw observations."""
    def __init__(self, num_agents, capacity, device, *, alpha, eps, length=32,
                 keep_episode_memory=False):
        if any(type(value) is not int or value <= 0 for value in (num_agents, capacity, length)) or capacity < length:
            raise pufferlib.APIUsageError("PER needs positive agent/capacity/length values and capacity >= length")
        if (type(alpha) not in (int, float) or not math.isfinite(alpha) or not 0 <= alpha <= 1
                or type(eps) not in (int, float) or not math.isfinite(eps)
                or not torch.finfo(torch.float32).tiny <= eps <= torch.finfo(torch.float32).max):
            raise pufferlib.APIUsageError("PER alpha must be in [0,1] and epsilon a positive normal FP32 value")
        if type(keep_episode_memory) is not bool:
            raise pufferlib.APIUsageError("keep_episode_memory must be boolean")
        self.num_agents, self.capacity, self.length = num_agents, capacity, length
        self.alpha, self.eps = alpha, eps
        self.keep_episode_memory = keep_episode_memory
        self.mass = torch.zeros((num_agents, capacity), dtype=torch.float32, device=device)
        self.device = self.mass.device
        self.ready = torch.zeros_like(self.mass, dtype=torch.bool)
        self.ready_cpu = torch.zeros((num_agents, capacity), dtype=torch.bool, device="cpu")
        self.segment_lengths = torch.zeros_like(self.mass, dtype=torch.long)
        self.generations = torch.full_like(self.segment_lengths, -1)
        self.generations_cpu = torch.full((num_agents, capacity), -1, dtype=torch.long, device="cpu")
        # Every raw slot names the absolute start of its owner segment. Expiring
        # any required slot invalidates that candidate, not just its start slot.
        self.owners = torch.full_like(self.generations_cpu, -1)
        self.starts = torch.full((num_agents,), -1, dtype=torch.long, device="cpu")
        self.lengths = torch.zeros_like(self.starts)
        self.learning_counts = torch.zeros_like(self.starts)
        self.agents = torch.arange(num_agents, device="cpu")
        self.max_mass = torch.ones((), device=self.device)
        # Cache IDs only while candidate membership is unchanged. Priority
        # feedback changes masses, so gather those afresh on every draw.
        self.candidates = self.cumulative = None
        self.num_ready = self.next_step = 0
        self.expired_segments = self.stale_feedback = self.nonfinite_updates = 0
        self.source = object()

    def _expire(self, agents, starts):
        slots = starts.remainder(self.capacity)
        live = ((starts >= 0) & (self.generations_cpu[agents, slots] == starts)
                & self.ready_cpu[agents, slots])
        agents, slots = agents[live], slots[live]
        count = agents.numel()
        self.ready_cpu[agents, slots] = False
        if count:
            gpu_agents, gpu_slots = agents.to(self.device), slots.to(self.device)
            self.ready[gpu_agents, gpu_slots] = False
            self.mass[gpu_agents, gpu_slots] = 0
        self.num_ready -= count
        self.expired_segments += count
        if count:
            self.candidates = None

    def _finish(self, selected):
        agents = self.agents[selected & (self.lengths > 0)]
        learned = agents[self.learning_counts[agents] > 0]
        slots = self.starts[learned].remainder(self.capacity)
        self.ready_cpu[learned, slots] = True
        if learned.numel():
            gpu_agents, gpu_slots = learned.to(self.device), slots.to(self.device)
            self.ready[gpu_agents, gpu_slots] = True
            self.segment_lengths[gpu_agents, gpu_slots] = self.lengths[learned].to(self.device)
            self.mass[gpu_agents, gpu_slots] = self.max_mass
        self.num_ready += learned.numel()
        if learned.numel():
            self.candidates = None
        self.starts[agents] = -1
        self.lengths[agents] = self.learning_counts[agents] = 0

    @torch.no_grad()
    def record(self, step, valid, ends, *, memory_end=False, cpu_events=None):
        """Record one complete vector after storing its raw transition at step % C.

        valid is loss eligibility; ends is true terminal OR timeout. Recurrent
        mode retains all context and closes only on segment/window boundaries.
        memory_end describes the old action's window, not an episode terminal.
        """
        if type(step) is not int or step != self.next_step:
            raise pufferlib.APIUsageError("PER clocks must start at zero and advance once per complete vector")
        if any(not isinstance(value, torch.Tensor) or value.shape != (self.num_agents,)
               or value.dtype != torch.bool or value.device != self.device for value in (valid, ends)):
            raise pufferlib.APIUsageError("PER validity/events must be stable-ID boolean vectors on its device")
        if type(memory_end) is not bool or (memory_end and not self.keep_episode_memory):
            raise pufferlib.APIUsageError("memory_end is a boolean boundary for recurrent collection only")
        if cpu_events is None:
            valid, ends = valid.cpu(), ends.cpu()
        else:
            if (not isinstance(cpu_events, tuple) or len(cpu_events) != 2
                    or any(not isinstance(v, torch.Tensor) or v.device.type != "cpu"
                           or v.dtype != torch.bool or v.shape != (self.num_agents,) for v in cpu_events)):
                raise pufferlib.APIUsageError("CPU events must be matching boolean worker vectors")
            valid, ends = cpu_events
        if not self.keep_episode_memory:
            self._finish(~valid)
        slot = step % self.capacity
        self._expire(self.agents, self.owners[:, slot])
        self.owners[:, slot] = -1
        context = torch.ones_like(valid) if self.keep_episode_memory else valid
        new = context & (self.lengths == 0)
        self.starts[new] = step
        new_agents = self.agents[new]
        self.generations_cpu[new_agents, slot] = step
        if new_agents.numel():
            self.generations[new_agents.to(self.device), slot] = step
        self.owners[context, slot] = self.starts[context]
        self.lengths += context.long()
        self.learning_counts += valid.long()
        finished = self.lengths == self.length
        if not self.keep_episode_memory:
            finished = finished | (valid & ends)
        else:
            finished = finished | ends
            if memory_end:
                finished = torch.ones_like(finished)
        self._finish(finished)
        self.next_step += 1

    @torch.no_grad()
    def sample(self, learning_positions, beta=None, *, defer_weight_check=False):
        """Draw B/L segments globally with replacement; no refill or new raw storage."""
        if type(learning_positions) is not int or learning_positions <= 0 or learning_positions % self.length:
            raise pufferlib.APIUsageError("PER learning-position budget must be positive and divisible by segment length")
        if beta is not None and (type(beta) not in (int, float) or not math.isfinite(beta) or not 0 <= beta <= 1):
            raise pufferlib.APIUsageError("PER beta must be None or a finite value in [0,1]")
        if self.num_ready == 0:
            raise pufferlib.APIUsageError("No completed valid PER segments; collect before sampling")
        count = learning_positions // self.length
        if self.candidates is None:
            self.candidates = self.ready_cpu.flatten().nonzero().flatten().to(self.device)
            if self.alpha > 0:
                self.cumulative = torch.empty(self.candidates.numel(), dtype=torch.float64, device=self.device)
        candidates = self.candidates
        if self.alpha > 0:
            # Same ordered FP64 inverse-CDF draw as FastTD3, excluding zero-mass
            # noncandidates instead of scanning every raw replay slot.
            mass = self.mass.flatten()[candidates]
            torch.cumsum(mass, 0, dtype=torch.float64, out=self.cumulative)
            total = self.cumulative[-1]
            draws = torch.rand(count, device=self.device, dtype=torch.float64) * total
            draws.clamp_(max=torch.nextafter(total, torch.zeros_like(total)))
            selected = torch.searchsorted(self.cumulative, draws, right=True)
            indices = candidates[selected]
            probabilities = mass[selected].double() / total
        else:
            indices = candidates[torch.randint(candidates.numel(), (count,), device=self.device)]
            probabilities = torch.full((count,), 1 / self.num_ready, dtype=torch.float64, device=self.device)
        weights = None if beta is None else (self.num_ready * probabilities).pow(-beta).float()
        if weights is not None and not defer_weight_check and not torch.isfinite(weights).all().item():
            raise pufferlib.APIUsageError("PER IS weights overflowed; no automatic clipping is applied")
        starts = self.generations.flatten()[indices]
        return SegmentSample(indices, starts.clone(), indices // self.capacity, starts,
                             self.segment_lengths.flatten()[indices], probabilities, weights, self.source)

    def _check_sample(self, sample):
        """Validate structure on CPU and return device checks for one combined read."""
        if not isinstance(sample, SegmentSample) or sample.source is not self.source:
            raise pufferlib.APIUsageError("PER feedback must refer to a sample from this replay session")
        indices, generations = sample.segment_ids, sample.generations
        if (indices.ndim != 1 or indices.numel() == 0 or indices.dtype != torch.long
                or generations.shape != indices.shape or generations.dtype != torch.long
                or indices.device != self.device or generations.device != self.device
                or sample.lengths.shape != indices.shape or sample.lengths.dtype != torch.long
                or sample.lengths.device != self.device):
            raise pufferlib.APIUsageError("Invalid PER segment IDs or generations")
        invalid = (indices < 0) | (indices >= self.mass.numel())
        # Clamp only the validation gather, so malformed IDs can be reported
        # without a device-side indexing failure before the combined CPU read.
        safe = indices.clamp(0, self.mass.numel() - 1)
        alive = self.ready.flatten()[safe] & (self.generations.flatten()[safe] == generations)
        return invalid.any().long(), (~alive).sum()

    @torch.no_grad()
    def update(self, sample, errors, mask):
        """Consume detached [drawn segments,L] TD errors after one Q update.

        Duplicate draws use the maximum NEW mass, not max(old mass,new mass).
        Invalid/padded errors are selected out before aggregation, including NaNs.
        """
        invalid_ids, stale = self._check_sample(sample)
        shape = (sample.segment_ids.numel(), self.length)
        if (errors.shape != shape or mask.shape != shape or not errors.is_floating_point()
                or mask.dtype != torch.bool or errors.device != self.device or mask.device != self.device):
            raise pufferlib.APIUsageError("PER feedback requires matching floating errors and boolean [segments,L] masks")
        positions = torch.arange(self.length, device=self.device)[None, :]
        invalid_mask = (mask & (positions >= sample.lengths[:, None])).any() | ~mask.any(dim=1).all()
        priorities = torch.where(mask, errors.float(), 0).sum(dim=1)
        mass = (priorities.clamp_min(0) + self.eps).pow(self.alpha)
        finite = torch.isfinite(mass)
        invalid_ids, stale, invalid_mask, nonfinite = torch.stack(
            (invalid_ids, stale, invalid_mask.long(), (~finite).sum())).cpu().tolist()
        # Preserve checks and error precedence before any priority-state mutation.
        if invalid_ids:
            raise pufferlib.APIUsageError("Invalid PER segment IDs or generations")
        if stale:
            self.stale_feedback += stale
            raise pufferlib.APIUsageError("PER segment data was overwritten; stale priority feedback rejected")
        if invalid_mask:
            raise pufferlib.APIUsageError("Every sampled segment needs valid feedback within its real length")
        self.nonfinite_updates += nonfinite
        mass = torch.where(finite, mass, self.max_mass)
        self.max_mass.copy_(torch.maximum(self.max_mass, mass.max()))
        self.mass.flatten().scatter_reduce_(0, sample.segment_ids, mass, reduce="amax", include_self=False)
