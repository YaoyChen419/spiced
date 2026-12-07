"""PER adapters over one raw replay, with compact losses and shared histories.

TD feedback is wired in 4D; IS loss weighting is 4E, training dispatch is 4F.
History plans contain only raw data and indices; learned features are never stored here.
"""
from dataclasses import dataclass, replace
import math

import torch
from tensordict import TensorDict

import pufferlib
from pufferlib.observation_history import ObservationHistory, observation_history, history_view, segment_histories
from .prioritized_segments import PrioritizedSegments, SegmentSample
from .replay_adapter import DriveReplay
from .recurrent_replay import RecurrentBatch, RecurrentReplay


@dataclass
class PrioritizedBatch(RecurrentBatch):
    sample: SegmentSample
    position_to_segment: torch.Tensor
    position_in_segment: torch.Tensor
    learning_inverse: torch.Tensor
    unique_positions: torch.Tensor
    timeout_bootstrap: str
    unique_data: TensorDict
    unique_current_indices: torch.Tensor | None
    unique_successor_indices: torch.Tensor | None
    weights: torch.Tensor | None
    actor_history: ObservationHistory | None
    unique_actor_current_indices: torch.Tensor | None
    unique_actor_successor_indices: torch.Tensor | None
    learning_mask: torch.Tensor | None = None
    valid_count: int | None = None
    dense_history: bool = False

    def numel(self):
        return self.data.batch_size[0] if self.valid_count is None else self.valid_count


def fixed_learning_batch(batch, length):
    """Keep the PER draw unchanged; pad only small per-loss fields and indices.

    Raw observations and deterministic history/head computation remain unique.
    Padding aliases a safe real position, but never contributes to any loss,
    EMA, metric, sample counter or priority feedback.
    """
    size = batch.sample.segment_ids.numel() * length
    positions = batch.position_to_segment * length + batch.position_in_segment
    gather = torch.zeros(size, dtype=torch.long, device=positions.device)
    gather[positions] = torch.arange(batch.learning_inverse.numel(), device=positions.device)
    mask = torch.zeros(size, dtype=torch.bool, device=positions.device)
    mask[positions] = True
    grid = torch.arange(size, device=positions.device)
    inverse = batch.learning_inverse[gather]
    return replace(batch, data=batch.unique_data[inverse],
        current_indices=batch.unique_current_indices[inverse],
        successor_indices=batch.unique_successor_indices[inverse],
        position_to_segment=grid // length, position_in_segment=grid % length,
        learning_inverse=inverse,
        unique_positions=positions[batch.unique_positions],
        weights=None if batch.sample.weights is None else batch.sample.weights[grid // length],
        learning_mask=mask, valid_count=batch.learning_inverse.numel())


class _PrioritizedSampling:
    def _segments(self, alpha, eps, length, recurrent):
        self.device = self.observations.device
        self.segments = PrioritizedSegments(self.n_env, self.buffer_size, self.device,
                                           alpha=alpha, eps=eps, length=length,
                                           keep_episode_memory=recurrent)
        self.last_unique_segments = self.last_unique_positions = 0
        self.last_valid_draws = self.last_history_rejected = 0
        self.last_current_tokens = self.last_successor_tokens = 0
        self.last_current_observations = self.last_successor_observations = 0
        self.last_actor_tokens = self.last_actor_observations = 0
        self.last_burn_in_missing = self.last_burn_in_steps = self.last_burn_in_segments = 0
        self._offsets = torch.arange(length + 1, device=self.device)[None, :]

    @torch.no_grad()
    def _burn_in(self, agents, starts):
        """Read up to K contiguous raw observations in the same episode/window."""
        count, width = agents.numel(), self.burn_in_steps
        lengths = torch.zeros(count, dtype=torch.long, device=self.device)
        prefix = self.observations.new_zeros((count, width, self.n_obs))
        self.last_burn_in_missing = self.last_burn_in_steps = 0
        self.last_burn_in_segments = count
        if width == 0 or count == 0:
            return prefix, lengths
        start_slots = starts.remainder(self.buffer_size)
        windows = self.clock_at("memory_windows", agents, start_slots)
        positions = self.clock_at("memory_positions", agents, start_slots)
        offsets = torch.arange(1, width + 1, device=self.device)[None, :]
        expected = starts[:, None] - offsets
        slots = expected.remainder(self.buffer_size)
        within_window = offsets <= positions[:, None]
        matches = ((self.clock_at("collection_steps", agents[:, None], slots) == expected)
                   & (self.clock_at("memory_windows", agents[:, None], slots) == windows[:, None])
                   & (self.clock_at("memory_positions", agents[:, None], slots)
                      == positions[:, None] - offsets))
        ended = self.dones[agents[:, None], slots].bool() & matches
        stop = ~within_window | ~matches | ended
        has_stop = stop.any(dim=1)
        first_stop = stop.long().argmax(dim=1)
        lengths = torch.where(has_stop, first_stop, torch.full_like(first_stop, width))
        missing = (has_stop & (first_stop < width)
                   & within_window.gather(1, first_stop[:, None]).squeeze(1)
                   & ~matches.gather(1, first_stop[:, None]).squeeze(1))
        rows, columns = (torch.arange(width, device=self.device)[None, :] < lengths[:, None]).nonzero(as_tuple=True)
        if rows.numel():
            destinations = lengths[rows] - 1 - columns
            prefix[rows, destinations] = self.observations[agents[rows], slots[rows, columns]]
        self.last_burn_in_missing = int(missing.sum().item())
        self.last_burn_in_steps = int(lengths.sum().item())
        return prefix, lengths

    def _indices(self, size):
        # Immutable ranges may be borrowed by returned batches/compiled graphs.
        cached = getattr(self, "_index_range", None)
        if cached is None or cached.numel() < size:
            cached = torch.arange(size, device=self.device)
            self._index_range = cached
        return cached[:size]

    def _workspace(self, name, shape, dtype):
        # Only call-local scratch may use this storage. Returned history/query
        # tensors must own their data, so later samples cannot overwrite them.
        size = math.prod(shape)
        cached = getattr(self, name, None)
        if cached is None or cached.numel() < size:
            cached = torch.empty(size, dtype=dtype, device=self.device)
            setattr(self, name, cached)
        return cached[:size].view(shape)

    def _data(self, agents, slots):
        # Recurrent observations are owned only by the history pool. Ordinary
        # successors reuse its interior tokens; gather replay successors only
        # for tails/forks in _histories, not for every learning position here.
        dones = self.dones[agents, slots]
        data = TensorDict({
            "actions": self.actions[agents, slots],
            "next": {"rewards": self.rewards[agents, slots], "dones": dones,
                     "truncations": self.truncations[agents, slots],
                     "effective_n_steps": torch.ones_like(dones)},
        }, batch_size=[agents.numel()], device=self.device)
        if not isinstance(self, RecurrentReplay):
            data["next", "observations"] = self.next_observations[agents, slots]
        return data

    @torch.no_grad()
    def sample(self, learning_positions, beta=None, *, include_actor=True, fixed_shape=False, dense_history=False):
        # The training caller skips when num_ready==0. There is one PER draw,
        # with no post-draw filtering, refill, or change to its probability.
        if dense_history:
            if not fixed_shape or not isinstance(self, RecurrentReplay) or self.timeout_bootstrap != "ppo_proxy":
                raise pufferlib.APIUsageError("Dense history requires fixed recurrent PER with ppo_proxy")
            from .dense_history import sample_dense
            return sample_dense(self, learning_positions, beta)
        sample = self.segments.sample(learning_positions, beta, defer_weight_check=True)
        ids, draws = torch.unique(sample.segment_ids, sorted=True, return_inverse=True)
        agents = ids // self.buffer_size
        starts = self.segments.generations.flatten()[ids]
        lengths = self.segments.segment_lengths.flatten()[ids]
        offsets = self._offsets[:, :self.segments.length]
        slots = (starts[:, None] + offsets).remainder(self.buffer_size)
        mask = (offsets < lengths[:, None]) & self.valid[agents[:, None], slots]
        weights_ok = (torch.isfinite(sample.weights).all() if sample.weights is not None
                      else torch.ones((), dtype=torch.bool, device=self.device))
        weights_ok, positions_ok = torch.stack((weights_ok, mask.any(dim=1).all())).cpu().tolist()
        if not weights_ok:
            raise pufferlib.APIUsageError("PER IS weights overflowed; no automatic clipping is applied")
        if not positions_ok:
            raise pufferlib.APIUsageError("A PER candidate lost its learning positions; collection metadata is inconsistent")
        rows, times = mask.nonzero(as_tuple=True)
        unique_data = self._data(agents[rows], slots[rows, times])
        lookup = self._workspace("_learning_lookup", slots.shape, torch.long).fill_(-1)
        lookup[rows, times] = self._indices(rows.numel())
        draw_rows, draw_times = mask[draws].nonzero(as_tuple=True)
        learning_inverse = lookup[draws[draw_rows], draw_times]
        unique_positions = torch.empty(rows.numel(), dtype=torch.long, device=self.device)
        unique_positions.scatter_reduce_(0, learning_inverse,
                                         self._indices(learning_inverse.numel()),
                                         reduce="amin", include_self=False)
        if isinstance(self, RecurrentReplay):
            burn_in_observations, burn_in_lengths = self._burn_in(agents, starts)
            (current, current_indices, successor, successor_indices, actor_history,
             actor_current_indices, actor_successor_indices) = self._histories(
                unique_data, agents, starts, rows, times, lookup, slots, include_actor=include_actor,
                burn_in_observations=burn_in_observations, burn_in_lengths=burn_in_lengths)
        else:
            unique_data["observations"] = self.observations[agents[rows], slots[rows, times]]
            current = successor = current_indices = successor_indices = None
            actor_history = actor_current_indices = actor_successor_indices = None
        self.last_sampled = learning_positions
        self.last_unique_segments, self.last_unique_positions = ids.numel(), rows.numel()
        # Recurrent PER consumes observations through unique history pools.
        # Expand only per-loss fields, never two draw-sized raw observation arrays.
        # Fixed batches map unique fields straight to fixed slots, avoiding a
        # compact-then-pad intermediate copy of actions/rewards/event fields.
        data = unique_data if fixed_shape else unique_data[learning_inverse]
        self.last_valid_draws = learning_inverse.numel()
        batch = PrioritizedBatch(
            data=data, current_history=current,
            current_indices=None if current_indices is None or fixed_shape else current_indices[learning_inverse],
            successor_history=successor,
            successor_indices=None if successor_indices is None or fixed_shape else successor_indices[learning_inverse],
            sample=sample, position_to_segment=draw_rows, position_in_segment=draw_times,
            learning_inverse=learning_inverse, unique_positions=unique_positions,
            timeout_bootstrap=self.timeout_bootstrap, unique_data=unique_data,
            unique_current_indices=current_indices, unique_successor_indices=successor_indices,
            weights=None if sample.weights is None or fixed_shape else sample.weights[draw_rows],
            actor_history=actor_history, unique_actor_current_indices=actor_current_indices,
            unique_actor_successor_indices=actor_successor_indices)
        if fixed_shape:
            if not isinstance(self, RecurrentReplay):
                raise ValueError("Fixed learning batches require recurrent PER histories")
            return fixed_learning_batch(batch, self.segments.length)
        return batch


    @torch.no_grad()
    def update_priorities(self, batch, errors):
        """Map existing per-loss TD errors to draw rows; never evaluate a model."""
        if (not isinstance(batch, PrioritizedBatch) or errors.shape != (batch.data.batch_size[0],)
                or not errors.is_floating_point() or errors.device != self.device):
            raise pufferlib.APIUsageError("PER feedback requires one floating TD error per valid learning position")
        shape = (batch.sample.segment_ids.numel(), self.segments.length)
        scores = self._workspace("_feedback_scores", shape, torch.float32).zero_()
        mask = self._workspace("_feedback_mask", shape, torch.bool).zero_()
        positions = (batch.position_to_segment, batch.position_in_segment)
        valid = batch.learning_mask
        scores[positions] = (errors.detach().float() if valid is None else
                             torch.where(valid, errors.detach().float(), 0))
        mask[positions] = True if valid is None else valid
        # Duplicate segment draws remain separate until the sampler's new-mass
        # amax reduction. Its session/generation guards run once in update().
        self.segments.update(batch.sample, scores, mask)

    def _ordinary_pool(self, agents, starts, base_rows, base_times,
                       fork_rows, fork_times, slots):
        """Disjoint segment interiors; deduplicate only tails/reset boundaries.

        No final-observation forks enter here. A boundary can alias another
        sampled segment's first raw observation, but its recurrent state may
        still be different; segment_histories retains that distinction.
        """
        length = self.segments.length
        interior = base_times < length
        interior_rows, interior_times = base_rows[interior], base_times[interior]
        values = self.observations[agents[interior_rows],
            (starts[interior_rows] + interior_times).remainder(self.buffer_size)]
        paths = torch.full((agents.numel(), length + 1), -1, dtype=torch.long, device=self.device)
        paths[interior_rows, interior_times] = self._indices(interior_rows.numel())
        tail_rows = base_rows[~interior]
        # CPU worker clocks bound all sampled absolute times, including the
        # latest successor. Scalar keys sort only O(segments) boundaries.
        stride = self.ptr + 1
        roots = agents * stride + starts
        order = roots.argsort()
        boundary_keys = torch.cat((agents[tail_rows] * stride + starts[tail_rows] + length,
                                  agents[fork_rows] * stride + starts[fork_rows] + fork_times + 1))
        if boundary_keys.numel() == 0:
            return values, paths, boundary_keys
        keys, inverse = torch.unique(boundary_keys, sorted=True, return_inverse=True)
        root_positions = torch.searchsorted(roots[order], keys).clamp_max(roots.numel() - 1)
        aliases = roots[order[root_positions]] == keys
        root_tokens = paths[order[root_positions], 0]
        new_ids = (~aliases).long().cumsum(0) - 1 + values.shape[0]
        tokens = torch.where(aliases, root_tokens, new_ids)[inverse]
        first = torch.full_like(keys, boundary_keys.numel())
        first.scatter_reduce_(0, inverse, self._indices(inverse.numel()), reduce="amin", include_self=True)
        needed = first[~aliases]
        # Gather new boundary observations once, not an entire duplicate tail
        # tensor followed by a raw-observation cat/index_select.
        source_rows = torch.cat((tail_rows, fork_rows))[needed]
        source_times = torch.cat((torch.full_like(tail_rows, length - 1), fork_times))[needed]
        boundary_values = self.successor_observations(agents[source_rows], slots[source_rows, source_times])
        observations = torch.cat((values, boundary_values))
        paths[tail_rows, length] = tokens[:tail_rows.numel()]
        return observations, paths, tokens[tail_rows.numel():]

    def _histories(self, data, agents, starts, rows, times, lookup, slots, *, include_actor=True,
                   burn_in_observations=None, burn_in_lengths=None):
        """Build direct BPTT sequences, retaining trees only for genuine target forks.

        PER length equals BPTT, and completed recurrent segments start at a BPTT
        boundary. Ownership invalidation therefore protects the entire prefix.
        Ordinary interior successors alias the next actual collection observation;
        final-observation timeouts have their own token identity and history fork.
        """
        length = self.segments.length
        dones, timeouts = data["next"]["dones"].bool(), data["next"]["truncations"].bool()
        memory_end = self.clock_at("memory_ends", agents[rows], slots[rows, times])
        terminal = dones & ~timeouts
        proxy = timeouts if self.timeout_bootstrap == "ppo_proxy" else torch.zeros_like(timeouts)
        reset = memory_end & ~dones
        final = timeouts & ~proxy
        fork = reset | final
        ordinary = ~dones & ~reset
        required = torch.where(ordinary, times + 2, times + 1)
        base_lengths = torch.zeros(agents.numel(), dtype=torch.long, device=self.device)
        base_lengths.scatter_reduce_(0, rows, required, reduce="amax", include_self=True)
        offsets = self._offsets
        base_rows, base_times = (offsets < base_lengths[:, None]).nonzero(as_tuple=True)
        fork_indices = fork.nonzero().flatten()
        fork_rows, fork_times = rows[fork_indices], times[fork_indices]
        if (self.timeout_bootstrap == "ppo_proxy"
                and (self.ptr + 1) * self.n_env <= torch.iinfo(torch.long).max):
            observations, base_paths, fork_tokens = self._ordinary_pool(
                agents, starts, base_rows, base_times, fork_rows, fork_times, slots)
            fork_lengths = torch.ones_like(fork_times)
            fork_paths = base_paths[fork_rows].clone()
            fork_paths[:, 0] = fork_tokens
            paths = torch.cat((base_paths, fork_paths))
            successor_rows = rows.clone()
            successor_rows[fork] = agents.numel() + self._indices(fork_indices.numel())
            successor_times = torch.where(terminal | proxy, times, times + 1)
            successor_times[reset] = 0
            path_initial_indices = torch.cat((
                torch.arange(agents.numel(), device=self.device),
                torch.full((fork_times.numel(),), -1, dtype=torch.long, device=self.device)))
            result = segment_histories(observations, paths, torch.cat((base_lengths, fork_lengths)),
                rows, times, successor_rows, successor_times, include_actor=include_actor,
                path_initial_indices=path_initial_indices,
                burn_in_observations=burn_in_observations, burn_in_lengths=burn_in_lengths)
            current, _, successor, _, actor, _, _ = result
            self.last_actor_tokens = actor.num_nodes if include_actor else 0
            self.last_actor_observations = actor.observation_indices.numel() if include_actor else 0
            self.last_current_tokens, self.last_successor_tokens = current.num_nodes, successor.num_nodes
            self.last_current_observations = current.observation_indices.numel()
            self.last_successor_observations = successor.observation_indices.numel()
            return result
        tail = base_times == length
        values = torch.empty((base_rows.numel(), self.n_obs), dtype=self.observations.dtype, device=self.device)
        values[~tail] = self.observations[
            agents[base_rows[~tail]], (starts[base_rows[~tail]] + base_times[~tail]).remainder(self.buffer_size)]
        # A needed tail always belongs to a valid ordinary last learning position.
        tail_rows = base_rows[tail]
        values[tail] = self.successor_observations(agents[tail_rows], slots[tail_rows, length - 1])
        base_keys = torch.stack((agents[base_rows], starts[base_rows] + base_times,
                                torch.zeros_like(base_rows)), dim=1)
        fork_keys = torch.stack((agents[rows[fork]], starts[rows[fork]] + times[fork] + 1,
                                final[fork].long()), dim=1)
        # Logical (agent,time,kind) identities deduplicate both shared-prefix
        # observations and reset-root aliases; final B never aliases reset C.
        keys, inverse = torch.unique(torch.cat((base_keys, fork_keys)), dim=0,
                                     sorted=True, return_inverse=True)
        first = torch.empty(keys.shape[0], dtype=torch.long, device=self.device)
        first.scatter_reduce_(0, inverse, torch.arange(inverse.numel(), device=self.device),
                              reduce="amin", include_self=False)
        fork_values = self.successor_observations(agents[fork_rows], slots[fork_rows, fork_times])
        observations = torch.cat((values, fork_values))[first]
        base_paths = torch.full((agents.numel(), length + 1), -1, dtype=torch.long, device=self.device)
        base_paths[base_rows, base_times] = inverse[:base_rows.numel()]
        fork_lengths = torch.where(reset[fork], torch.ones_like(times[fork]), times[fork] + 2)
        fork_paths = base_paths[rows[fork]].clone()
        fork_paths[torch.arange(fork_indices.numel(), device=self.device), fork_lengths - 1] = inverse[base_rows.numel():]
        paths = torch.cat((base_paths, fork_paths))
        successor_rows = rows.clone()
        successor_rows[fork] = agents.numel() + torch.arange(fork_indices.numel(), device=self.device)
        successor_times = torch.where(terminal | proxy, times, times + 1)
        successor_times[reset] = 0
        if self.timeout_bootstrap == "ppo_proxy" or not final.any().item():
            path_initial_indices = torch.cat((
                torch.arange(agents.numel(), device=self.device),
                torch.full((fork_times.numel(),), -1, dtype=torch.long, device=self.device)))
            result = segment_histories(observations, paths, torch.cat((base_lengths, fork_lengths)),
                rows, times, successor_rows, successor_times, include_actor=include_actor,
                path_initial_indices=path_initial_indices,
                burn_in_observations=burn_in_observations, burn_in_lengths=burn_in_lengths)
            current, _, successor, _, actor, _, _ = result
            self.last_actor_tokens = actor.num_nodes if include_actor else 0
            self.last_actor_observations = actor.observation_indices.numel() if include_actor else 0
            self.last_current_tokens, self.last_successor_tokens = current.num_nodes, successor.num_nodes
            self.last_current_observations = current.observation_indices.numel()
            self.last_successor_observations = successor.observation_indices.numel()
            return result
        # True final-observation branches retain the general shared-prefix tree;
        # keep their pre-reset memory and differentiable prefix exactly as before.
        # One tree for the unchanged Actor's current+target features; Q roles
        # prune views of this topology without redoing prefix deduplication.
        path_initial_indices = torch.cat((
            torch.arange(agents.numel(), device=self.device),
            torch.where(reset[fork], torch.full_like(fork_rows, -1), fork_rows)))
        actor_history, actor_indices = observation_history(
            observations, paths, torch.cat((rows, successor_rows)), torch.cat((times, successor_times)),
            build_sequence_plan=False, path_initial_indices=path_initial_indices,
            burn_in_observations=burn_in_observations, burn_in_lengths=burn_in_lengths)
        # Q views pack their own pruned sequences below. The union Actor plan
        # is packed lazily by memory.sequence only on an actual Actor update.
        actor_current_indices, actor_successor_indices = actor_indices.split(rows.numel())
        current, current_indices = history_view(actor_history, actor_current_indices)
        successor, successor_indices = history_view(actor_history, actor_successor_indices)
        self.last_actor_tokens = actor_history.num_nodes
        self.last_actor_observations = actor_history.observation_indices.numel()
        self.last_current_tokens, self.last_successor_tokens = current.num_nodes, successor.num_nodes
        self.last_current_observations = current.observation_indices.numel()
        self.last_successor_observations = successor.observation_indices.numel()
        return (current, current_indices, successor, successor_indices, actor_history,
                actor_current_indices, actor_successor_indices)


class PrioritizedDriveReplay(_PrioritizedSampling, DriveReplay):
    def __init__(self, num_agents, buffer_size, n_obs, n_act, gamma, device, *, alpha, eps, length=32,
                 timeout_bootstrap="ppo_proxy"):
        if type(length) is not int or length <= 0 or buffer_size < length:
            raise pufferlib.APIUsageError("PER capacity must fit one positive-length segment")
        if timeout_bootstrap not in ("ppo_proxy", "final_observation"):
            raise pufferlib.APIUsageError("Unknown PER timeout bootstrap mode")
        super().__init__(num_agents, buffer_size, n_obs, n_act, gamma, device)
        self.timeout_bootstrap = timeout_bootstrap
        self._segments(alpha, eps, length, False)

    @torch.no_grad()
    def extend(self, data, valid, *, cpu_events=None):
        if (data.batch_size != torch.Size([self.n_env]) or valid.shape != (self.n_env,)
                or valid.dtype != torch.bool or valid.device != self.device):
            raise pufferlib.APIUsageError("PER requires a complete stable-ID vector and boolean validity")
        super().extend(data, valid)
        self.segments.record(self.ptr - 1, valid, data["next"]["dones"].bool(), cpu_events=cpu_events)


class PrioritizedRecurrentReplay(_PrioritizedSampling, RecurrentReplay):
    def __init__(self, num_agents, buffer_size, n_obs, n_act, gamma, device, *, alpha, eps,
                 length=32, sequence_length=32, timeout_bootstrap="ppo_proxy", burn_in_steps=8):
        # No extra BPTT prefix outside a PER candidate may be silently required.
        if type(length) is not int or length <= 0 or length != sequence_length or buffer_size < length:
            raise pufferlib.APIUsageError("Recurrent PER currently requires PER length == BPTT and capacity >= length")
        if type(burn_in_steps) is not int or burn_in_steps < 0:
            raise pufferlib.APIUsageError("Burn-in length must be a nonnegative integer")
        super().__init__(num_agents, buffer_size, n_obs, n_act, gamma, device,
                         sequence_length=sequence_length, timeout_bootstrap=timeout_bootstrap,
                         compact_successors=timeout_bootstrap == "ppo_proxy")
        self.burn_in_steps = burn_in_steps
        self._segments(alpha, eps, length, True)

    @torch.no_grad()
    def extend(self, data, valid, *, metadata=None, cpu_events=None):
        super().extend(data, valid, metadata=metadata)
        self.segments.record(self.ptr - 1, valid, data["next"]["dones"].bool(),
                             memory_end=self._previous[2], cpu_events=cpu_events)
