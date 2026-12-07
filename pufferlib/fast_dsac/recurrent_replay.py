"""History context around native per-agent one-step replay proposals.

Histories are raw observations. Only selected valid anchors carry losses; packed
context rows never turn into additional learning samples or n-step returns.
"""
from dataclasses import dataclass, field

import torch
from torch.nn.utils.rnn import PackedSequence
from tensordict import TensorDict

import pufferlib
from pufferlib.observation_history import ObservationHistory, observation_history, history_view
from .replay_adapter import DriveReplay


@dataclass
class RecurrentBatch:
    data: TensorDict
    current_history: PackedSequence | ObservationHistory | None
    current_indices: torch.Tensor
    successor_history: PackedSequence | ObservationHistory | None
    successor_indices: torch.Tensor
    actor_plan: tuple | None = field(default=None, kw_only=True)

    def numel(self):
        """Count learning positions, excluding all context-only tokens."""
        return self.data.batch_size[0]


class RecurrentReplay(DriveReplay):
    def __init__(self, num_agents, buffer_size, n_obs, n_act, gamma, device, *,
                 sequence_length=32, timeout_bootstrap="ppo_proxy", compact_successors=False):
        if type(sequence_length) is not int or sequence_length <= 0:
            raise pufferlib.APIUsageError("Recurrent row length must be a positive integer")
        if timeout_bootstrap not in ("ppo_proxy", "final_observation"):
            raise pufferlib.APIUsageError("Unknown recurrent timeout bootstrap mode")
        super().__init__(num_agents, buffer_size, n_obs, n_act, gamma, device,
                         compact_successors=compact_successors)
        self.device = self.observations.device
        self.sequence_length = sequence_length
        self.timeout_bootstrap = timeout_bootstrap
        # Worker-local clocks; GPU copies are used only for sampled history queries.
        self.collection_steps = torch.full((buffer_size,), -1, dtype=torch.long, device=self.device)
        self.memory_windows = torch.full_like(self.collection_steps, -1)
        self.memory_positions = torch.full_like(self.collection_steps, -1)
        self.memory_ends = torch.zeros(buffer_size, dtype=torch.bool, device=self.device)
        self._previous = None
        self.last_valid_draws = self.last_history_rejected = 0
        self.last_current_tokens = self.last_successor_tokens = 0

    @torch.no_grad()
    def extend(self, data, valid, *, metadata=None):
        if data.batch_size != torch.Size([self.n_env]) or valid.shape != (self.n_env,) or valid.dtype != torch.bool:
            raise pufferlib.APIUsageError("Recurrent replay requires a complete stable-ID vector and boolean validity")
        if metadata is None:
            # Compatibility for callers using the original tensor-based interface.
            fields = ("_collection_step", "_memory_window", "_memory_position", "_memory_end", "_timeout_bootstrap")
            values = []
            for name in fields:
                value = data[name]
                expected_dtype = torch.bool if name == "_memory_end" else torch.long
                if value.shape != (self.n_env,) or value.dtype != expected_dtype:
                    raise pufferlib.APIUsageError("Recurrent collection metadata shape/dtype differs")
                values.append(value.long())
            values = torch.stack(values, dim=1)
            if not torch.all(values == values[0]).item():
                raise pufferlib.APIUsageError("Recurrent replay requires shared worker clocks")
            step, window, position, ends, mode = values[0].cpu().tolist()
        else:
            if (not isinstance(metadata, tuple) or len(metadata) != 5
                    or any(type(metadata[index]) is not int or metadata[index] < 0 for index in (0, 1, 2))
                    or type(metadata[3]) is not bool or type(metadata[4]) is not int or metadata[4] not in (0, 1)):
                raise pufferlib.APIUsageError("CPU worker metadata requires (step, window, position, end, timeout_mode)")
            step, window, position, ends, mode = metadata
        if mode != int(self.timeout_bootstrap == "final_observation"):
            raise pufferlib.APIUsageError("Collector and replay timeout bootstrap modes differ")
        expected_window, expected_position = ((window if self.is_worker_view else 0), 0) if self._previous is None else (
            self._previous[0] + int(self._previous[2]), 0 if self._previous[2] else self._previous[1] + 1)
        if step != self.ptr or (window, position) != (expected_window, expected_position):
            raise pufferlib.APIUsageError("Recurrent replay clock is discontinuous; reset collection and replay together")
        # A global PPO window can close a lagging worker's partial BPTT row.
        # That worker's final outstanding transition marks the short segment.
        if not self.is_worker_view and ends and (position + 1) % self.sequence_length:
            raise pufferlib.APIUsageError("Memory windows must end after completed BPTT rows")
        slot = self.ptr % self.buffer_size
        super().extend(data, valid)
        self.collection_steps[slot] = step
        self.memory_windows[slot] = window
        self.memory_positions[slot] = position
        self.memory_ends[slot] = bool(ends)
        self._previous = (window, position, bool(ends))

    def _empty(self, data):
        self.last_current_tokens = self.last_successor_tokens = 0
        indices = torch.empty(0, dtype=torch.long, device=self.device)
        return RecurrentBatch(data, None, indices, None, indices)

    def _shared_histories(self, data, agents, slots, history_slots, lengths,
                          successor_lengths, same_prefix):
        count = agents.numel()
        offsets = torch.arange(self.sequence_length, device=self.device)[None, :]
        rows, times = (offsets < lengths[:, None]).nonzero(as_tuple=True)
        keys = torch.stack((agents[rows], self.clock_at("collection_steps", agents[rows], history_slots[rows, times]),
                            torch.zeros_like(rows)), dim=1)
        tail_rows = (~same_prefix).nonzero().flatten()
        final = data["next"]["truncations"][tail_rows].bool()
        tail_keys = torch.stack((agents[tail_rows], self.clock_at("collection_steps", agents[tail_rows], slots[tail_rows]) + 1,
                                final.long()), dim=1)
        # Deduplicate identities before reading the raw replay; final observations
        # remain distinct from the next scene's reset observations.
        unique, inverse = torch.unique(torch.cat((keys, tail_keys)), dim=0,
                                       sorted=True, return_inverse=True)
        first = torch.empty(unique.shape[0], dtype=torch.long, device=self.device)
        first.scatter_reduce_(0, inverse, torch.arange(inverse.numel(), device=self.device),
                              reduce="amin", include_self=False)
        observations = torch.empty((unique.shape[0], self.n_obs),
                                   dtype=self.observations.dtype, device=self.device)
        prefix = first < rows.numel()
        selected = first[prefix]
        observations[prefix] = self.observations[agents[rows[selected]], history_slots[rows[selected], times[selected]]]
        observations[~prefix] = data["next"]["observations"][tail_rows[first[~prefix] - rows.numel()]]
        paths = torch.full((count, self.sequence_length + 1), -1, dtype=torch.long, device=self.device)
        paths[rows, times] = inverse[:rows.numel()]
        successors = paths.clone()
        successors[tail_rows, successor_lengths[tail_rows] - 1] = inverse[rows.numel():]
        queries = torch.arange(count, device=self.device)
        joint, selected = observation_history(
            observations, torch.cat((paths, successors)), torch.cat((queries, count + queries)),
            torch.cat((lengths - 1, successor_lengths - 1)))
        current_ids, successor_ids = selected[:count], selected[count:]
        current, current_indices = history_view(joint, current_ids)
        successor, successor_indices = history_view(joint, successor_ids)
        return current, current_indices, successor, successor_indices, (joint, current_ids, successor_ids)

    @torch.no_grad()
    def sample(self, batch_size):
        if self.ptr == 0:
            raise pufferlib.APIUsageError("Collect transitions before sampling recurrent replay")
        # One native proposal draw. Locations undergo the exact same validity filter.
        data, locations = super().sample(batch_size, return_locations=True)
        self.last_valid_draws = data.batch_size[0]
        self.last_history_rejected = 0
        if data.batch_size[0] == 0:
            return self._empty(data)
        agents, slots = locations.unbind(1)
        steps = self.clock_at("collection_steps", agents, slots)
        windows = self.clock_at("memory_windows", agents, slots)
        positions = self.clock_at("memory_positions", agents, slots)
        lengths = positions.remainder(self.sequence_length) + 1
        offsets = torch.arange(self.sequence_length, device=self.device)[None, :]
        expected_steps = steps[:, None] - lengths[:, None] + 1 + offsets
        history_slots = expected_steps.remainder(self.buffer_size)
        required = offsets < lengths[:, None]
        complete = ((self.clock_at("collection_steps", agents[:, None], history_slots) == expected_steps)
                    & (self.clock_at("memory_windows", agents[:, None], history_slots) == windows[:, None])
                    & (self.clock_at("memory_positions", agents[:, None], history_slots) == positions[:, None] - lengths[:, None] + 1 + offsets)
                    & (~self.clock_at("memory_ends", agents[:, None], history_slots) | (offsets == lengths[:, None] - 1)))
        complete = (complete | ~required).all(dim=1)
        data = data[complete]
        agents, slots, lengths = agents[complete], slots[complete], lengths[complete]
        history_slots = history_slots[complete]
        self.last_history_rejected = self.last_valid_draws - data.batch_size[0]
        if data.batch_size[0] == 0:
            return self._empty(data)
        # Keep only observations after the most recent episode-ending
        # transition. A done row's own observation belongs to the old episode;
        # the following row starts the new one.
        prior = offsets < (lengths[:, None] - 1)
        ended = self.dones[agents[:, None], history_slots] & prior
        positions_in_history = offsets.expand_as(history_slots)
        last_end = torch.where(ended, positions_in_history, -1).amax(dim=1)
        starts = last_end + 1
        history_slots = history_slots.gather(
            1, (starts[:, None] + offsets).clamp_max(self.sequence_length - 1))
        lengths = lengths - starts
        dones = data["next"]["dones"].bool()
        timeouts = data["next"]["truncations"].bool()
        terminal = dones & ~timeouts
        proxy = timeouts if self.timeout_bootstrap == "ppo_proxy" else torch.zeros_like(timeouts)
        # Terminal targets are unused; a safe current prefix avoids invalid successor context.
        same_prefix = terminal | proxy
        # Final-observation timeouts keep old history even at a memory boundary.
        reset = self.clock_at("memory_ends", agents, slots) & ~dones
        successor_lengths = torch.where(same_prefix, lengths,
                                         torch.where(reset, torch.ones_like(lengths), lengths + 1))
        current, current_indices, successor, successor_indices, actor_plan = self._shared_histories(
            data, agents, slots, history_slots, lengths, successor_lengths, same_prefix)
        self.last_current_tokens = current.num_nodes
        self.last_successor_tokens = successor.num_nodes
        return RecurrentBatch(data, current, current_indices, successor, successor_indices, actor_plan=actor_plan)
