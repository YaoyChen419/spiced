"""History context around native per-agent one-step replay proposals.

Histories are raw observations. Only selected valid anchors carry losses; packed
context rows never turn into additional learning samples or n-step returns.
"""
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence
from tensordict import TensorDict

import pufferlib
from pufferlib.observation_history import ObservationHistory
from .replay_adapter import DriveReplay


@dataclass
class RecurrentBatch:
    data: TensorDict
    current_history: PackedSequence | ObservationHistory | None
    current_indices: torch.Tensor
    successor_history: PackedSequence | ObservationHistory | None
    successor_indices: torch.Tensor

    def numel(self):
        """Count learning positions, excluding all context-only tokens."""
        return self.data.numel()


class RecurrentReplay(DriveReplay):
    def __init__(self, num_agents, buffer_size, n_obs, n_act, gamma, device, *,
                 sequence_length=32, timeout_bootstrap="ppo_proxy"):
        if type(sequence_length) is not int or sequence_length <= 0:
            raise pufferlib.APIUsageError("Recurrent row length must be a positive integer")
        if timeout_bootstrap not in ("ppo_proxy", "final_observation"):
            raise pufferlib.APIUsageError("Unknown recurrent timeout bootstrap mode")
        super().__init__(num_agents, buffer_size, n_obs, n_act, gamma, device)
        self.device = self.observations.device
        self.sequence_length = sequence_length
        self.timeout_bootstrap = timeout_bootstrap
        # Collection is full-vector: clocks and boundaries are shared across IDs.
        self.collection_steps = torch.full((buffer_size,), -1, dtype=torch.long, device=self.device)
        self.memory_windows = torch.full_like(self.collection_steps, -1)
        self.memory_positions = torch.full_like(self.collection_steps, -1)
        self.memory_ends = torch.zeros(buffer_size, dtype=torch.bool, device=self.device)
        self._previous = None
        self.last_valid_draws = self.last_history_rejected = 0
        self.last_current_tokens = self.last_successor_tokens = 0

    @torch.no_grad()
    def extend(self, data, valid):
        if data.batch_size != torch.Size([self.n_env]) or valid.shape != (self.n_env,) or valid.dtype != torch.bool:
            raise pufferlib.APIUsageError("Recurrent replay requires a complete stable-ID vector and boolean validity")
        fields = ("_collection_step", "_memory_window", "_memory_position", "_memory_end", "_timeout_bootstrap")
        values = []
        for name in fields:
            value = data[name]
            expected_dtype = torch.bool if name == "_memory_end" else torch.long
            if value.shape != (self.n_env,) or value.dtype != expected_dtype:
                raise pufferlib.APIUsageError("Recurrent collection metadata shape/dtype differs")
            values.append(value.long())
        metadata = torch.stack(values, dim=1)
        if not torch.all(metadata == metadata[0]).item():
            raise pufferlib.APIUsageError("Recurrent replay currently requires shared full-vector clocks")
        step, window, position, ends, mode = metadata[0].cpu().tolist()
        if mode != int(self.timeout_bootstrap == "final_observation"):
            raise pufferlib.APIUsageError("Collector and replay timeout bootstrap modes differ")
        expected_window, expected_position = (0, 0) if self._previous is None else (
            self._previous[0] + int(self._previous[2]), 0 if self._previous[2] else self._previous[1] + 1)
        if step != self.ptr or (window, position) != (expected_window, expected_position):
            raise pufferlib.APIUsageError("Recurrent replay clock is discontinuous; reset collection and replay together")
        if ends and (position + 1) % self.sequence_length:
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

    def _pack(self, agents, history_slots, prefix_lengths, output_lengths, *, tail=None, reset=None):
        # Pack integer topology first, gathering only real observation tokens.
        count = agents.numel()
        width = self.sequence_length + 1
        positions = torch.arange(count * width, dtype=torch.long).reshape(count, width)
        topology = pack_padded_sequence(positions, output_lengths.cpu(), batch_first=True,
                                        enforce_sorted=False).to(self.device)
        rows = topology.data // width
        offsets = topology.data % width
        slots = history_slots[rows, offsets.clamp_max(self.sequence_length - 1)]
        observations = self.observations[agents[rows], slots]
        if tail is not None:
            use_tail = offsets >= prefix_lengths[rows]
            if reset is not None:
                use_tail = use_tail | reset[rows]
            observations[use_tail] = tail[rows[use_tail]]
        inverse = torch.empty(count * width, dtype=torch.long, device=self.device)
        inverse[topology.data] = torch.arange(topology.data.numel(), device=self.device)
        selected = inverse[torch.arange(count, device=self.device) * width + output_lengths - 1]
        return topology._replace(data=observations), selected

    @torch.no_grad()
    def sample(self, batch_size):
        if self.ptr == 0:
            raise pufferlib.APIUsageError("Collect transitions before sampling recurrent replay")
        # One native proposal draw. Locations undergo the exact same validity filter.
        data, locations = super().sample(batch_size, return_locations=True)
        self.last_valid_draws = data.numel()
        self.last_history_rejected = 0
        if data.numel() == 0:
            return self._empty(data)
        agents, slots = locations.unbind(1)
        steps = self.collection_steps[slots]
        windows = self.memory_windows[slots]
        positions = self.memory_positions[slots]
        lengths = positions.remainder(self.sequence_length) + 1
        offsets = torch.arange(self.sequence_length, device=self.device)[None, :]
        expected_steps = steps[:, None] - lengths[:, None] + 1 + offsets
        history_slots = expected_steps.remainder(self.buffer_size)
        required = offsets < lengths[:, None]
        complete = ((self.collection_steps[history_slots] == expected_steps)
                    & (self.memory_windows[history_slots] == windows[:, None])
                    & (self.memory_positions[history_slots] == positions[:, None] - lengths[:, None] + 1 + offsets)
                    & (~self.memory_ends[history_slots] | (offsets == lengths[:, None] - 1)))
        complete = (complete | ~required).all(dim=1)
        data = data[complete]
        agents, slots, lengths = agents[complete], slots[complete], lengths[complete]
        history_slots = history_slots[complete]
        self.last_history_rejected = self.last_valid_draws - data.numel()
        if data.numel() == 0:
            return self._empty(data)
        current, current_indices = self._pack(agents, history_slots, lengths, lengths)
        dones = data["next"]["dones"].bool()
        timeouts = data["next"]["truncations"].bool()
        terminal = dones & ~timeouts
        proxy = timeouts if self.timeout_bootstrap == "ppo_proxy" else torch.zeros_like(timeouts)
        # Terminal targets are unused; a safe current prefix avoids invalid successor context.
        same_prefix = terminal | proxy
        # Final-observation timeouts keep old history even at a memory boundary.
        reset = self.memory_ends[slots] & ~dones
        successor_lengths = torch.where(same_prefix, lengths,
                                         torch.where(reset, torch.ones_like(lengths), lengths + 1))
        successor, successor_indices = self._pack(
            agents, history_slots, lengths, successor_lengths,
            tail=data["next"]["observations"], reset=reset)
        self.last_current_tokens = current.data.shape[0]
        self.last_successor_tokens = successor.data.shape[0]
        return RecurrentBatch(data, current, current_indices, successor, successor_indices)
