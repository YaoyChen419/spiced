"""SPiCED observation-only memory without policy heads or reset heuristics.

The collector owns per-agent state. Sequence training always starts from zero;
window/reset topology and loss masks are supplied by the replay/learner adapter.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence

from pufferlib.drive_encoder import DriveEncoder
from pufferlib.observation_history import ObservationHistory, history_sequence_plan


def build_drive_memory(encoder_config, device, *, hidden_size=None):
    """Build only Drive + memory, preserving the native LSTM encoder initialization."""
    encoder = DriveEncoder(**encoder_config)
    # LSTMWrapper reinitializes the observation representation with gain 1.
    # Restrict this to the new encoder, leaving Gaussian Actor/Q heads untouched.
    for name, parameter in encoder.named_parameters():
        if "bias" in name:
            nn.init.constant_(parameter, 0)
        elif "weight" in name and parameter.ndim >= 2:
            nn.init.orthogonal_(parameter, 1.0)
    return ObservationMemory(encoder.to(device), device, hidden_size=hidden_size)


class ObservationMemory(nn.Module):
    """Shared LSTM/Cell parameters for [B,O] steps and [B,T,O] sequences.

    step() returns (h,c), both [B,H]. sequence() returns [B,T,H] for dense
    inputs or [tokens,H] in PackedSequence.data order for packed inputs.
    ObservationHistory returns [unique_nodes,H]; query indices retain loss order.
    The caller packs only real context, including any required successor tail.
    Encoder AMP follows the caller; recurrent computation/state stay FP32.
    Torch 2.6 otherwise rejects BF16 inputs for the fused cuDNN LSTM path.
    """
    def __init__(self, encoder, device, *, hidden_size=None):
        super().__init__()
        self.encoder = encoder
        self.input_size = encoder.hidden_size
        self.hidden_size = self.input_size if hidden_size is None else hidden_size
        if type(self.hidden_size) is not int or self.hidden_size <= 0:
            raise ValueError("Memory hidden_size must be a positive integer")
        self.lstm = nn.LSTM(self.input_size, self.hidden_size, batch_first=True, device=device)
        # Allocate no unused Cell weights: all four parameters alias the LSTM.
        self.cell = nn.LSTMCell(self.input_size, self.hidden_size, device="meta")
        self.cell.weight_ih = self.lstm.weight_ih_l0
        self.cell.weight_hh = self.lstm.weight_hh_l0
        self.cell.bias_ih = self.lstm.bias_ih_l0
        self.cell.bias_hh = self.lstm.bias_hh_l0

    def step(self, observations, state=None):
        """Use zero state when None; otherwise carry caller state without resets/detach."""
        embedded = self.encoder(observations)
        with torch.autocast(device_type=embedded.device.type, enabled=False):
            state = None if state is None else tuple(value.float() for value in state)
            return self.cell(embedded.float(), state)

    def sequence(self, observations):
        """Unroll histories from zero or a no-gradient state restored from raw context."""
        if isinstance(observations, ObservationHistory):
            initial_states = None
            if observations.burn_in_observations is not None:
                initial_states = self.burn_in(observations.burn_in_observations,
                                              observations.burn_in_lengths)
            embedded = self.encoder(observations.observations[observations.observation_indices])
            plan = observations.sequence_plan
            if plan is None:
                plan = history_sequence_plan(observations.levels, observations.root_initial_indices)
            return self.unroll_history(embedded, plan, initial_states).float()
        if isinstance(observations, PackedSequence):
            return self.unroll(self.encoder(observations.data), observations).float()
        batch, length = observations.shape[:2]
        embedded = self.encoder(observations.flatten(0, 1)).reshape(batch, length, -1)
        return self.unroll(embedded).float()

    @torch.compiler.disable
    def unroll(self, embedded, packed=None):
        # Same primitive as LSTMWrapper; batch_first only changes the layout.
        # Keep the fused recurrent call outside Dynamo, as in the reference branch.
        with torch.autocast(device_type=embedded.device.type, enabled=False):
            embedded = embedded.float()
            inputs = embedded if packed is None else packed._replace(data=embedded)
            output, _ = self.lstm(inputs)
            return output if packed is None else output.data

    @torch.compiler.disable
    @torch.no_grad()
    def burn_in(self, observations, lengths):
        """Restore per-sequence LSTM states without adding gradients to prefixes."""
        batch, width = observations.shape[:2]
        h = torch.zeros((1, batch, self.hidden_size), dtype=torch.float32, device=observations.device)
        c = torch.zeros_like(h)
        active = (lengths > 0).nonzero().flatten()
        if active.numel():
            embedded = self.encoder(observations[active].flatten(0, 1)).reshape(
                active.numel(), width, -1).float()
            packed = pack_padded_sequence(embedded, lengths[active].cpu(), batch_first=True,
                                          enforce_sorted=False)
            with torch.autocast(device_type=embedded.device.type, enabled=False):
                _, (final_h, final_c) = self.lstm(packed)
            h[:, active] = final_h
            c[:, active] = final_c
        return h, c

    @torch.compiler.disable
    def unroll_history(self, embedded, plan, initial_states=None):
        """Fused sequence BPTT; only genuine forks need another packed call.

        Carry final h/c across forks without detaching, so a shared prefix
        receives the sum of its descendants' gradients exactly once.
        """
        with torch.autocast(device_type=embedded.device.type, enabled=False):
            embedded = embedded.float()
            outputs, hidden, cells = [], [], []
            for chunk in plan.chunks:
                if chunk.parents is None:
                    state = None
                    if initial_states is not None and chunk.initial_indices is not None:
                        indices = chunk.initial_indices
                        state = (initial_states[0].new_zeros((1, indices.numel(), self.hidden_size)),
                                 initial_states[1].new_zeros((1, indices.numel(), self.hidden_size)))
                        selected = (indices >= 0).nonzero().flatten()
                        if selected.numel():
                            source = indices[selected]
                            state[0][:, selected] = initial_states[0].index_select(1, source)
                            state[1][:, selected] = initial_states[1].index_select(1, source)
                else:
                    state = (torch.cat(hidden, dim=1).index_select(1, chunk.parents),
                             torch.cat(cells, dim=1).index_select(1, chunk.parents))
                if isinstance(chunk.packed, PackedSequence):
                    inputs = chunk.packed._replace(data=embedded[chunk.packed.data])
                    output, (h, c) = self.lstm(inputs, state)
                    outputs.append(output.data)
                else:
                    output, (h, c) = self.lstm(embedded[chunk.packed], state)
                    outputs.append(output.flatten(0, 1))
                hidden.append(h)
                cells.append(c)
            if plan.restore is None:
                return outputs[0]
            return torch.cat(outputs, dim=0)[plan.restore]
