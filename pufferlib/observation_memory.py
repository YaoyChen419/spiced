"""SPiCED observation-only memory without policy heads or reset heuristics.

The collector owns per-agent state. Sequence training always starts from zero;
window/reset topology and loss masks are supplied by the replay/learner adapter.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import PackedSequence

from pufferlib.drive_encoder import DriveEncoder
from pufferlib.observation_history import ObservationHistory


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
        return self.cell(self.encoder(observations), state)

    def sequence(self, observations):
        """Unroll raw observation histories from zero; never encode padded packed rows."""
        if isinstance(observations, ObservationHistory):
            embedded = self.encoder(observations.observations[observations.observation_indices])
            return self.unroll_history(embedded, observations.levels).float()
        if isinstance(observations, PackedSequence):
            return self.unroll(self.encoder(observations.data), observations).float()
        batch, length = observations.shape[:2]
        embedded = self.encoder(observations.flatten(0, 1)).reshape(batch, length, -1)
        return self.unroll(embedded).float()

    @torch.compiler.disable
    def unroll(self, embedded, packed=None):
        # Same primitive as LSTMWrapper; batch_first only changes the layout.
        # Keep the fused recurrent call outside Dynamo, as in the reference branch.
        inputs = embedded if packed is None else packed._replace(data=embedded)
        output, _ = self.lstm(inputs)
        return output if packed is None else output.data

    @torch.compiler.disable
    def unroll_history(self, embedded, levels):
        """Shared-prefix BPTT using the original LSTM-bound Cell parameters."""
        outputs = []
        h = c = None
        for level in levels:
            state = None if h is None else (h[level.parents], c[level.parents])
            h, c = self.cell(embedded[level.tokens], state)
            outputs.append(h)
        return torch.cat(outputs, dim=0)
