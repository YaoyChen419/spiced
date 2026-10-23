"""SPICED-style episode-continuing memory and zero-state sequence training.

Collection uses shared-weight LSTMCells and explicit per-agent memory. Training
unrolls each sampled segment from zero h/c, as in SPICED LSTMWrapper. No extra
prefix observations or hidden-state warm-up are introduced.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence

from pufferlib.fast_td3 import Actor, Critic


class CollectionMemoryWindow:
    """A slot-counted recurrent window, independent of optimizer updates."""
    def __init__(self, interval):
        if type(interval) is not int or interval < 1:
            raise ValueError("rnn_memory_window_agent_steps must be a positive integer")
        self.interval = interval
        self.slots = 0
        self.epoch = 0

    def advance(self, slots):
        self.slots += slots
        if self.slots < self.interval:
            return False
        self.slots %= self.interval
        self.epoch += 1
        return True


class ObservationMemory(nn.Module):
    """SPICED LSTM/LSTMCell weight sharing and zero initial sequence state."""
    def __init__(self, encoder, size, device, input_size=None):
        super().__init__()
        self.encoder = encoder
        self.hidden_size = size
        input_size = size if input_size is None else input_size
        self.lstm = nn.LSTM(input_size, size, batch_first=True, device=device)
        self.cell = nn.LSTMCell(input_size, size, device='meta')
        for name in ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh'):
            setattr(self.cell, name, getattr(self.lstm, name + '_l0'))

    def step(self, observations, state=None):
        return self.cell(self.encoder(observations), state)

    def sequence(self, observations):
        if isinstance(observations, PackedSequence):
            return self.unroll(self.encoder(observations.data), observations).float()
        batch, length = observations.shape[:2]
        embedded = self.encoder(observations.flatten(0, 1)).reshape(batch, length, -1)
        return self.unroll(embedded).float()

    @torch.compiler.disable
    def unroll(self, embedded, packed=None):
        # Like SPiCED LSTMWrapper: one fused sequence call, from zero h/c.
        # Packing/reset topology is prepared once per sampled batch, outside Dynamo.
        inputs = embedded if packed is None else packed._replace(data=embedded)
        output, _ = self.lstm(inputs)
        return output if packed is None else output.data


def sequence_features(memory, data, successor=False):
    length = data['_sequence_length']
    states = (data['_successor_states'] if successor else
              data['observations'].reshape(-1, length, data['observations'].shape[-1]))
    output = memory.sequence(states)
    if successor:
        return output.reshape(-1, output.shape[-1])[data['_successor_indices']]
    return output


@torch.no_grad()
def replay_successor_history(replay, anchors, data, include_current=False,
                             normalizer=None, normalize=None):
    """Reuse sampled raw prefixes; read only the n-step tail from replay.

    Timeouts use the accepted preceding-state proxy. Moment updates retain the
    old current-then-next multiplicities without materializing sampled next obs.
    Return current-output indices too, so delayed Actor updates share one unroll.
    """
    length = replay.length
    steps = data['next']['effective_n_steps'].reshape(-1, length)
    mask = data['mask'].reshape_as(steps).bool()
    ends = (data['next']['dones'] | data['next']['truncations']).reshape_as(steps).bool()
    offsets = torch.arange(length, device=anchors.device)
    indices = (offsets + steps - ends.long()).clamp_min(0)
    indices = torch.where(mask, indices, 0)
    segment_lengths = replay.segment_lengths.flatten()[anchors]
    current_indices = torch.minimum(offsets, segment_lengths[:, None] - 1)
    lengths = indices.amax(dim=1) + 1
    if include_current:
        lengths = torch.maximum(lengths, segment_lengths)
    workers = anchors // (replay.capacity * replay.agents)
    agents = anchors % replay.agents
    starts = anchors // replay.agents % replay.capacity
    available = (replay.latest_slots[workers] - starts) % replay.capacity + 1
    tail_offsets = segment_lengths[:, None] + torch.arange(replay.n_steps, device=anchors.device)
    tail_times = (starts[:, None] + torch.minimum(tail_offsets, available[:, None] - 1)) % replay.capacity
    rows, columns = workers[:, None], agents[:, None]
    tail = replay.storage['observations'][rows, tail_times, columns]
    frontier = replay.latest_next_observations[workers, agents]
    tail = torch.where((tail_offsets < available[:, None])[..., None], tail, frontier[:, None])
    raw_current = data['observations'].reshape(*steps.shape, -1)
    observations = torch.cat((raw_current, raw_current.new_zeros(
        raw_current.shape[0], replay.n_steps, raw_current.shape[-1],
    )), dim=1)
    observations.scatter_(1, tail_offsets[..., None].expand_as(tail), tail)
    if normalizer is not None:
        normalizer.update_masked(raw_current, mask)
        # The old next sample was obs[t + effective_n_steps], including at a
        # timeout (normal reset obs in recurrent collection, no final-obs branch).
        next_weights = observations.new_zeros(observations.shape[:2])
        next_weights.scatter_add_(1, offsets + steps, mask.to(observations.dtype))
        normalizer.update_masked(observations, next_weights)
        observations = normalize(observations.flatten(0, 1), update=False).reshape_as(observations)
        data['observations'] = observations.gather(
            1, current_indices[..., None].expand_as(raw_current),
        ).flatten(0, 1)

    history_offsets = torch.arange(length + replay.n_steps, device=anchors.device)
    previous_times = (starts[:, None] + torch.minimum(
        (history_offsets - 1).clamp_min(0), available[:, None] - 1,
    )) % replay.capacity
    resets = replay.memory_ends[rows, previous_times, columns]
    resets[:, 0] = False
    # One host topology transfer per batch, shared by Actor and target Qs.
    topology = torch.cat((lengths[:, None], resets.long()), dim=1).cpu()
    lengths_cpu = topology[:, 0]
    width = int(lengths_cpu.max())
    resets_cpu = topology[:, 1:width + 1].bool()
    observations = observations[:, :width]
    if bool((lengths_cpu == width).all()) and not bool(resets_cpu.any()):
        row_offsets = torch.arange(observations.shape[0], device=anchors.device)[:, None] * width
        targets = indices + row_offsets
        current = current_indices + row_offsets if include_current else None
        return observations, targets, current

    positions = torch.arange(width)
    starts_cpu = resets_cpu.clone()
    starts_cpu[:, 0] = True
    starts_cpu &= positions < lengths_cpu[:, None]
    fragment_rows, fragment_columns = starts_cpu.nonzero(as_tuple=True)
    flat_starts = fragment_rows * width + fragment_columns
    next_starts = torch.cat((flat_starts[1:], flat_starts.new_tensor([observations.shape[0] * width])))
    fragment_lengths = torch.minimum(next_starts - flat_starts, lengths_cpu[fragment_rows] - fragment_columns)
    order = fragment_lengths.argsort(descending=True)
    source_indices = flat_starts[order, None] + torch.arange(int(fragment_lengths.max()))
    packed = pack_padded_sequence(
        source_indices, fragment_lengths[order], batch_first=True, enforce_sorted=True,
    ).to(device=anchors.device)
    inverse = torch.empty(observations.shape[0] * width, device=anchors.device, dtype=torch.long)
    inverse[packed.data] = torch.arange(packed.data.numel(), device=anchors.device)
    row_offsets = torch.arange(observations.shape[0], device=anchors.device)[:, None] * width
    indices = inverse[row_offsets + indices]
    # Current indices are only consumed on Actor update iterations, when lengths
    # include the complete real prefix; padded positions repeat its last state.
    current = inverse[row_offsets + current_indices] if include_current else None
    return packed._replace(data=observations.flatten(0, 1)[packed.data]), indices, current


class RecurrentActor(Actor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hidden_size = self.net[2].out_features
        self.memory = ObservationMemory(self.net, self.hidden_size, self.device)
        del self.net

    def decode(self, features):
        return self.fc_mu(self.fc_head(features))

    def forward(self, observations, state=None):
        h, c = self.memory.step(observations, state)
        return self.decode(h), (h, c)

    def sequence(self, data, successor=False):
        features = sequence_features(self.memory, data, successor)
        return self.decode(features.flatten(0, 1))

    def replay_actions(self, data, update_actor):
        states = data['_successor_states']
        features = self.memory.sequence(states)
        features = features.reshape(-1, features.shape[-1])
        current = (self.decode(features[data['_actor_current_indices']].flatten(0, 1))
                   if update_actor else None)
        with torch.no_grad():
            successor = self.decode(features.detach()[data['_successor_indices']].flatten(0, 1))
        return current, successor

    def explore(self, obs, state, dones=None, has_dones=None):
        if dones is not None and has_dones:
            scales = torch.rand_like(self.noise_scales) * (self.std_max - self.std_min) + self.std_min
            self.noise_scales.copy_(torch.where(dones[:, None].bool(), scales, self.noise_scales))
        actions, state = self(obs, state)
        return actions + torch.randn_like(actions) * self.noise_scales, state


class RecurrentCritic(Critic):
    def __init__(self, *args, **kwargs):
        n_obs = kwargs['n_obs']
        size = kwargs['hidden_dim'] // 2
        kwargs['n_obs'] = size
        super().__init__(*args, **kwargs)
        for q in (self.qnet1, self.qnet2):
            encoder = nn.Sequential(nn.Linear(n_obs, size, device=self.device), nn.ReLU())
            q.memory = ObservationMemory(encoder, size, self.device)

    def sequence_values(self, data, actions, successor=False):
        first = sequence_features(self.qnet1.memory, data, successor).flatten(0, 1)
        second = sequence_features(self.qnet2.memory, data, successor).flatten(0, 1)
        first = self.qnet1.fc_head(self.qnet1.net(torch.cat((first, actions), dim=-1)))
        second = self.qnet2.fc_head(self.qnet2.net(torch.cat((second, actions), dim=-1)))
        return first, second

    def sequence_projection(self, data, actions, rewards, bootstrap, discount):
        first = sequence_features(self.qnet1.memory, data, successor=True).flatten(0, 1)
        second = sequence_features(self.qnet2.memory, data, successor=True).flatten(0, 1)
        first = self.qnet1.projection(first, actions, rewards, bootstrap, discount, self.q_support, self.device)
        second = self.qnet2.projection(second, actions, rewards, bootstrap, discount, self.q_support, self.device)
        return first, second

    def forward(self, observations, actions):
        raise ValueError('Recurrent critics require sampled sequence history')


def recurrent_action(policy, observations, state, resets=None):
    """Start each eval rollout at zero, then carry state as in original SPiCED.

    Standard evaluators do not pass episode resets. Explicit resets remain available
    to callers that deliberately want a different inference lifecycle.
    """
    if not isinstance(policy, RecurrentActor):
        return policy(observations)
    if 'memory' not in state:
        state['memory'] = (observations.new_zeros(observations.shape[0], policy.hidden_size),
                           observations.new_zeros(observations.shape[0], policy.hidden_size))
    memory = state['memory']
    if resets is not None:
        keep = ~torch.as_tensor(resets, device=observations.device, dtype=torch.bool).reshape(-1, 1)
        memory = tuple(value * keep for value in memory)
    actions, state['memory'] = policy(observations, memory)
    return actions
