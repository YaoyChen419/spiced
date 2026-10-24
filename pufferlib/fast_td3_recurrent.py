"""Drive/LSTM networks on the unchanged 6ba3927b one-step replay path.

Collection resets at PPO rollout windows; training fragments start from zero.
See docs/src/fasttd3_lstm.md for comparison with PPO memory initialization.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence

from pufferlib.fast_td3 import Actor, Critic, DistributionalQNetwork
from pufferlib.drive_encoder import DriveEncoder

RECURRENT_ARCHITECTURE = 'drive_independent_q256_ppo_memory_v5'

def drive_memory(encoder_config, device):
    encoder = DriveEncoder(**encoder_config)
    # Match LSTMWrapper's effective encoder initialization: gain 1 for matrix
    # weights, zero biases, and the original LayerNorm scales left intact.
    for name, param in encoder.named_parameters():
        if 'bias' in name:
            nn.init.constant_(param, 0)
        elif 'weight' in name and param.ndim >= 2:
            nn.init.orthogonal_(param, 1.0)
    return ObservationMemory(encoder.to(device), encoder.hidden_size, device)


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
    if successor:
        output = memory.sequence(data['_successor_states'])
        return output.reshape(-1, output.shape[-1])[data['_successor_indices']]
    if '_current_states' in data:
        output = memory.sequence(data['_current_states'])
        return output[data['_current_indices']]
    return memory.sequence(data['observations'].reshape(-1, length, data['observations'].shape[-1]))


def replay_successor_history(replay, anchors, data, include_current=False):
    """Reuse sampled raw prefixes; read only the one-step tail from replay.

    Timeouts use the accepted preceding-state proxy. Drive consumes raw,
    environment-scaled observations, including integer road categories.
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
    tail_offsets = segment_lengths[:, None] + torch.arange(1, device=anchors.device)
    tail_times = (starts[:, None] + torch.minimum(tail_offsets, available[:, None] - 1)) % replay.capacity
    rows, columns = workers[:, None], agents[:, None]
    tail = replay.storage['observations'][rows, tail_times, columns]
    frontier = replay.latest_next_observations[workers, agents]
    tail = torch.where((tail_offsets < available[:, None])[..., None], tail, frontier[:, None])
    raw_current = data['observations'].reshape(*steps.shape, -1)
    observations = torch.cat((raw_current, raw_current.new_zeros(
        raw_current.shape[0], 1, raw_current.shape[-1],
    )), dim=1)
    observations.scatter_(1, tail_offsets[..., None].expand_as(tail), tail)
    # record/end_memory ensure a fragment cannot contain an internal window reset.
    # Only its successor tail may reset: read one marker, not all T+1 markers.
    end_times = (starts + segment_lengths - 1) % replay.capacity
    window_ends = replay.memory_ends[workers, end_times, agents]
    topology = torch.stack((lengths, segment_lengths, window_ends.long()), dim=1).cpu()
    # Pack short current fragments too; do not encode/unroll padded observations.
    current_lengths = topology[:, 1]
    if not bool((current_lengths == length).all()):
        current_positions = torch.arange(raw_current.shape[0] * length).reshape(-1, length)
        current_packed = pack_padded_sequence(
            current_positions, current_lengths, batch_first=True, enforce_sorted=False,
        ).to(device=anchors.device)
        inverse_current = torch.empty(raw_current.shape[0] * length, device=anchors.device, dtype=torch.long)
        inverse_current[current_packed.data] = torch.arange(current_packed.data.numel(), device=anchors.device)
        current_offsets = torch.arange(raw_current.shape[0], device=anchors.device)[:, None] * length
        data['_current_states'] = current_packed._replace(data=data['observations'][current_packed.data])
        data['_current_indices'] = inverse_current[current_offsets + current_indices]
    lengths_cpu = topology[:, 0]
    width = int(lengths_cpu.max())
    resets_cpu = torch.zeros(raw_current.shape[0], width, dtype=torch.bool)
    tail_resets = topology[:, 2].bool() & (current_lengths < width)
    reset_rows = tail_resets.nonzero().flatten()
    resets_cpu[reset_rows, current_lengths[reset_rows]] = True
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
    def __init__(self, n_obs, n_act, num_envs, init_scale, hidden_dim,
                 std_min, std_max, sim_type, sim_dimension, seq_len,
                 encoder_config, device=None):
        nn.Module.__init__(self)
        if sim_type:
            raise ValueError('PPO-aligned Drive recurrence does not use SimNorm')
        if n_obs != encoder_config['observation_size'] or hidden_dim != encoder_config['hidden_size']:
            raise ValueError('Actor dimensions must match the Drive encoder and LSTM')
        self.device = device
        self.n_act = n_act
        self.hidden_size = hidden_dim
        self.memory = drive_memory(encoder_config, device)
        self.fc_mu = nn.Sequential(nn.Linear(hidden_dim, n_act, device=device), nn.Tanh())
        nn.init.normal_(self.fc_mu[0].weight, 0.0, init_scale)
        nn.init.constant_(self.fc_mu[0].bias, 0.0)
        self.register_buffer('noise_scales', torch.rand(num_envs, 1, device=device) * (std_max - std_min) + std_min)
        self.register_buffer('std_min', torch.as_tensor(std_min, device=device))
        self.register_buffer('std_max', torch.as_tensor(std_max, device=device))
        self.n_envs = num_envs

    def decode(self, features):
        return self.fc_mu(features)

    def forward(self, observations, state=None):
        h, c = self.memory.step(observations, state)
        return self.decode(h), (h, c)

    def sequence(self, data, successor=False):
        features = sequence_features(self.memory, data, successor)
        return self.decode(features.flatten(0, 1))

    def replay_actions(self, data, update_actor):
        features = self.memory.sequence(data['_successor_states'])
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
    def __init__(self, n_obs, n_act, num_atoms, v_min, v_max, hidden_dim,
                 sim_type, sim_dimension, seq_len, encoder_config, device=None):
        nn.Module.__init__(self)
        if sim_type:
            raise ValueError('PPO-aligned Drive recurrence does not use SimNorm')
        if n_obs != encoder_config['observation_size']:
            raise ValueError('Critic observations must match the Drive encoder')
        head_args = dict(n_obs=encoder_config['hidden_size'], n_act=n_act, hidden_dim=hidden_dim,
                         num_atoms=num_atoms, v_min=v_min, v_max=v_max, device=device,
                         sim_type=sim_type, sim_dimension=sim_dimension, seq_len=seq_len)
        self.qnet1 = DistributionalQNetwork(**head_args)
        self.qnet2 = DistributionalQNetwork(**head_args)
        for q in (self.qnet1, self.qnet2):
            q.memory = drive_memory(encoder_config, device)
        self.register_buffer('q_support', torch.linspace(v_min, v_max, num_atoms, device=device))
        self.device = device

    def sequence_values(self, data, actions, successor=False):
        first = sequence_features(self.qnet1.memory, data, successor).flatten(0, 1)
        second = sequence_features(self.qnet2.memory, data, successor).flatten(0, 1)
        return self.qnet1(first, actions), self.qnet2(second, actions)

    def sequence_projection(self, data, actions, rewards, bootstrap, discount):
        first = sequence_features(self.qnet1.memory, data, successor=True).flatten(0, 1)
        second = sequence_features(self.qnet2.memory, data, successor=True).flatten(0, 1)
        projection = self.qnet1.projection_indices(rewards, bootstrap, discount, self.q_support)
        first = self.qnet1.projection(first, actions, rewards, bootstrap, discount, self.q_support, self.device, projection)
        second = self.qnet2.projection(second, actions, rewards, bootstrap, discount, self.q_support, self.device, projection)
        return first, second

    def forward(self, observations, actions):
        raise ValueError('Recurrent critics require sampled sequence history')


def recurrent_action(policy, observations, state):
    """Like PPO evaluation: start at zero, then carry memory across episode flags."""
    if not isinstance(policy, RecurrentActor):
        return policy(observations)
    if 'memory' not in state:
        state['memory'] = (observations.new_zeros(observations.shape[0], policy.hidden_size),
                           observations.new_zeros(observations.shape[0], policy.hidden_size))
    memory = state['memory']
    actions, state['memory'] = policy(observations, memory)
    return actions
