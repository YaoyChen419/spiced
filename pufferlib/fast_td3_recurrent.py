"""Drive/LSTM networks on the unchanged 6ba3927b one-step replay path.

Collection carries episode memory; replay starts each segment from zero.
See docs/src/fasttd3_lstm.md for comparison with PPO memory initialization.
"""
import torch
from torch import nn

from pufferlib.fast_td3 import Actor, Critic, DistributionalQNetwork
from pufferlib.drive_encoder import DriveEncoder

RECURRENT_ARCHITECTURE = 'drive_shared_q256_6ba_v1'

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
    def __init__(self, encoder, size, device):
        super().__init__()
        self.encoder = encoder
        self.hidden_size = size
        self.lstm = nn.LSTM(size, size, batch_first=True, device=device)
        self.cell = nn.LSTMCell(size, size, device='meta')
        for name in ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh'):
            setattr(self.cell, name, getattr(self.lstm, name + '_l0'))

    def step(self, observations, state=None):
        return self.cell(self.encoder(observations), state)

    def sequence(self, observations):
        batch, length = observations.shape[:2]
        embedded = self.encoder(observations.flatten(0, 1)).reshape(batch, length, -1)
        return self.unroll(embedded)

    @torch.compiler.disable
    def unroll(self, embedded):
        output, _ = self.lstm(embedded)
        return output.float()


def sequence_features(memory, data, successor=False):
    length = data['_sequence_length']
    states = (data['_successor_states'] if successor else
              data['observations'].reshape(-1, length, data['observations'].shape[-1]))
    output = memory.sequence(states)
    return output[:, 1:] if successor else output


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
        current = self.decode(features[:, :-1].flatten(0, 1)) if update_actor else None
        with torch.no_grad():
            successor = self.decode(features[:, 1:].detach().flatten(0, 1))
        return current, successor

    def explore(self, obs, state, dones=None, has_dones=None):
        if dones is not None and has_dones:
            scales = torch.rand_like(self.noise_scales) * (self.std_max - self.std_min) + self.std_min
            self.noise_scales.copy_(torch.where(dones[:, None].bool(), scales, self.noise_scales))
        actions, state = self(obs, state)
        return actions + torch.randn_like(actions) * self.noise_scales, state


class RecurrentQHead(DistributionalQNetwork):
    """Independent action-conditioned head; reuse FastTD3's C51 projection."""
    def __init__(self, n_obs, n_act, hidden_dim, num_atoms, v_min, v_max, device):
        nn.Module.__init__(self)
        self.net = nn.Sequential(
            nn.Linear(n_obs + n_act, hidden_dim, device=device), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim, device=device), nn.ReLU(),
        )
        self.fc_head = nn.Linear(hidden_dim, num_atoms, device=device)
        self.v_min, self.v_max, self.num_atoms = v_min, v_max, num_atoms


class RecurrentCritic(Critic):
    def __init__(self, n_obs, n_act, num_atoms, v_min, v_max, hidden_dim,
                 sim_type, sim_dimension, seq_len, encoder_config, device=None):
        nn.Module.__init__(self)
        if sim_type:
            raise ValueError('PPO-aligned Drive recurrence does not use SimNorm')
        if n_obs != encoder_config['observation_size']:
            raise ValueError('Critic observations must match the Drive encoder')
        self.memory = drive_memory(encoder_config, device)
        head_args = (self.memory.hidden_size, n_act, hidden_dim, num_atoms, v_min, v_max, device)
        self.qnet1 = RecurrentQHead(*head_args)
        self.qnet2 = RecurrentQHead(*head_args)
        self.register_buffer('q_support', torch.linspace(v_min, v_max, num_atoms, device=device))
        self.device = device

    def sequence_values(self, data, actions, successor=False):
        features = sequence_features(self.memory, data, successor).flatten(0, 1)
        return self.qnet1(features, actions), self.qnet2(features, actions)

    def sequence_projection(self, data, actions, rewards, bootstrap, discount):
        features = sequence_features(self.memory, data, successor=True).flatten(0, 1)
        first = self.qnet1.projection(features, actions, rewards, bootstrap, discount, self.q_support, self.device)
        second = self.qnet2.projection(features, actions, rewards, bootstrap, discount, self.q_support, self.device)
        return first, second

    def forward(self, observations, actions):
        raise ValueError('Recurrent critics require sampled sequence history')


def recurrent_action(policy, observations, state, resets=None):
    """The evaluation memory follows episode resets, never replay/BPTT boundaries."""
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
