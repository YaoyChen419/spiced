"""SPICED-style episode-continuing memory and zero-state sequence training.

Collection uses shared-weight LSTMCells and explicit per-agent memory. Training
unrolls each sampled segment from zero h/c, as in SPICED LSTMWrapper. No extra
prefix observations or hidden-state warm-up are introduced.
"""
import torch
from torch import nn

from pufferlib.fast_td3 import Actor, Critic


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

    def sequence(self, observations, resets=None, reset_steps=None,
                 final_observations=None, branches=None):
        batch, length = observations.shape[:2]
        embedded = self.encoder(observations.flatten(0, 1)).reshape(batch, length, -1)
        finals = (self.encoder(final_observations.flatten(0, 1)).reshape(batch, length, -1)
                  if final_observations is not None else None)
        return self.unroll(embedded, resets, reset_steps, finals, branches)

    @torch.compiler.disable
    def unroll(self, embedded, resets=None, reset_steps=None, finals=None, branches=None):
        # Read positions outside Dynamo so varying reset locations do not specialize graphs.
        reset_steps = [] if reset_steps is None else reset_steps.tolist()
        if not reset_steps:
            output, _ = self.lstm(embedded)
            return output.float()
        # Keep fused LSTM runs between actual memory resets, rather than stepping every time.
        outputs, state, start = [], None, 0
        for step in reset_steps:
            if step > start:
                output, state = self.lstm(embedded[:, start:step], state)
                outputs.append(output)
            # A timeout's final observation belongs to the old episode. Evaluate it
            # on a branch; carry only the real post-reset observation to later steps.
            if finals is not None:
                branch_state = None if state is None else tuple(value.squeeze(0) for value in state)
                branch_h, _ = self.cell(finals[:, step], branch_state)
            if state is not None:
                keep = (~resets[:, step]).reshape(1, embedded.shape[0], 1)
                state = tuple(value * keep for value in state)
            if finals is not None:
                output, state = self.lstm(embedded[:, step:step+1], state)
                output = torch.where(branches[:, step, None, None], branch_h[:, None], output)
                outputs.append(output)
                start = step + 1
            else:
                start = step
        if start < embedded.shape[1]:
            output, _ = self.lstm(embedded[:, start:], state)
            outputs.append(output)
        return torch.cat(outputs, dim=1).float()


def sequence_features(memory, data, successor=False, encoder=None):
    length = data['_sequence_length']
    states = (data['_successor_states'] if successor else
              data.get('_actor_observations', data['observations']).reshape(-1, length, data['observations'].shape[-1]))
    finals = data.get("_successor_final_states") if successor else None
    if encoder is not None:
        states = encoder(states.flatten(0, 1)).reshape(*states.shape[:2], -1)
        if finals is not None:
            finals = encoder(finals.flatten(0, 1)).reshape(*finals.shape[:2], -1)
    output = memory.sequence(
        states, data.get('_successor_memory_resets') if successor else None,
        data.get('_successor_reset_steps') if successor else None,
        finals,
        data.get('_successor_branches') if successor else None,
    )
    if successor and '_successor_indices' in data:
        indices = data['_successor_indices'].unsqueeze(-1).expand(-1, -1, output.shape[-1])
        return output.gather(1, indices)
    return output[:, 1:] if successor else output


@torch.no_grad()
def replay_successor_history(replay, anchors, with_memory_resets=False):
    """Replay the forward observations needed for n-step targets, from the segment origin."""
    workers = anchors // (replay.capacity * replay.agents)
    agents = anchors % replay.agents
    starts = anchors // replay.agents % replay.capacity
    offsets = torch.arange(replay.length + replay.n_steps - 1, device=anchors.device)
    times = (starts[:, None] + offsets) % replay.capacity
    rows, columns = workers[:, None], agents[:, None]
    available = (replay.latest_slots[workers] - starts) % replay.capacity + 1
    if replay.keep_episode_memory:
        # Use actual observations after auto-reset for continuing history; TD targets
        # at the boundary itself still use the saved pre-reset final observation.
        times = (starts[:, None] + torch.minimum(offsets, available[:, None] - 1)) % replay.capacity
        finals = replay.storage['next_observations'][rows, times, columns]
        next_times = (times + 1) % replay.capacity
        following = replay.storage['observations'][rows, next_times, columns]
        observations = torch.where((offsets + 1 < available[:, None])[..., None], following, finals)
        resets = replay.memory_ends[rows, times, columns]
        branches = (replay.storage['dones'][rows, times, columns].bool()
                    | replay.storage['truncations'][rows, times, columns].bool())
        return (observations, resets, finals, branches) if with_memory_resets else observations
    valid = replay.valid[rows, times, columns] & (offsets < available[:, None])
    ends = replay.storage['dones'][rows, times, columns].bool()
    ends |= replay.storage['truncations'][rows, times, columns].bool()
    continues = valid & ~ends
    prefix = torch.cat((torch.ones_like(continues[:, :1]), continues[:, :-1]), dim=1)
    lengths = (valid & prefix.long().cumprod(dim=1).bool()).sum(dim=1)
    # Repeat the last valid successor after a boundary; selected targets never use that tail.
    times = (starts[:, None] + torch.minimum(offsets, lengths[:, None] - 1)) % replay.capacity
    observations = replay.storage['next_observations'][rows, times, columns]
    if with_memory_resets:
        return observations, replay.memory_ends[rows, times, columns]
    return observations


class RecurrentActor(Actor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hidden_size = self.net[2].out_features
        self.memory = ObservationMemory(self.net, self.hidden_size, self.device)
        del self.net

    def decode(self, features):
        return self.fc_mu(self.fc_head(features))

    def forward(self, observations, state=None):
        h, c = self.memory.step(self.encoder(observations), state)
        return self.decode(h), (h, c)

    def sequence(self, data, successor=False):
        features = sequence_features(self.memory, data, successor, self.encoder)
        return self.decode(features.flatten(0, 1))

    def explore(self, obs, state, dones=None, has_dones=None):
        if dones is not None and has_dones:
            scales = torch.rand_like(self.noise_scales) * (self.std_max - self.std_min) + self.std_min
            self.noise_scales.copy_(torch.where(dones[:, None].bool(), scales, self.noise_scales))
        actions, state = self(obs, state)
        return actions + torch.randn_like(actions) * self.noise_scales, state


class SharedRecurrentActor(RecurrentActor):
    """Shared Drive/LSTM representation with a full, independently trained policy head.

    Critic-only representation gradients follow RSAC-Share (Yang & Nguyen, 2021).
    The recurrent state size remains SPiCED's 256; native FastTD3 head widths stay.
    """
    def __init__(self, *, encoder_kwargs, n_obs, **kwargs):
        from pufferlib.drive_encoder import DriveEncoder

        if encoder_kwargs is None or n_obs != encoder_kwargs['observation_size']:
            raise ValueError("Shared memory requires matching Drive observations")
        Actor.__init__(self, n_obs=256, **kwargs)
        self.encoder_kwargs = encoder_kwargs
        self.encoder = DriveEncoder(**encoder_kwargs).to(self.device)
        self.hidden_size = 256
        self.memory = ObservationMemory(nn.Identity(), self.hidden_size, self.device,
                                        input_size=self.encoder.hidden_size)

    def decode(self, features):
        return self.fc_mu(self.fc_head(self.net(features)))

    def forward(self, observations, state=None):
        with torch.no_grad():
            h, c = self.memory.step(self.encoder(observations), state)
        return self.decode(h), (h, c)

    def policy_parameters(self):
        for module in (self.net, self.fc_head, self.fc_mu):
            yield from module.parameters()

    def sequence(self, data, successor=False):
        with torch.no_grad():
            features = sequence_features(self.memory, data, successor, self.encoder)
        return self.decode(features.flatten(0, 1))


class SharedRecurrentCritic(Critic):
    """Two independent distributional Q heads over one Drive/LSTM backbone.

    Online modules alias the Actor's backbone; targets construct their own copy.
    A single critic optimizer owns both the backbone and Q heads.
    """
    def __init__(self, *, n_obs, encoder_kwargs, encoder=None, memory=None, **kwargs):
        from pufferlib.drive_encoder import DriveEncoder

        if encoder_kwargs is None or n_obs != encoder_kwargs['observation_size']:
            raise ValueError("Shared memory requires matching Drive observations")
        super().__init__(n_obs=256, **kwargs)
        self.encoder = (DriveEncoder(**encoder_kwargs).to(self.device)
                        if encoder is None else encoder)
        self.memory = (ObservationMemory(nn.Identity(), 256, self.device,
                                        input_size=self.encoder.hidden_size)
                       if memory is None else memory)

    def sequence_features(self, data, successor=False):
        return sequence_features(self.memory, data, successor, self.encoder).flatten(0, 1)


class RecurrentCritic(Critic):
    def __init__(self, *args, **kwargs):
        n_obs = kwargs['n_obs']
        encoder_size = kwargs['hidden_dim'] // 2
        # SPiCED uses 256 recurrent units; keep the FastTD3 encoder width.
        size = 256
        kwargs['n_obs'] = size
        super().__init__(*args, **kwargs)
        for q in (self.qnet1, self.qnet2):
            encoder = nn.Sequential(nn.Linear(n_obs, encoder_size, device=self.device), nn.ReLU())
            q.memory = ObservationMemory(encoder, size, self.device, input_size=encoder_size)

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
