"""Recurrent FastTD3 interfaces.

SPiCED models.LSTMWrapper supplies the shared LSTM/LSTMCell pattern. Sequence
alignment and separate actor/critic histories follow twni2016/pomdp-baselines
(ICML 2022); bounded no-gradient burn-in follows R2D2 (ICLR 2019).
The memory input is observation-only, as in SPiCED, not its PPO update rule.
"""
import torch
from torch import nn

from pufferlib.fast_td3 import Actor, Critic
from pufferlib.fast_td3_utils import SimpleReplayBuffer


class ObservationMemory(nn.Module):
    def __init__(self, encoder, input_size, hidden_size, device):
        super().__init__()
        self.encoder = encoder
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, device=device)
        # Reuse exactly the sequence kernel's parameters for one-step inference.
        # All four parameters are replaced below; avoid allocating discarded weights.
        self.cell = nn.LSTMCell(input_size, hidden_size, device="meta")
        for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            setattr(self.cell, name, getattr(self.lstm, name + "_l0"))
        for name, parameter in self.lstm.named_parameters():
            if "bias" in name:
                nn.init.zeros_(parameter)
            else:
                nn.init.orthogonal_(parameter)

    def step(self, observations, state):
        return self.cell(self.encoder(observations), state)

    @torch.no_grad()
    def burn(self, observations, mask):
        batch, length = observations.shape[:2]
        h = observations.new_zeros(batch, self.hidden_size)
        c = torch.zeros_like(h)
        embedded = self.encoder(observations.flatten(0, 1)).reshape(batch, length, -1)
        # Left padding must not advance memory, including learned LSTM biases.
        for t in range(length):
            h, c = self.cell(embedded[:, t], (h, c))
            h = h * mask[:, t, None]
            c = c * mask[:, t, None]
        return h, c

    def sequence(self, burn, burn_mask, observations, initial_state=None):
        h, c = self.burn(burn, burn_mask) if initial_state is None else initial_state
        batch = observations.shape[0]
        embedded = self.encoder(observations.flatten(0, 1)).reshape(batch, observations.shape[1], -1)
        return self.unroll(embedded, h, c)

    @torch.compiler.disable
    def unroll(self, embedded, h, c):
        # Let cuDNN own the fused sequence forward/backward; compile surrounding MLPs.
        output, _ = self.lstm(embedded, (h.unsqueeze(0).contiguous(), c.unsqueeze(0).contiguous()))
        return output


class RecurrentActor(Actor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        size = self.net[2].out_features
        self.hidden_size = size
        self.memory = ObservationMemory(self.net, size, size, self.device)
        # The observation encoder is owned once, by memory.
        del self.net

    def decode(self, features):
        return self.fc_mu(self.fc_head(features))

    def sequence(self, data, successor=False):
        states = data["states"] if successor else data["states"][:, :-1]
        features = self.memory.sequence(
            data["burn"], data["burn_mask"], states, data.get("actor_state")
        )
        return self.decode(features[:, 1:] if successor else features)

    def forward(self, observations, state=None):
        if state is None:
            raise ValueError("Recurrent FastTD3 inference requires explicit per-agent memory")
        h, c = self.memory.step(observations, state)
        return self.decode(h), (h, c)

    def explore(self, obs, state, dones=None, has_dones=None):
        if dones is not None and has_dones:
            scales = torch.rand_like(self.noise_scales) * (self.std_max - self.std_min) + self.std_min
            self.noise_scales.copy_(torch.where(dones[:, None].bool(), scales, self.noise_scales))
        actions, state = self(obs, state)
        return actions + torch.randn_like(actions) * self.noise_scales, state


class RecurrentCritic(Critic):
    def __init__(self, *args, memory_size, **kwargs):
        n_obs = kwargs["n_obs"]
        kwargs["n_obs"] = memory_size
        super().__init__(*args, **kwargs)
        # Each Q has its own observation memory. Candidate actions enter only the Q head.
        for q in (self.qnet1, self.qnet2):
            encoder = nn.Sequential(nn.Linear(n_obs, memory_size, device=self.device), nn.ReLU())
            q.memory = ObservationMemory(encoder, memory_size, memory_size, self.device)

    def sequence(self, data, successor=False):
        states = data["states"] if successor else data["states"][:, :-1]
        # Both encoders consume the same observations; materialize a strided slice once.
        states = states.contiguous()
        return tuple(q.memory.sequence(data["burn"], data["burn_mask"], states)
                     for q in (self.qnet1, self.qnet2))

    def values(self, features, actions):
        # Concatenation produces contiguous input without first copying each feature slice.
        return tuple(q.fc_head(q.net(torch.cat((feature, actions), dim=-1).flatten(0, 1)))
                     for q, feature in zip((self.qnet1, self.qnet2), features))

    def project(self, logits, rewards, bootstrap, discount):
        return tuple(q.project_logits(value, rewards, bootstrap, discount, self.q_support, self.device)
                     for q, value in zip((self.qnet1, self.qnet2), logits))

    def forward(self, obs, actions):
        raise ValueError("Recurrent critics require sequence history, not independent observations")


class SequenceReplayBuffer(SimpleReplayBuffer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Done flags originate on CPU; no device-to-host copy is needed to find boundaries.
        self.ends = torch.zeros_like(self.valid)

    @torch.no_grad()
    def extend(self, data, valid=None, *, ends):
        self.ends[:, self.ptr % self.buffer_size] = ends
        super().extend(data, valid=valid)

    @torch.no_grad()
    def sample_sequences(self, count, burn_in, length, out):
        oldest = max(0, self.ptr - self.buffer_size)
        agents = torch.randint(self.n_env, (count,))
        starts = torch.randint(oldest, self.ptr, (count,))
        keep = self.valid[agents, starts % self.buffer_size]
        agents, starts = agents[keep], starts[keep]
        batch = agents.numel()
        if not batch:
            return 0, None
        burn_times = starts[:, None] + torch.arange(-burn_in, 0)
        burn_slots = burn_times % self.buffer_size
        burn_mask = (burn_times >= oldest) & self.valid[agents[:, None], burn_slots]
        burn_mask &= ~self.ends[agents[:, None], burn_slots]
        # Keep only the uninterrupted suffix preceding the learning start.
        burn_mask = burn_mask.flip(1).long().cumprod(1).bool().flip(1)
        times = starts[:, None] + torch.arange(length)
        slots = times % self.buffer_size
        mask = (times < self.ptr) & self.valid[agents[:, None], slots]
        mask[:, 1:] &= ~self.ends[agents[:, None], slots[:, :-1]]
        mask = mask.long().cumprod(1).bool()
        # Existing time-major storage supports one gather per field into reused outputs.
        device = self.observations.device
        burn_indices = (burn_slots * self.n_env + agents[:, None]).flatten().to(device)
        indices = (slots * self.n_env + agents[:, None]).flatten().to(device)
        first = (starts % self.buffer_size * self.n_env + agents).to(device)
        torch.index_select(self.observations.transpose(0, 1).flatten(0, 1), 0, burn_indices,
                           out=out["burn"][:batch].view(-1, self.n_obs))
        torch.index_select(self.observations.transpose(0, 1).flatten(0, 1), 0, first,
                           out=out["initial"][:batch])
        for name, storage in (("successors", self.next_observations), ("actions", self.actions),
                              ("rewards", self.rewards), ("dones", self.dones),
                              ("truncations", self.truncations)):
            target = out[name][:batch]
            torch.index_select(storage.transpose(0, 1).flatten(0, 1), 0, indices,
                               out=target.view(-1, *target.shape[2:]))
        out["burn_mask"][:batch].copy_(burn_mask)
        out["mask"][:batch].copy_(mask)
        return batch, mask


def allocate_sequence_batch(count, burn_in, length, n_obs, n_act, device):
    return {
        "burn": torch.empty(count, burn_in, n_obs, device=device),
        "initial": torch.empty(count, n_obs, device=device),
        "successors": torch.empty(count, length, n_obs, device=device),
        "states": torch.empty(count, length + 1, n_obs, device=device),
        "actions": torch.empty(count, length, n_act, device=device),
        "rewards": torch.empty(count, length, device=device),
        "dones": torch.empty(count, length, device=device, dtype=torch.long),
        "truncations": torch.empty(count, length, device=device, dtype=torch.long),
        "burn_mask": torch.empty(count, burn_in, device=device, dtype=torch.bool),
        "mask": torch.empty(count, length, device=device, dtype=torch.bool),
    }


def recurrent_targets(actor, critic, data, gamma, policy_noise, noise_clip, disable_bootstrap):
    # One T+1 history supplies both h_t and h_{t+1}; never reset before a terminal next_obs.
    next_actions = actor.sequence(data, successor=True)
    noise = (torch.randn_like(next_actions) * policy_noise).clamp(-noise_clip, noise_clip)
    next_actions = (next_actions + noise).clamp(-1, 1)
    features = tuple(feature[:, 1:] for feature in critic.sequence(data, successor=True))
    logits = critic.values(features, next_actions)
    dones = data["dones"].flatten().bool()
    truncations = data["truncations"].flatten().bool()
    bootstrap = ~dones if disable_bootstrap else truncations | ~dones
    discount = torch.full_like(data["rewards"].flatten(), gamma)
    return critic.project(logits, data["rewards"].flatten(), bootstrap.float(), discount)


def recurrent_action(policy, observations, state, resets=None):
    """Deterministic evaluation with explicit memory; feed-forward policies stay unchanged."""
    if not isinstance(policy, RecurrentActor):
        return policy(observations)
    if "memory" not in state:
        state["memory"] = (observations.new_zeros(observations.shape[0], policy.hidden_size),
                           observations.new_zeros(observations.shape[0], policy.hidden_size))
    memory = state["memory"]
    if resets is not None:
        keep = ~torch.as_tensor(resets, device=observations.device, dtype=torch.bool).reshape(-1, 1)
        memory = tuple(value * keep for value in memory)
    action, state["memory"] = policy(observations, memory)
    return action


@torch.no_grad()
def sample_sequence_batch(buffers, out, burn_in, length, normalizer, normalize, normalize_reward):
    count = out["actions"].shape[0]
    quota, remainder = divmod(count, len(buffers))
    offset = 0
    masks = []
    for worker, buffer in enumerate(buffers):
        size, validity = buffer.sample_sequences(
            quota + (worker < remainder), burn_in, length,
            {name: value[offset:] for name, value in out.items()},
        )
        if size:
            masks.append(validity)
            offset += size
    if not offset:
        return None
    data = {name: value[:offset] for name, value in out.items()}
    data["states"][:, 0].copy_(data["initial"])
    data["states"][:, 1:].copy_(data["successors"])
    # Update replay statistics from valid current/next learning observations only,
    # as on ft. Padding and extra burn-in frames must not pollute the statistics.
    if not isinstance(normalizer, nn.Identity):
        mask = torch.cat(masks).flatten()
        positions = mask.nonzero(as_tuple=True)[0]
        state_positions = positions // length * (length + 1) + positions % length
        device = data["states"].device
        normalizer.update(data["states"].flatten(0, 1).index_select(0, state_positions.to(device)))
        normalizer.update(data["successors"].flatten(0, 1).index_select(0, positions.to(device)))
        data["states"].copy_(normalize(data["states"].flatten(0, 1), update=False).view_as(data["states"]))
        data["burn"].copy_(normalize(data["burn"].flatten(0, 1), update=False).view_as(data["burn"]))
    data["raw_rewards"] = data["rewards"]
    data["rewards"] = normalize_reward(data["rewards"])
    return data
