"""Recurrent FastTD3 interfaces.

SPiCED models.LSTMWrapper supplies the shared LSTM/LSTMCell pattern. Sequence
training starts from zero memory as in SPiCED. Replay publishes completed segments;
each actor/critic uses its own recurrent parameters.
The memory input is observation-only, as in SPiCED, not its PPO update rule.
"""
import torch
from torch import nn

from pufferlib.fast_td3 import Actor, Critic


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

    def step(self, observations, state=None):
        return self.cell(self.encoder(observations), state)

    def sequence(self, observations):
        batch, length = observations.shape[:2]
        embedded = self.encoder(observations.flatten(0, 1)).reshape(batch, length, -1)
        return self.unroll(embedded)

    @torch.compiler.disable
    def unroll(self, embedded):
        # Let cuDNN own the fused sequence forward/backward; compile surrounding MLPs.
        output, _ = self.lstm(embedded)
        return output


class RecurrentActor(Actor):
    def __init__(self, *args, memory_horizon=32, **kwargs):
        super().__init__(*args, **kwargs)
        self.memory_horizon = memory_horizon
        size = self.net[2].out_features
        self.hidden_size = size
        self.memory = ObservationMemory(self.net, size, size, self.device)
        # The observation encoder is owned once, by memory.
        del self.net

    def decode(self, features):
        return self.fc_mu(self.fc_head(features))

    def sequence(self, data, successor=False):
        states = data["states"] if successor else data["states"][:, :-1]
        features = self.memory.sequence(states)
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
        # Native LSTM calls break the graph; keep their results in explicit locals.
        first = self.qnet1.memory.sequence(states)
        second = self.qnet2.memory.sequence(states)
        return first, second

    def values(self, features, actions):
        # Concatenation produces contiguous input without first copying each feature slice.
        return tuple(q.fc_head(q.net(torch.cat((feature, actions), dim=-1).flatten(0, 1)))
                     for q, feature in zip((self.qnet1, self.qnet2), features))

    def project(self, logits, rewards, bootstrap, discount):
        first = self.qnet1.project_logits(
            logits[0], rewards, bootstrap, discount, self.q_support, self.device
        )
        second = self.qnet2.project_logits(
            logits[1], rewards, bootstrap, discount, self.q_support, self.device
        )
        return first, second

    def forward(self, obs, actions):
        raise ValueError("Recurrent critics require sequence history, not independent observations")


class SequenceReplay:
    """Publish non-overlapping completed per-agent segments; optionally prioritize them."""
    def __init__(self, workers, agents, capacity, n_obs, n_act, device, alpha, eps, length):
        shape = (workers, capacity, agents)
        self.storage = {
            name: torch.zeros((*shape, *features), device=device, dtype=dtype)
            for name, features, dtype in (
                ("observations", (n_obs,), torch.float), ("actions", (n_act,), torch.float),
                ("rewards", (), torch.float), ("dones", (), torch.long),
                ("truncations", (), torch.long), ("next_observations", (n_obs,), torch.float),
            )
        }
        self.mass = torch.zeros(shape, device=device)
        self.segment_lengths = torch.zeros(shape, device=device, dtype=torch.long)
        # Environment validity/boundaries already reside on CPU. Never copy sampled GPU indices back.
        self.ready = torch.zeros(shape, dtype=torch.bool)
        self.starts = torch.zeros(workers, agents, dtype=torch.long)
        self.lengths = torch.zeros_like(self.starts)
        self.valid_count = 0
        self.max_mass = torch.ones((), device=device)
        self.cumulative = (torch.empty(self.mass.numel(), device=device, dtype=torch.float64)
                           if alpha > 0 else None)
        self.agents, self.capacity, self.length = agents, capacity, length
        self.alpha, self.eps = alpha, eps
        self.learn_offsets = torch.arange(length, device=device)

    def _finish(self, worker, selected):
        agents = selected.nonzero().flatten()
        if not agents.numel():
            return
        slots = self.starts[worker, agents]
        self.ready[worker, slots, agents] = True
        self.valid_count += agents.numel()
        device_agents = agents.to(self.mass.device)
        device_slots = slots.to(self.mass.device)
        self.segment_lengths[worker, device_slots, device_agents] = self.lengths[worker, agents].to(self.mass.device)
        self.mass[worker, device_slots, device_agents] = self.max_mass
        self.lengths[worker, agents] = 0

    @torch.no_grad()
    def record(self, worker, ptr, valid, ends):
        slot = (ptr - 1) % self.capacity
        self._finish(worker, ~valid & (self.lengths[worker] > 0))
        self.valid_count -= int(self.ready[worker, slot].sum())
        self.ready[worker, slot].zero_()
        self.mass[worker, slot].zero_()
        self.segment_lengths[worker, slot].zero_()
        new = valid & (self.lengths[worker] == 0)
        self.starts[worker, new] = slot
        self.lengths[worker] += valid.long()
        self._finish(worker, valid & (ends | (self.lengths[worker] == self.length)))

    @torch.no_grad()
    def sample(self, out, beta):
        if not self.valid_count:
            return None
        count = out["actions"].shape[0]
        mass = self.mass.flatten()
        if self.alpha > 0:
            torch.cumsum(mass, 0, dtype=torch.float64, out=self.cumulative)
            total = self.cumulative[-1]
            draws = torch.rand(count, device=mass.device, dtype=torch.float64) * total
            draws.clamp_(max=torch.nextafter(total, torch.zeros_like(total)))
            anchors = torch.searchsorted(self.cumulative, draws, right=True)
        else:
            candidates = self.ready.flatten().nonzero().flatten()
            anchors = candidates[torch.randint(candidates.numel(), (count,))].to(mass.device)
        workers = anchors // (self.capacity * self.agents)
        agents = anchors % self.agents
        slots = anchors // self.agents % self.capacity
        lengths = self.segment_lengths.flatten()[anchors, None]
        times = slots[:, None] + torch.minimum(self.learn_offsets, lengths - 1)
        indices = (workers * self.capacity * self.agents + agents)[:, None] + times.remainder(self.capacity) * self.agents
        mask = self.learn_offsets < lengths
        observations = self.storage["observations"].flatten(0, 2)
        torch.index_select(observations, 0, anchors, out=out["initial"])
        for name, storage_name in (("successors", "next_observations"), ("actions", "actions"),
                                   ("rewards", "rewards"), ("dones", "dones"),
                                   ("truncations", "truncations")):
            target = out[name]
            torch.index_select(self.storage[storage_name].flatten(0, 2), 0, indices.flatten(),
                               out=target.view(-1, *target.shape[2:]))
        out["mask"].copy_(mask)
        data = dict(out)
        data["priority_indices"] = anchors
        if beta is not None:
            probabilities = (mass[anchors].double() / total if self.alpha > 0
                             else torch.full((count,), 1 / self.valid_count, device=mass.device, dtype=torch.float64))
            data["weights"] = (self.valid_count * probabilities).pow(-beta).float()
        return data

    @torch.no_grad()
    def update(self, indices, priorities):
        mass = (priorities.float().clamp_min(0) + self.eps).pow(self.alpha)
        mass = torch.where(torch.isfinite(mass), mass, self.max_mass)
        self.max_mass.copy_(torch.maximum(self.max_mass, mass.max()))
        # Repeated anchors receive one deterministic maximum, as on ft-per.
        self.mass.flatten().scatter_reduce_(0, indices, mass, reduce="amax", include_self=False)


def allocate_sequence_batch(count, length, n_obs, n_act, device):
    return {
        "initial": torch.empty(count, n_obs, device=device),
        "successors": torch.empty(count, length, n_obs, device=device),
        "states": torch.empty(count, length + 1, n_obs, device=device),
        "actions": torch.empty(count, length, n_act, device=device),
        "rewards": torch.empty(count, length, device=device),
        "dones": torch.empty(count, length, device=device, dtype=torch.long),
        "truncations": torch.empty(count, length, device=device, dtype=torch.long),
        "mask": torch.empty(count, length, device=device, dtype=torch.bool),
    }


def recurrent_targets(actor, critic, data, gamma, policy_noise, noise_clip, disable_bootstrap):
    # Within a fragment, successor memory follows its current observation history.
    next_actions = actor.sequence(data, successor=True)
    first, second = critic.sequence(data, successor=True)
    # A full segment is also a policy-memory boundary: the following observation
    # starts with zero h/c. Short timeouts instead keep the old-scene history.
    reset_tail = data["mask"][:, -1, None]
    tail_observations = data["states"][:, -1]
    # Shared-weight cells handle one zero-state tail per segment, not another unroll.
    zero_actor_features, _ = actor.memory.step(tail_observations)
    zero_actions = actor.decode(zero_actor_features)
    zero_first, _ = critic.qnet1.memory.step(tail_observations)
    zero_second, _ = critic.qnet2.memory.step(tail_observations)
    # Target construction runs under no_grad; replace only the final state/action.
    next_actions[:, -1] = torch.where(reset_tail, zero_actions, next_actions[:, -1])
    first[:, -1] = torch.where(reset_tail, zero_first, first[:, -1])
    second[:, -1] = torch.where(reset_tail, zero_second, second[:, -1])
    noise = (torch.randn_like(next_actions) * policy_noise).clamp(-noise_clip, noise_clip)
    next_actions = (next_actions + noise).clamp(-1, 1)
    logits = critic.values((first[:, 1:], second[:, 1:]), next_actions)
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
        state["memory_steps"] = torch.zeros(observations.shape[0], device=observations.device, dtype=torch.long)
    steps = state["memory_steps"]
    if resets is not None:
        steps = torch.where(torch.as_tensor(resets, device=steps.device, dtype=torch.bool).reshape(-1), 0, steps)
    keep = (steps != 0)[:, None]
    memory = tuple(value * keep for value in state["memory"])
    action, state["memory"] = policy(observations, memory)
    state["memory_steps"] = (steps + 1) % policy.memory_horizon
    return action



@torch.no_grad()
def prepare_sequence_batch(data, normalizer, normalize, normalize_reward):
    data["states"][:, 0].copy_(data["initial"])
    data["states"][:, 1:].copy_(data["successors"])
    # Fixed-shape masked moments exclude padding without nonzero or large gathers.
    if not isinstance(normalizer, nn.Identity):
        normalizer.update_masked(data["states"][:, :-1], data["mask"])
        normalizer.update_masked(data["successors"], data["mask"])
        data["states"].copy_(normalize(data["states"].flatten(0, 1), update=False).view_as(data["states"]))
    data["raw_rewards"] = data["rewards"]
    data["rewards"] = normalize_reward(data["rewards"])
    return data
