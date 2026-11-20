"""Replay computation adapters; native network modules and parameters are reused.

Plans contain only current-update data. Deterministic representations/heads are
shared; Gaussian samples retain one independent draw per learning occurrence.
"""
from dataclasses import dataclass

import torch

from .networks import GaussDistribution


def _first(inverse, count):
    first = torch.empty(count, dtype=torch.long, device=inverse.device)
    first.scatter_reduce_(0, inverse, torch.arange(inverse.numel(), device=inverse.device),
                          reduce="amin", include_self=False)
    return first


@dataclass
class PERInputs:
    batch: object
    current_observations: torch.Tensor | None
    successor_observations: torch.Tensor | None
    successor_indices: torch.Tensor | None
    successor_representatives: torch.Tensor
    successor_inverse: torch.Tensor
    current_keys: torch.Tensor | None
    successor_keys: torch.Tensor | None
    current_actions: torch.Tensor
    weights: torch.Tensor | None


@dataclass
class PreparedActor:
    current: tuple[torch.Tensor, torch.Tensor] | None
    successor: tuple[torch.Tensor, torch.Tensor]


def per_inputs(batch, data, update_actor, obs_normalization):
    """Reuse normalized snapshots; never update normalizer statistics again."""
    first = batch.unique_positions
    if batch.dense_history:
        indices = batch.unique_successor_indices
        inverse = representatives = first
        current = successor = current_keys = successor_keys = None
    elif batch.current_history is not None:
        indices, inverse = torch.unique(batch.unique_successor_indices, sorted=True, return_inverse=True)
        representatives = _first(inverse, indices.numel())
        current = successor = current_keys = successor_keys = None
    else:
        current = data["observations"][first]
        draw = batch.position_to_segment[first]
        agents = batch.sample.agents[draw]
        steps = batch.sample.starts[draw] + batch.position_in_segment[first]
        done = data["next"]["dones"][first].bool()
        timeout = data["next"]["truncations"][first].bool()
        proxy = timeout if batch.timeout_bootstrap == "ppo_proxy" else torch.zeros_like(timeout)
        current_keys = (torch.stack((agents, steps, torch.zeros_like(steps)), dim=1)
                        if update_actor and not obs_normalization else None)
        keys = torch.stack((agents, torch.where(proxy, steps, steps + 1), (done & ~proxy).long()), dim=1)
        successor_keys, inverse = torch.unique(keys, dim=0, sorted=True, return_inverse=True)
        representatives = _first(inverse, successor_keys.shape[0])
        successor = data["next"]["observations"][first[representatives]]
        indices = None
    weights = None if batch.weights is None else batch.weights.detach()
    return PERInputs(batch, current, successor, indices, representatives,
                     inverse[batch.learning_inverse], current_keys, successor_keys,
                     batch.unique_data["actions"], weights)


def _actor_parameters(actor, features):
    # Exactly the native Gaussian parameter heads, evaluated once per state.
    mu = actor.fc_mu(features)
    mu = torch.clamp(mu, actor.mu_min, actor.mu_max)
    log_std = actor.fc_log(features)
    std = torch.clamp(log_std, actor.std_min, actor.std_max).exp()
    return mu, std


def prepare_actor(actor, inputs, update_actor, obs_normalization):
    """No random draws here; keep current Actor gradients only when due."""
    batch = inputs.batch
    if batch.dense_history:
        current = None
        if update_actor:
            features = actor.memory.sequence(batch.current_history)[batch.unique_current_indices]
            current = _actor_parameters(actor, features)
        with torch.no_grad():
            features = actor.memory.sequence(batch.successor_history)[inputs.successor_indices]
            successor = _actor_parameters(actor, features)
        return PreparedActor(current, successor)
    if batch.actor_history is not None:
        if update_actor:
            history = batch.actor_history
            requests = torch.cat((batch.unique_actor_current_indices,
                                  batch.unique_actor_successor_indices[inputs.successor_representatives]))
        else:
            history, requests = batch.successor_history, inputs.successor_indices
        states = actor.memory.sequence(history)
        if update_actor:
            unique, inverse = torch.unique(requests, sorted=True, return_inverse=True)
        else:
            unique = requests
            inverse = torch.arange(requests.numel(), device=requests.device)
        features = states[unique]
    else:
        if not update_actor:
            observations = inputs.successor_observations
            inverse = torch.arange(observations.shape[0], device=observations.device)
        elif obs_normalization:
            # Current/next normalizer snapshots differ in the native update.
            # Both roles are individually unique and cannot be aliased here.
            observations = torch.cat((inputs.current_observations, inputs.successor_observations))
            inverse = torch.arange(observations.shape[0], device=observations.device)
        else:
            keys, inverse = torch.unique(torch.cat((inputs.current_keys, inputs.successor_keys)),
                                         dim=0, sorted=True, return_inverse=True)
            observations = torch.cat((inputs.current_observations, inputs.successor_observations))[
                _first(inverse, keys.shape[0])]
        features = actor.net(observations)
    mu, std = _actor_parameters(actor, features)
    if update_actor:
        current_ids = inverse[:batch.unique_positions.numel()]
        next_ids = inverse[batch.unique_positions.numel():]
        current = mu[current_ids], std[current_ids]
    else:
        current, next_ids = None, inverse
    successor = mu[next_ids].detach(), std[next_ids].detach()
    return PreparedActor(current, successor)


def prepare_history_actor(actor, batch, update_actor):
    """Share uniform-replay Actor prefixes, retaining one draw per loss position."""
    if update_actor:
        history, current, successor = batch.actor_plan
        requests = torch.cat((current, successor))
    else:
        history = batch.successor_history
        requests = batch.successor_indices
    unique, inverse = torch.unique(requests, sorted=True, return_inverse=True)
    states = actor.memory.sequence(history)
    mu, std = _actor_parameters(actor, states[unique])
    if update_actor:
        count = batch.numel()
        current = mu[inverse[:count]], std[inverse[:count]]
        inverse = inverse[count:]
    else:
        current = None
    return PreparedActor(current, (mu[inverse].detach(), std[inverse].detach()))


def sample_actor(actor, parameters, inverse=None, clip=None):
    mu, std = parameters
    if inverse is not None:
        mu, std = mu[inverse], std[inverse]
    dist = GaussDistribution(mu, std, actor.device)
    return dist.rsample() if clip is None else dist.rsample_target(clip)


def _critic_features(critic, inputs, successor=False):
    batch = inputs.batch
    if batch.current_history is not None:
        history = batch.successor_history if successor else batch.current_history
        indices = inputs.successor_indices if successor else batch.unique_current_indices
        return critic.memory.sequence(history)[indices]
    observations = inputs.successor_observations if successor else inputs.current_observations
    return critic.encoder(observations) if hasattr(critic, "encoder") else observations


def _critic_heads(critic, features, actions, mean_only=False, *, frozen=False):
    # Share the input concatenation; Q1/Q2 still own independent native nets.
    joined = torch.cat((features, actions), 1)
    values = []
    for head in (critic.qnet1, critic.qnet2):
        if frozen:
            # Detach weights at this call site while keeping the action differentiable.
            x = torch.func.functional_call(
                head.net, {name: p.detach() for name, p in head.net.named_parameters()}, (joined,))
            mu = torch.func.functional_call(
                head.mu, {name: p.detach() for name, p in head.mu.named_parameters()}, (x,))
        else:
            x = head.net(joined)
            mu = head.mu(x)
        mu = torch.clamp(mu, head.v_min, head.v_max).squeeze(-1)
        if mean_only:
            values.append(mu)
        else:
            std = torch.nn.functional.softplus(head.std(x)).squeeze(-1)
            values.append((mu, std))
    return tuple(values)


def current_q(critic, inputs):
    values = _critic_heads(critic, _critic_features(critic, inputs), inputs.current_actions)
    inverse = inputs.batch.learning_inverse
    return tuple((mu[inverse], std[inverse]) for mu, std in values)


def successor_q(critic, inputs, actions):
    features = _critic_features(critic, inputs, successor=True)[inputs.successor_inverse]
    return _critic_heads(critic, features, actions)


def critic_means(critic, observations, actions, history=None, indices=None):
    """Native Q means only; the Actor loss never consumes Q standard deviations."""
    if history is not None:
        features = critic.memory.sequence(history)[indices]
    else:
        features = critic.encoder(observations) if hasattr(critic, "encoder") else observations
    return _critic_heads(critic, features, actions, mean_only=True)


def policy_q(critic, inputs, actions):
    features = _critic_features(critic, inputs)[inputs.batch.learning_inverse]
    # The native Actor loss uses only Q means. The unused std heads need no forward.
    return _critic_heads(critic, features, actions, mean_only=True)


def replay_mean(values, weights=None, mask=None):
    if mask is None:
        return values.mean() if weights is None else (values * weights).sum() / values.numel()
    # Raw IS scale and valid-position denominator match compact learning.
    selected = torch.where(mask, values, 0)
    if weights is not None:
        selected = selected * torch.where(mask, weights, 0)
    return selected.sum() / mask.sum().clamp_min(1)


def target_bounds(rewards, bootstrap, discount, q1, q2, std1, std2,
                  next_mean, next_sample, next_log_prob, log_alpha):
    """Native targets, factoring the common twin-Q mean/sample computation."""
    alpha = log_alpha.exp().detach()
    target = rewards + bootstrap * discount * (next_mean - alpha * next_log_prob)
    sample = rewards + bootstrap * discount * (next_sample - alpha * next_log_prob)
    bound1, bound2 = 3 * std1, 3 * std2
    target1 = q1 + torch.clamp(sample - q1, -bound1, bound1)
    target2 = q2 + torch.clamp(sample - q2, -bound2, bound2)
    return target.detach(), target1.detach(), target2.detach()


def shared_features(memory, history, inputs=None, *, successor=False, unique=False):
    """Rebuild one role's history and expand only its queried learning positions.

    Use explicit role indices: current/next history layouts need not coincide.
    Repeated PER positions stay repeated for independent Gaussian draws/losses.
    Detach decisions belong to the caller, never to this representation helper.
    """
    if inputs is not None:
        batch = inputs.batch
        context = batch.successor_history if successor else batch.current_history
        indices = inputs.successor_indices if successor else batch.unique_current_indices
        inverse = inputs.successor_inverse if successor else batch.learning_inverse
        features = memory.sequence(context)[indices]
        return (features, inverse) if unique else features[inverse]
    context = history.successor_history if successor else history.current_history
    indices = history.successor_indices if successor else history.current_indices
    if unique:
        indices, inverse = torch.unique(indices, sorted=True, return_inverse=True)
        return memory.sequence(context)[indices], inverse
    return memory.sequence(context)[indices]


def shared_current_q(critic, memory, history, inputs=None, *, encoded=None):
    """Evaluate replay Q heads once per unique PER state/action position."""
    if inputs is None:
        features = shared_features(memory, history) if encoded is None else encoded[0][encoded[1]]
        return _critic_heads(critic, features, history.data["actions"])
    features, inverse = shared_features(memory, history, inputs, unique=True) if encoded is None else encoded
    values = _critic_heads(critic, features, inputs.current_actions)
    return tuple((mu[inverse], std[inverse]) for mu, std in values)
