"""CPU contracts for frozen BC regularization; no simulator or training run."""
import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.distributions import Independent, Normal, kl_divergence

from pufferlib.bc_policy import BCPolicy, save_checkpoint
from pufferlib.fast_dsac.anchor import load_anchor, anchor_parameters, current_raw, kl_anchor, replay_anchor_parameters
from pufferlib.fast_dsac.computation import replay_mean
from pufferlib.fast_dsac.config import BaseArgs
from pufferlib.fast_dsac.learner import build_fastdsac
from tests.test_fastdsac_fixed_batch import replay
from tensordict import TensorDict
from pufferlib.fast_dsac.checkpoint import save_checkpoint as save_rl, read_checkpoint, restore_checkpoint

torch.set_num_threads(1)


def test_kl_direction_and_gradients():
    mu = torch.tensor([[.2, -.4, .5]], requires_grad=True)
    std = torch.tensor([[.5, .8, 1.2]], requires_grad=True)
    target = (torch.zeros_like(mu), torch.ones_like(std) * .3)
    expected = kl_divergence(Independent(Normal(*target), 1), Independent(Normal(mu, std), 1))
    actual = kl_anchor((mu, std), target)
    torch.testing.assert_close(actual, expected)
    assert not torch.allclose(actual, kl_divergence(Independent(Normal(mu, std), 1), Independent(Normal(*target), 1)))
    torch.testing.assert_close(kl_anchor(target, target), torch.zeros(1))
    actual.sum().backward()
    assert mu.grad.abs().sum() > 0 and std.grad.abs().sum() > 0


def test_loader_freeze_identity_and_padding(tmp_path):
    env = SimpleNamespace(dynamics_model='delta_local',
        single_observation_space=SimpleNamespace(shape=(25,)),
        single_action_space=SimpleNamespace(shape=(3,), low=np.full(3, -1), high=np.ones(3)),
        ego_features=4, max_partner_objects=1, partner_features=7,
        max_road_objects=2, road_features=7,
        lambda_obs_idx=0, reward_veh_obs_idx=1, reward_offroad_obs_idx=2, reward_goal_obs_idx=3)
    model = BCPolicy(25, 128, 1, 7, 2, 7, 4, 512, [], action_type='continuous')
    model.log_std_min = -0.7
    path = tmp_path / 'anchor.pt'
    save_checkpoint(path, model, {})
    args = BaseArgs(anchor_lambda=.2, anchor_path=str(path))
    rng_before_load = torch.get_rng_state().clone()
    anchor, spec = load_anchor(args, env, 'cpu')
    assert torch.equal(torch.get_rng_state(), rng_before_load)
    assert spec['model']['log_std_bounds'] == [-0.7, 0.4]
    assert not anchor[0].training and all(not p.requires_grad for p in anchor[0].parameters())
    obs = torch.zeros(3, 25); obs[1] = -999  # Invalid categorical padding must never reach BC.
    mask = torch.tensor([True, False, True])
    mu, std = anchor_parameters(anchor, obs, mask)
    clean = obs[mask].clone(); clean[:, :4] = torch.tensor([0., -1., -1., 1.])
    expected = model.get_action_dist_logits(clean)
    torch.testing.assert_close(mu[mask], expected.loc)
    torch.testing.assert_close(std[mask], expected.scale)
    assert not mu.requires_grad and not std.requires_grad
    # The raw input is not overwritten or passed through an RL normalizer.
    assert obs[1, -1] == -999
    path.write_bytes(path.read_bytes() + b'changed')
    _, changed = load_anchor(args, env, 'cpu')
    assert spec['sha256'] != changed['sha256']
    with patch.object(Path, 'read_bytes', side_effect=AssertionError('must not load')):
        rng = torch.get_rng_state()
        assert load_anchor(replace(args, anchor_lambda=0), None, 'cpu') == (None, None)
        assert torch.equal(rng, torch.get_rng_state())
    for coefficient in (-1, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            load_anchor(replace(args, anchor_lambda=coefficient), env, 'cpu')
    with pytest.raises(ValueError):
        load_anchor(replace(args, anchor_path=''), env, 'cpu')
    with pytest.raises(FileNotFoundError):
        load_anchor(replace(args, anchor_path=str(tmp_path / 'missing')), env, 'cpu')
    incompatible = torch.load(path, weights_only=True)
    incompatible['action_schema'] = 'unsupported'
    torch.save(incompatible, path)
    with pytest.raises(ValueError, match='delta_local'):
        load_anchor(args, env, 'cpu')


class SyntheticAnchor(torch.nn.Module):
    def get_action_dist_logits(self, obs):
        assert (obs[:, -1] >= 0).all()
        return Normal(obs[:, :3] * .1, torch.ones_like(obs[:, :3]) * .3)


@pytest.mark.parametrize('dense,fixed', [(False, False), (False, True), (True, True)])
def test_unique_anchor_matches_expanded_loss_and_gradients(dense, fixed):
    buffer = replay()
    buffer.observations[:, :, 4] = torch.arange(buffer.buffer_size) / 100
    batch = buffer.sample(256, beta=.4, include_actor=True,
                          fixed_shape=fixed, dense_history=dense)
    pool = batch.current_history.observations
    # Duplicate dense segments must contain identical observations, as real replay does.
    if not dense:
        pool[:, 4] = torch.arange(pool.shape[0], dtype=pool.dtype) / 100
    model = BCPolicy(1125, 4, 31, 7, 128, 7, 12, 8, [], action_type='continuous')
    model.eval().requires_grad_(False)
    anchor = (model, (0, 1, 2, 3))
    raw = current_raw(batch, batch, batch.data)
    expected = anchor_parameters(anchor, raw, batch.learning_mask)
    with patch.object(model, 'get_action_dist_logits', wraps=model.get_action_dist_logits) as forward:
        actual = replay_anchor_parameters(anchor, batch, batch, batch.data)
    assert forward.call_count == 1
    inferred = forward.call_args.args[0].shape[0]
    if not dense:
        assert inferred == batch.unique_current_indices.numel()
    valid = raw.shape[0] if batch.learning_mask is None else int(batch.learning_mask.sum())
    assert inferred < valid
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    mu = torch.randn_like(actual[0], requires_grad=True)
    log_std = torch.zeros_like(mu, requires_grad=True)
    losses = [replay_mean(kl_anchor((mu, log_std.exp()), target),
                          batch.weights, batch.learning_mask) for target in (actual, expected)]
    torch.testing.assert_close(*losses, rtol=1e-5, atol=1e-6)
    grads = [torch.autograd.grad(loss, (mu, log_std)) for loss in losses]
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('dense', [False, True])
def test_shared_update_and_replay_alignment(dense):
    buffer = replay()
    batch = buffer.sample(32, beta=.4, include_actor=True, fixed_shape=True, dense_history=dense)
    raw = current_raw(batch, batch, batch.data)
    # Current observations are marked by replay generation, independent of the history plan.
    rows = batch.position_to_segment
    expected = (batch.sample.starts[rows] + batch.position_in_segment).float() * .01
    torch.testing.assert_close(raw[batch.learning_mask, 0], expected[batch.learning_mask])
    mask = batch.learning_mask
    values = torch.arange(mask.numel(), dtype=torch.float32)
    torch.testing.assert_close(replay_mean(values, batch.weights, mask),
                               (values[mask] * batch.weights[mask]).mean())
    encoder = dict(observation_size=1125, ego_features=12, max_partner_objects=31,
        partner_features=7, max_road_objects=128, road_features=7, input_size=4, hidden_size=8)
    args = BaseArgs(cuda=False, amp=False, compile=False, obs_normalization=False,
                    actor_hidden_dim=16, critic_hidden_dim=32, num_envs=3)
    def build(coefficient):
        torch.manual_seed(42)
        return build_fastdsac(replace(args, anchor_lambda=coefficient), 1125, 3, 'cpu',
            encoder_config=encoder, recurrent=True, shared=True,
            anchor=None if coefficient == 0 else (SyntheticAnchor(), (0, 1, 2, 3)))
    plain, regularized = build(0), build(.2)
    rng = torch.get_rng_state()
    x = plain.update(copy.deepcopy(batch), 12, 1, priority_feedback=lambda *a: None)
    torch.set_rng_state(rng)
    y = regularized.update(copy.deepcopy(batch), 12, 1, priority_feedback=lambda *a: None)
    torch.testing.assert_close(x['alpha_loss'], y['alpha_loss'], rtol=0, atol=0)
    torch.testing.assert_close(x['actor_loss'], y['actor_loss'], rtol=0, atol=0)
    assert y['anchor/raw_kl'] > 0 and y['shared_actor_grad_norm'] == 0
    for a, b in zip(plain.shared_model.memory.parameters(), regularized.shared_model.memory.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert any(not torch.equal(a, b) for a, b in zip(plain.actor.parameters(), regularized.actor.parameters()))


def test_native_normalization_and_disabled_rng():
    args = BaseArgs(cuda=False, amp=False, compile=False, actor_hidden_dim=16, critic_hidden_dim=32)
    data = TensorDict(dict(observations=torch.zeros(4, 25), actions=torch.zeros(4, 3),
        next=dict(observations=torch.ones(4, 25), rewards=torch.ones(4),
                  dones=torch.zeros(4), truncations=torch.zeros(4), effective_n_steps=torch.ones(4))), [4])
    torch.manual_seed(42)
    first = build_fastdsac(args, 25, 3, 'cpu')
    torch.manual_seed(42)
    second = build_fastdsac(args, 25, 3, 'cpu', anchor=object())
    rng = torch.get_rng_state()
    a = first.update(data.clone(), 12, 1)
    end = torch.get_rng_state()
    torch.set_rng_state(rng)
    with patch('pufferlib.fast_dsac.anchor.anchor_parameters', side_effect=AssertionError('disabled')):
        b = second.update(data.clone(), 12, 1)
    assert torch.equal(end, torch.get_rng_state())
    for key in a.keys():
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    enabled = build_fastdsac(replace(args, anchor_lambda=.2), 25, 3, 'cpu',
                            anchor=(SyntheticAnchor(), (0, 1, 2, 3)))
    logs = enabled.update(data.clone(), 12, 1)
    assert logs['anchor/raw_kl'] > 0


def test_uniform_recurrent_raw_alignment():
    from pufferlib.fast_dsac.recurrent_replay import RecurrentReplay
    buffer = RecurrentReplay(3, 8, 1125, 3, .99, 'cpu', sequence_length=4,
                             timeout_bootstrap='ppo_proxy')
    buffer.partition_workers(3)
    for step in range(8):
        obs = torch.zeros(3, 1125); obs[:, :4] = step * .01
        packet = TensorDict(dict(observations=obs, actions=torch.zeros(3, 3), next=dict(
            observations=obs.clone(), rewards=torch.ones(3), dones=torch.zeros(3),
            truncations=torch.zeros(3))), [3])
        buffer.extend_workers(packet, torch.ones(3, dtype=torch.bool), np.arange(3),
            metadata={0: (step, step // 4, step % 4, step % 4 == 3, 0)},
            cpu_events=(torch.ones(3, dtype=torch.bool), torch.zeros(3, dtype=torch.bool)))
    batch = buffer.sample(4)
    raw = current_raw(batch, None, batch.data)
    torch.testing.assert_close(raw, batch.data['observations'])
    args = BaseArgs(cuda=False, amp=False, compile=False, obs_normalization=False,
                    actor_hidden_dim=16, critic_hidden_dim=32, num_envs=3, anchor_lambda=.2)
    encoder = dict(observation_size=1125, ego_features=12, max_partner_objects=31,
        partner_features=7, max_road_objects=128, road_features=7, input_size=4, hidden_size=8)
    learner = build_fastdsac(args, 1125, 3, 'cpu', encoder_config=encoder,
        recurrent=True, shared=True, anchor=(SyntheticAnchor(), (0, 1, 2, 3)))
    assert learner.update(batch, 12, 1)['anchor/raw_kl'] > 0


def test_checkpoint_restore_identity_and_legacy(tmp_path):
    import gymnasium as gym
    env = SimpleNamespace(dynamics_model='delta_local',
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (25,), np.float32),
        single_action_space=gym.spaces.Box(-1, 1, (3,), np.float32),
        ego_features=4, partner_features=7, road_features=7,
        max_partner_objects=1, max_road_objects=2, uses_memory=False, memory_size=0)
    config = dict(env={'dynamics_model': 'delta_local'}, fastdsac_timeout_bootstrap='ppo_proxy',
                  fastdsac_collection_spec={'timeout_bootstrap': 'ppo_proxy'},
                  fastdsac_replay_spec={'prioritized_replay': False})
    args = BaseArgs(cuda=False, amp=False, compile=False, actor_hidden_dim=16, critic_hidden_dim=32)
    learner = build_fastdsac(args, 25, 3, 'cpu')
    path = tmp_path / 'rl.pt'
    save_rl(path, learner, config, env, 1, {})
    saved = read_checkpoint(path)
    saved.pop('anchor')
    for key in ('anchor_path', 'anchor_lambda'):
        saved['args'].pop(key)
    assert restore_checkpoint(saved, learner, config, env, 'resume') == (1, {})
    # Adding regularization to an old checkpoint requires an explicit positive coefficient.
    enabled = build_fastdsac(replace(args, anchor_lambda=.2), 25, 3, 'cpu',
                            anchor=(SyntheticAnchor(), (0, 1, 2, 3)))
    config['fastdsac_anchor'] = {'enabled': True, 'sha256': 'test', 'lambda': .2}
    assert restore_checkpoint(saved, enabled, config, env, 'resume') == (1, {})
    save_rl(path, enabled, config, env, 1, {})
    saved = read_checkpoint(path)
    assert restore_checkpoint(saved, enabled, config, env, 'resume') == (1, {})
    changed = copy.deepcopy(config)
    changed['fastdsac_anchor']['sha256'] = 'replaced'
    with pytest.raises(ValueError, match='anchor identity'):
        restore_checkpoint(saved, enabled, changed, env, 'resume')
