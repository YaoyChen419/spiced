"""Encoder, gradient, checkpoint and real training-loop regression checks (CPU)."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

from pufferlib.drive_encoder import DriveEncoder, drive_encoder_config
from pufferlib.fast_td3 import Actor, Critic
from pufferlib.fast_td3_utils import EmpiricalNormalization, save_params


ENCODER = dict(observation_size=47, ego_features=5, max_partner_objects=2,
               partner_features=7, max_road_objects=4, road_features=7,
               input_size=8, hidden_size=16, architecture_version=2)


def observations(batch=8, device='cpu'):
    x = torch.randn(batch, 47, device=device) * 0.2
    roads = x[:, 19:].reshape(batch, 4, 7)
    roads[..., -1] = torch.arange(4, device=device) % 7
    # Include empty and partially empty sets, including real category-zero roads.
    x[0, 5:] = 0
    x[1, 12:19] = 0
    roads[1, 2:] = 0
    return x


def networks(actor_drive=True, critic_drive=True, device='cpu'):
    actor = Actor(47, 3, 8, .01, 32, device=device,
                  encoder_kwargs=ENCODER if actor_drive else None)
    critic = Critic(47, 3, 11, -5., 5., 64, '', 8, 8, device=device,
                    encoder_kwargs=ENCODER if critic_drive else None)
    return actor, critic


class TestDriveEncoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_mask_before_onehot_and_coordinate_zero(self):
        encoder = DriveEncoder(**ENCODER)
        x = torch.zeros(2, 47)
        x[1, 7] = .1  # Partner at x=y=0 with positive width.
        x[1, 22] = .1  # Road at x=y=0 with nonzero width, type=0.
        ego, partners, roads, pm, rm = encoder.prepare_observations(x)
        self.assertEqual(pm.tolist(), [[False, False], [True, False]])
        self.assertEqual(rm.tolist(), [[False] * 4, [True, False, False, False]])
        self.assertEqual(roads[1, 0, 6:].tolist(), [1., 0., 0., 0., 0., 0., 0.])
        y = encoder(x)
        self.assertTrue(torch.isfinite(y).all())
        y.square().sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in encoder.parameters()))

    def test_masked_max_ignores_padding_and_has_zero_padding_gradient(self):
        values = torch.tensor([[[-2., -3.], [100., 100.]],
                               [[100., 100.], [100., 100.]]], requires_grad=True)
        mask = torch.tensor([[True, False], [False, False]])
        pooled = DriveEncoder.masked_max(values, mask)
        torch.testing.assert_close(pooled, torch.tensor([[-2., -3.], [0., 0.]]))
        pooled.sum().backward()
        torch.testing.assert_close(values.grad[~mask], torch.zeros_like(values.grad[~mask]))

    def test_object_permutation_invariance(self):
        encoder = DriveEncoder(**ENCODER)
        x = observations()
        permuted = x.clone()
        permuted[:, 5:19] = x[:, 5:19].reshape(8, 2, 7).flip(1).flatten(1)
        permuted[:, 19:] = x[:, 19:].reshape(8, 4, 7).flip(1).flatten(1)
        torch.testing.assert_close(encoder(x), encoder(permuted))

    def test_bad_layout_and_version_rejected(self):
        with self.assertRaises(ValueError):
            DriveEncoder(**dict(ENCODER, observation_size=48))
        with self.assertRaises(ValueError):
            DriveEncoder(**dict(ENCODER, architecture_version=1))

    def test_matches_released_spiced_encoder_on_valid_objects(self):
        from pufferlib.ocean.torch import Drive
        from gymnasium.spaces import Box
        env = FakeVecEnv().driver_env
        env.single_action_space = Box(-1., 1., (3,), dtype=np.float32)
        torch.manual_seed(41)
        original = Drive(env, input_size=8, hidden_size=16)
        torch.manual_seed(41)
        adapter = DriveEncoder(**ENCODER)
        for name, parameter in adapter.named_parameters():
            torch.testing.assert_close(parameter, dict(original.named_parameters())[name], rtol=0, atol=0)
        # The released code does not mask padding. Compare identical valid sets;
        # separate padding tests cover the explicitly requested correction.
        raw = observations()[2:].detach().requires_grad_()
        # Share input storage so CPU GEMM sees identical pointer alignment.
        other = raw.detach().requires_grad_()
        expected = original.encode_observations(raw)
        actual = adapter(other)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        expected.square().sum().backward()
        actual.square().sum().backward()
        torch.testing.assert_close(other.grad, raw.grad, rtol=0, atol=0)
        for name, parameter in adapter.named_parameters():
            torch.testing.assert_close(parameter.grad, dict(original.named_parameters())[name].grad,
                                       rtol=0, atol=0)



    def test_all_switches_keep_full_heads_and_gradients(self):
        for actor_drive in (False, True):
            for critic_drive in (False, True):
                with self.subTest(actor=actor_drive, critic=critic_drive):
                    torch.manual_seed(17)
                    actor, critic = networks(actor_drive, critic_drive)
                    raw = observations()
                    norm = EmpiricalNormalization(47, device='cpu')(raw)
                    encoder = actor.encoder if actor_drive else critic.qnet1.encoder
                    objects = encoder.prepare_observations(raw) if actor_drive or critic_drive else None
                    a = actor(norm, objects=objects)
                    torch.testing.assert_close(a, actor(raw if actor_drive else norm))
                    self.assertEqual(actor.net[0].out_features, 32)
                    self.assertEqual(actor.net[2].out_features, 16)
                    self.assertEqual(actor.fc_head[0].out_features, 8)
                    self.assertEqual(critic.qnet1.net[0].out_features, 64)
                    self.assertEqual(critic.qnet1.net[2].out_features, 32)
                    self.assertEqual(critic.qnet1.fc_head[0].out_features, 16)
                    qs = critic(norm, a.detach(), objects=objects)
                    expected_qs = critic(raw if critic_drive else norm, a.detach())
                    for actual, expected in zip(qs, expected_qs):
                        torch.testing.assert_close(actual, expected)
                    with torch.no_grad():
                        args = (torch.zeros(8), torch.ones(8), torch.full((8,), .99))
                        actual_targets = critic.projection(norm, a.detach(), *args, objects=objects)
                        expected_targets = critic.projection(raw if critic_drive else norm, a.detach(), *args)
                        for actual, expected in zip(actual_targets, expected_targets):
                            torch.testing.assert_close(actual, expected)
                    qopt = torch.optim.AdamW(critic.parameters(), lr=1e-3)
                    before = {n: p.detach().clone() for n, p in critic.named_parameters()}
                    loss = sum(-q.log_softmax(-1)[:, 0].mean() for q in qs)
                    loss.backward()
                    if critic_drive:
                        self.assertGreater(sum(p.grad.abs().sum().item()
                                               for n, p in critic.named_parameters() if 'encoder' in n), 0)
                    self.assertTrue(all(p.grad is None for p in actor.parameters()))
                    qopt.step()
                    if critic_drive:
                        for prefix in ('qnet1.encoder.', 'qnet2.encoder.'):
                            self.assertTrue(any(not torch.equal(p, before[n])
                                                for n, p in critic.named_parameters() if n.startswith(prefix)))
                    critic.requires_grad_(False)
                    qbefore = {n: p.detach().clone() for n, p in critic.named_parameters()}
                    a = actor(norm, objects=objects)
                    a.retain_grad()
                    qs = critic(norm, a, objects=objects)
                    actor_loss = -sum(critic.get_value(q.softmax(-1)).mean() for q in qs)
                    aopt = torch.optim.AdamW(actor.parameters(), lr=1e-3)
                    abefore = {n: p.detach().clone() for n, p in actor.named_parameters()}
                    actor_loss.backward()
                    self.assertGreater(a.grad.abs().sum().item(), 0)
                    if actor_drive:
                        self.assertGreater(sum(p.grad.abs().sum().item()
                                               for n, p in actor.named_parameters() if 'encoder' in n), 0)
                    aopt.step()
                    if actor_drive:
                        self.assertTrue(any(not torch.equal(p, abefore[n])
                                            for n, p in actor.named_parameters() if n.startswith('encoder.')))
                    for n, p in critic.named_parameters():
                        torch.testing.assert_close(p, qbefore[n], rtol=0, atol=0)
                    self.assertTrue(any(not torch.equal(p, abefore[n]) for n, p in actor.named_parameters()))
                    self.assertTrue(any(not torch.equal(p, before[n]) for n, p in critic.named_parameters()))
                    if critic_drive:
                        self.assertNotEqual(critic.qnet1.encoder.ego_encoder[0].weight.data_ptr(),
                                            critic.qnet2.encoder.ego_encoder[0].weight.data_ptr())

    def test_target_projection(self):
        actor, target = networks()
        raw = observations()
        with torch.no_grad():
            for dist in target.projection(raw, actor(raw), torch.linspace(-1, 1, 8),
                                          torch.tensor([0., 1.] * 4), torch.full((8,), .99)):
                self.assertTrue(torch.isfinite(dist).all())
                self.assertTrue((dist >= 0).all())
                torch.testing.assert_close(dist.sum(1), torch.ones(8))

    def test_checkpoint_loader_and_input_semantics(self):
        from pufferlib.pufferl import load_fasttd3_policy
        env = FakeVecEnv()
        for actor_drive in (False, True):
            actor, critic = networks(actor_drive)
            normalizer = EmpiricalNormalization(47, device='cpu')
            raw = observations()
            normalizer.update(raw)
            args = SimpleNamespace(actor_encoder_kwargs=ENCODER if actor_drive else None,
                                   obs_normalization=True, num_envs=8, init_scale=.01,
                                   actor_hidden_dim=32, std_min=.05, std_max=.8,
                                   sim_type='', sim_dimension=64, actor_seq_len=8)
            with tempfile.TemporaryDirectory() as directory:
                path = str(Path(directory) / 'model.pt')
                save_params(0, actor, critic, critic, normalizer, nn.Identity(), args, path)
                loaded, transform = load_fasttd3_policy(
                    {'train': {'device': 'cpu'}, 'load_model_path': path, 'load_id': None}, env)
                self.assertEqual(isinstance(transform, nn.Identity), actor_drive)
                inputs = raw if actor_drive else normalizer(raw, update=False)
                torch.testing.assert_close(loaded(transform(raw)), actor(inputs))
                if actor_drive:
                    wrong = FakeVecEnv()
                    wrong.driver_env.ego_features += 1
                    from pufferlib import APIUsageError
                    with self.assertRaises(APIUsageError):
                        load_fasttd3_policy({'train': {'device': 'cpu'}, 'load_model_path': path, 'load_id': None}, wrong)


class FakeVecEnv:
    """Deterministic vector API fixture with final observations and short episodes."""
    def __init__(self):
        self.num_agents = 8
        self.num_workers = 1
        self.single_observation_space = SimpleNamespace(shape=(47,))
        self.observation_space = SimpleNamespace(shape=(8, 47))
        self.single_action_space = SimpleNamespace(shape=(3,), dtype=np.float32)
        self.driver_env = SimpleNamespace(single_observation_space=self.single_observation_space,
                                          **{k: ENCODER[k] for k in ('ego_features', 'max_partner_objects',
                                              'partner_features', 'max_road_objects', 'road_features')})
        self.closed = False

    def async_reset(self, seed):
        self.step = 0

    def send(self, actions):
        assert np.isfinite(actions).all()
        self.step += 1

    def recv(self):
        # A private generator keeps data fixed without perturbing training RNG.
        with torch.random.fork_rng():
            torch.manual_seed(100 + self.step)
            obs = observations().numpy()
        terminal = np.zeros(8, dtype=bool)
        truncated = np.full(8, self.step > 0 and self.step % 3 == 0)
        terminal[0] = self.step % 3 == 2
        rows = np.flatnonzero(terminal | truncated)
        infos = [{'_fasttd3_transition': dict(count=8, indices=rows,
                                             observations=obs[rows].copy(), terminals=terminal.copy())}]
        return obs, np.linspace(-1, 1, 8, dtype=np.float32), terminal, truncated, infos, np.arange(8), np.ones(8, dtype=bool)

    def close(self):
        self.closed = True


class TestTrainingIntegration(unittest.TestCase):
    def run_training(self, actor_encoder, critic_encoder, per, beta=True, device='cpu', compile=False, policy=None, critic_width=(0, 0), recurrent=False, shared=False):
        from pufferlib.pufferl import load_config
        from pufferlib.fast_td3_train import train
        with mock.patch('sys.argv', ['test']):
            config = load_config('puffer_drive')
        config['train'].update(shared_drive_memory=shared, use_rnn=recurrent, actor_encoder=actor_encoder, critic_encoder=critic_encoder,
                               device=device, compile=compile, amp=device == 'cuda',
                               total_timesteps=96, learning_starts=0, measure_burnin=0,
                               batch_size=16, buffer_size=8, per_sequence_length=4,
                               train_interval_agent_steps=8, num_updates=2, policy_frequency=2,
                               actor_hidden_dim=32, critic_hidden_dim=64,
                               drive_encoder_input_size=8, drive_encoder_hidden_size=16,
                               critic_drive_encoder_input_size=critic_width[0],
                               critic_drive_encoder_hidden_size=critic_width[1],
                               num_atoms=11, v_min=-5., v_max=5., prioritized_replay=per,
                               per_beta_enabled=beta, checkpoint_interval=0)
        config['eval'].update(human_replay_eval=False, self_play_eval=False,
                              wosac_realism_eval=False, eval_interval_agent_steps=32)
        env = FakeVecEnv()
        logger = SimpleNamespace(run_id='test', log=mock.Mock(), close=mock.Mock())
        with tempfile.TemporaryDirectory() as directory:
            config['train']['data_dir'] = directory
            # Evaluation is outside this fixture; exercise the actual replay and update loop.
            evaluator = mock.Mock()
            evaluator.collect_stats.return_value = {}
            # Independently accumulate expected EMA from each actual critic optimizer step.
            live_critic = []
            expected_target = []
            optimizer_step = torch.optim.AdamW.step

            from pufferlib.fast_td3_recurrent import SharedRecurrentCritic

            def make_critic(**kwargs):
                if shared:
                    model = SharedRecurrentCritic(**kwargs)
                else:
                    model = Critic(**kwargs)
                if not live_critic:
                    live_critic.append(model)
                    expected_target.extend(p.detach().clone() for p in model.parameters())
                return model

            def record_step(optimizer, *args, **kwargs):
                result = optimizer_step(optimizer, *args, **kwargs)
                if optimizer.param_groups[0]['params'][0] is next(live_critic[0].parameters()):
                    with torch.no_grad():
                        for expected, parameter in zip(expected_target, live_critic[0].parameters()):
                            expected.mul_(1 - config['train']['tau']).add_(parameter, alpha=config['train']['tau'])
                return result

            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch('pufferlib.ocean.benchmark.evaluator.Evaluator', return_value=evaluator))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
                if device == 'cpu':
                    stack.enter_context(mock.patch('pufferlib.fast_td3_recurrent.SharedRecurrentCritic' if shared else
                                                  'pufferlib.fast_td3.Critic', side_effect=make_critic))
                    stack.enter_context(mock.patch.object(torch.optim.AdamW, 'step', record_step))
                logs = train('puffer_drive', config, env, policy=policy, logger=logger)
            checkpoint = torch.load(logger.close.call_args.args[0], weights_only=False, map_location='cpu')
        if device == 'cpu':
            names = dict(live_critic[0].named_parameters())
            for name, expected in zip(names, expected_target):
                torch.testing.assert_close(checkpoint['qnet_target_state_dict'][name], expected.cpu())
        self.assertTrue(env.closed)
        self.assertTrue(any('actor_loss' in row for row in logs))
        for row in logs:
            for key in ('actor_loss', 'qf_loss', 'actor_grad_norm', 'critic_grad_norm'):
                if key in row:
                    self.assertTrue(torch.isfinite(torch.as_tensor(row[key])).all(), key)
        if per:
            self.assertTrue(any(row.get('replay/learning_transitions', 16) < 16 for row in logs))
        expected_encoder = drive_encoder_config(env.driver_env, 8, 16)
        self.assertEqual(checkpoint['args'].get('actor_encoder_kwargs'),
                         expected_encoder if actor_encoder == 'drive' else None)
        expected_critic_encoder = drive_encoder_config(
            env.driver_env, critic_width[0] or 8, critic_width[1] or 16)
        self.assertEqual(checkpoint['args'].get('critic_encoder_kwargs'),
                         expected_critic_encoder if critic_encoder == 'drive' else None)

        return checkpoint




    def test_per_padding_cannot_change_weights_normalization_or_priorities(self):
        from pufferlib.fast_td3_utils import PrioritizedReplay
        sample = PrioritizedReplay.sample
        update = PrioritizedReplay.update
        for actor in ('mlp', 'drive'):
            for critic in ('mlp', 'drive'):
                for beta in (False, True):
                    with self.subTest(actor=actor, critic=critic, beta=beta):
                        masses = []
                        def observed_update(replay, *args):
                            update(replay, *args)
                            masses.append(replay.mass.clone())
                        with mock.patch.object(PrioritizedReplay, 'update', observed_update):
                            expected = self.run_training(actor, critic, True, beta=beta)
                        expected_mass = masses[-1]
                        masses.clear()
                        def poison(replay, *args):
                            data, anchors = sample(replay, *args)
                            mask = ~data['mask']
                            for key in ('observations', ('next', 'observations')):
                                x = data[key]
                                # Preserve legal category IDs; change only masked learning positions.
                                x[mask, :19] += 1000
                                roads = x[:, 19:].reshape(-1, 4, 7)
                                roads[mask, :, :-1] += 1000
                            data['actions'][mask] += 1000
                            data['next', 'rewards'][mask] += 1000
                            return data, anchors
                        with mock.patch.object(PrioritizedReplay, 'sample', poison), \
                                mock.patch.object(PrioritizedReplay, 'update', observed_update):
                            actual = self.run_training(actor, critic, True, beta=beta)
                        for key in ('actor_state_dict', 'qnet_state_dict', 'qnet_target_state_dict',
                                    'obs_normalizer_state'):
                            for name in expected[key]:
                                torch.testing.assert_close(actual[key][name], expected[key][name], rtol=0, atol=0)
                        torch.testing.assert_close(masses[-1], expected_mass, rtol=0, atol=0)

    def test_all_switches_with_uniform_and_segment_per(self):
        for actor in ('mlp', 'drive'):
            for critic in ('mlp', 'drive'):
                for per in (False, True):
                    with self.subTest(actor=actor, critic=critic, per=per):
                        self.run_training(actor, critic, per)

    def test_independent_critic_widths_and_actor_checkpoint(self):
        from pufferlib.pufferl import load_fasttd3_policy
        for widths in ((16, 32), (16, 0), (0, 32)):
            with self.subTest(critic_width=widths):
                checkpoint = self.run_training('drive', 'drive', True, critic_width=widths)
                self.assertEqual(checkpoint['actor_state_dict']['encoder.ego_encoder.0.weight'].shape[0], 8)
                for prefix in ('qnet1', 'qnet2'):
                    key = prefix + '.encoder.ego_encoder.0.weight'
                    self.assertEqual(checkpoint['qnet_state_dict'][key].shape[0], widths[0] or 8)
                    self.assertEqual(checkpoint['qnet_target_state_dict'][key].shape,
                                     checkpoint['qnet_state_dict'][key].shape)
                actor, _ = networks()
                actor.load_state_dict(checkpoint['actor_state_dict'])
                with tempfile.TemporaryDirectory() as directory:
                    path = str(Path(directory) / 'model.pt')
                    torch.save(checkpoint, path)
                    loaded, transform = load_fasttd3_policy(
                        {'train': {'device': 'cpu'}, 'load_model_path': path, 'load_id': None}, FakeVecEnv())
                raw = observations()
                torch.testing.assert_close(loaded(transform(raw)), actor(raw))

    def test_per_without_beta(self):
        self.run_training('drive', 'drive', True, beta=False)

    @unittest.skipUnless(os.environ.get('FASTTD3_CUDA_TESTS') == '1' and torch.cuda.is_available(),
                         'Set FASTTD3_CUDA_TESTS=1 to run CUDA/BF16/compile integration checks')
    def test_cuda_bf16_and_compile(self):
        for compile in (False, True):
            for actor in ('mlp', 'drive'):
                for critic in ('mlp', 'drive'):
                    with self.subTest(actor=actor, critic=critic, compile=compile):
                        self.run_training(actor, critic, True, device='cuda', compile=compile)


if __name__ == '__main__':
    unittest.main()
