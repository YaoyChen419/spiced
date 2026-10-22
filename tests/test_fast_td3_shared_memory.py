"""Shared recurrent Drive: gradient ownership, target independence and real updates."""
import copy
from pathlib import Path
import tempfile
from unittest import mock
import unittest

import torch
from torch.nn import functional as F

from pufferlib.fast_td3_recurrent import SharedRecurrentActor, SharedRecurrentCritic, recurrent_action
from pufferlib.pufferl import load_config, load_fasttd3_policy
import tests.test_fast_td3_drive_encoder as fixtures


def models():
    actor = SharedRecurrentActor(n_obs=47, n_act=3, num_envs=8, init_scale=.01,
                                 hidden_dim=32, device='cpu', encoder_kwargs=fixtures.ENCODER)
    kwargs = dict(n_obs=47, n_act=3, num_atoms=11, v_min=-5., v_max=5.,
                  hidden_dim=64, sim_type='', sim_dimension=8, seq_len=8,
                  device='cpu', encoder_kwargs=fixtures.ENCODER)
    critic = SharedRecurrentCritic(**kwargs, encoder=actor.encoder, memory=actor.memory)
    target = SharedRecurrentCritic(**kwargs)
    target.load_state_dict(critic.state_dict())
    return actor, critic, target


class SharedMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_shared_ownership_and_critic_only_backbone_updates(self):
        actor, critic, target = models()
        self.assertIs(actor.encoder, critic.encoder)
        self.assertIs(actor.memory, critic.memory)
        self.assertIsNot(critic.encoder, target.encoder)
        self.assertIsNot(critic.memory, target.memory)
        qids = {id(p) for p in critic.parameters()}
        policy_parameters = list(actor.policy_parameters())
        self.assertFalse(qids & {id(p) for p in policy_parameters})
        self.assertNotEqual(critic.qnet1.net[0].weight.data_ptr(),
                            critic.qnet2.net[0].weight.data_ptr())
        data = dict(observations=fixtures.observations(8), _sequence_length=4)
        qopt = torch.optim.AdamW(critic.parameters(), lr=1e-3)
        aopt = torch.optim.AdamW(policy_parameters, lr=1e-3)
        before = actor.encoder.ego_encoder[0].weight.detach().clone()
        before_memory = actor.memory.lstm.weight_hh_l0.detach().clone()
        target_before = copy.deepcopy(target.state_dict())
        features = critic.sequence_features(data)
        q1, q2 = critic(features, torch.randn(8, 3))
        loss = F.cross_entropy(q1, torch.arange(8) % 11) + F.cross_entropy(q2, torch.arange(8) % 11)
        qopt.zero_grad(set_to_none=True)
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in actor.encoder.parameters()))
        qopt.step()
        self.assertFalse(torch.equal(before, actor.encoder.ego_encoder[0].weight))
        self.assertFalse(torch.equal(before_memory, actor.memory.lstm.weight_hh_l0))
        qopt.zero_grad(set_to_none=True)
        critic.requires_grad_(False)
        frozen = copy.deepcopy(critic.state_dict())
        head_before = actor.fc_mu[0].weight.detach().clone()
        with torch.no_grad():
            features = critic.sequence_features(data)
        actions = actor.decode(features)
        q1, q2 = critic(features, actions)
        loss = -critic.get_value(F.softmax(q1, -1)).mean()
        aopt.zero_grad(set_to_none=True)
        loss.backward()
        self.assertGreater(actor.fc_mu[0].weight.grad.abs().sum(), 0)
        self.assertTrue(all(p.grad is None for p in critic.parameters()))
        aopt.step()
        self.assertFalse(torch.equal(head_before, actor.fc_mu[0].weight))
        for key, value in frozen.items():
            torch.testing.assert_close(critic.state_dict()[key], value, rtol=0, atol=0)
        for key, value in target_before.items():
            torch.testing.assert_close(target.state_dict()[key], value, rtol=0, atol=0)

    def test_history_changes_q_with_identical_current_observation(self):
        actor, critic, target = models()
        states = fixtures.observations(8).reshape(2, 4, 47)
        states[1] = states[0]
        states[1, 0, :5] += 2
        data = dict(observations=states.flatten(0, 1), _sequence_length=4)
        features = critic.sequence_features(data).reshape(2, 4, -1)
        self.assertFalse(torch.allclose(features[0, -1], features[1, -1]))
        q1, q2 = critic(features[:, -1], torch.zeros(2, 3))
        self.assertFalse(torch.allclose(q1[0], q1[1]))
        self.assertFalse(torch.allclose(q2[0], q2[1]))
        # Same shared memory weights for online step collection and sequence learning.
        memory, outputs = None, []
        for step in range(4):
            action, memory = actor(states[:, step], memory)
            outputs.append(action)
        expected = actor.sequence(data).reshape(2, 4, 3)
        torch.testing.assert_close(expected, torch.stack(outputs, 1), atol=1e-6, rtol=1e-5)

    def test_target_final_branch_does_not_leak_into_following_history(self):
        actor, critic, target = models()
        states = fixtures.observations(8)[:3].unsqueeze(0)
        finals = states.clone()
        finals[:, 1, :5] += 1
        data = dict(observations=states[:, :2].flatten(0, 1), _sequence_length=2,
                    _successor_states=states, _successor_final_states=finals,
                    _successor_indices=torch.tensor([[1, 2]]),
                    _successor_memory_resets=torch.zeros(1, 3, dtype=torch.bool),
                    _successor_reset_steps=torch.tensor([1]),
                    _successor_branches=torch.tensor([[False, True, False]]))
        actual = target.sequence_features(data, successor=True)
        first = target.memory.step(target.encoder(states[:, 0]))
        final_h, _ = target.memory.step(target.encoder(finals[:, 1]), first)
        carry = target.memory.step(target.encoder(states[:, 1]), first)
        next_h, _ = target.memory.step(target.encoder(states[:, 2]), carry)
        torch.testing.assert_close(actual, torch.cat((final_h, next_h)), atol=1e-6, rtol=1e-5)
        changed = dict(data, _successor_final_states=finals.clone())
        changed['_successor_final_states'][:, 1, :5] += 3
        other = target.sequence_features(changed, successor=True)
        self.assertFalse(torch.allclose(actual[0], other[0]))
        torch.testing.assert_close(actual[1], other[1], rtol=0, atol=0)

    def test_actual_updates_uniform_per_beta_and_target_ema(self):
        for per, beta in ((False, True), (True, True), (True, False)):
            with self.subTest(per=per, beta=beta):
                fixtures.TestTrainingIntegration().run_training(
                    'drive', 'drive', per, beta=beta, recurrent=True, shared=True)

    def test_shared_checkpoint_actor_reload(self):
        checkpoint = fixtures.TestTrainingIntegration().run_training(
            'drive', 'drive', True, recurrent=True, shared=True)
        self.assertTrue(checkpoint['args']['shared_drive_memory'])
        for key, value in checkpoint['actor_state_dict'].items():
            if key.startswith(('encoder.', 'memory.')):
                torch.testing.assert_close(value, checkpoint['qnet_state_dict'][key], rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pt'
            torch.save(checkpoint, path)
            with mock.patch('sys.argv', ['test']):
                config = load_config('puffer_drive')
            config['train']['device'] = 'cpu'
            config['load_model_path'] = str(path)
            actor, normalizer = load_fasttd3_policy(config, fixtures.FakeVecEnv(), 'puffer_drive')
        self.assertIsInstance(actor, SharedRecurrentActor)
        for key, value in actor.state_dict().items():
            torch.testing.assert_close(value, checkpoint['actor_state_dict'][key], rtol=0, atol=0)
        with torch.no_grad():
            self.assertTrue(torch.isfinite(recurrent_action(actor, fixtures.observations(8), {})).all())

    def test_mismatched_shared_widths_rejected(self):
        import pufferlib
        with self.assertRaisesRegex(pufferlib.APIUsageError, 'identical encoder widths'):
            fixtures.TestTrainingIntegration().run_training(
                'drive', 'drive', True, recurrent=True, shared=True, critic_width=(4, 16))
