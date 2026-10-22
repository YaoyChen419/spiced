"""Drive/recurrent integration: actual updates, raw categories and saved policies."""
from pathlib import Path
import tempfile
from unittest import mock
import unittest

import torch

from pufferlib.fast_td3_recurrent import RecurrentActor
from pufferlib.pufferl import load_config, load_fasttd3_policy
import tests.test_fast_td3_drive_encoder as fixtures


class DriveLSTMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_recurrent_training_all_encoder_and_replay_combinations(self):
        runner = fixtures.TestTrainingIntegration()
        for actor in ('drive', 'mlp'):
            for critic in ('drive', 'mlp'):
                for per in (False, True):
                    with self.subTest(actor=actor, critic=critic, per=per):
                        runner.run_training(actor, critic, per, recurrent=True)

    def test_drive_recurrence_without_importance_correction(self):
        fixtures.TestTrainingIntegration().run_training(
            'drive', 'drive', True, beta=False, recurrent=True)

    def test_cell_sequence_equivalence_and_encoder_gradient(self):
        actor = RecurrentActor(47, 3, 8, .01, 32, device='cpu',
                               encoder_kwargs=fixtures.ENCODER)
        states = fixtures.observations(8).reshape(2, 4, 47)
        data = dict(observations=states.flatten(0, 1), _sequence_length=4)
        sequence = actor.sequence(data).reshape(2, 4, 3)
        memory = None
        outputs = []
        for step in range(4):
            action, memory = actor(states[:, step], memory)
            outputs.append(action)
        torch.testing.assert_close(sequence, torch.stack(outputs, 1), atol=1e-6, rtol=1e-5)
        sequence.square().sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in actor.encoder.parameters()))
        self.assertGreater(actor.encoder.ego_encoder[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(actor.memory.lstm.weight_hh_l0.grad.abs().sum().item(), 0)

    def test_recurrent_drive_checkpoint_loader(self):
        checkpoint = fixtures.TestTrainingIntegration().run_training(
            'drive', 'drive', True, recurrent=True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pt'
            torch.save(checkpoint, path)
            with mock.patch('sys.argv', ['test']):
                config = load_config('puffer_drive')
            config['train']['device'] = 'cpu'
            config['load_model_path'] = str(path)
            actor, normalizer = load_fasttd3_policy(config, fixtures.FakeVecEnv(), 'puffer_drive')
        self.assertIsInstance(actor, RecurrentActor)
        self.assertIsInstance(normalizer, torch.nn.Identity)
        self.assertEqual(actor.encoder.hidden_size, 16)
        for name, parameter in actor.state_dict().items():
            torch.testing.assert_close(parameter, checkpoint['actor_state_dict'][name])
