"""Regression checks for zero-state replay segment boundaries."""
import unittest

import torch
from torch import nn

from pufferlib.fast_td3_recurrent import (
    ObservationMemory, RecurrentActor, RecurrentCritic, replay_successor_history,
)
from pufferlib.fast_td3_utils import PrioritizedReplay


class SegmentMemoryTests(unittest.TestCase):
    def test_spiced_width_preserves_encoder_and_head_widths(self):
        actor = RecurrentActor(n_obs=3, n_act=2, num_envs=1, hidden_dim=512,
                               init_scale=.01, device='cpu')
        critic = RecurrentCritic(n_obs=3, n_act=2, hidden_dim=1024, num_atoms=101,
                                 v_min=-250., v_max=250., sim_type='',
                                 sim_dimension=64, seq_len=8, device='cpu')
        self.assertEqual(actor.memory.hidden_size, 256)
        self.assertEqual(actor.memory.encoder[2].out_features, 256)
        self.assertEqual(actor.fc_head[0].out_features, 128)
        for q in (critic.qnet1, critic.qnet2):
            self.assertEqual(q.memory.encoder[0].out_features, 512)
            self.assertEqual(q.memory.lstm.input_size, 512)
            self.assertEqual(q.memory.lstm.hidden_size, 256)
            self.assertEqual(q.net[0].in_features, 256 + 2)
            self.assertEqual(q.net[0].out_features, 1024)
            self.assertEqual(q.fc_head[0].out_features, 256)
            self.assertEqual(q.fc_head[2].out_features, 101)
            self.assertIs(q.memory.cell.weight_ih, q.memory.lstm.weight_ih_l0)
        self.assertIsNot(critic.qnet1.memory.lstm.weight_ih_l0,
                         critic.qnet2.memory.lstm.weight_ih_l0)

    def test_distinct_encoder_and_memory_width_matches_spiced_wrapper(self):
        import copy
        from types import SimpleNamespace
        from pufferlib.models import LSTMWrapper

        class EncodedPolicy(nn.Module):
            is_continuous = True

            def __init__(self, encoder):
                super().__init__()
                self.encoder = encoder

            def encode_observations(self, x, state=None):
                return self.encoder(x)

            def decode_actions(self, x):
                return x, x.sum(-1, keepdim=True)

        memory = ObservationMemory(nn.Linear(3, 5), 7, 'cpu', input_size=5)
        wrapper = LSTMWrapper(
            SimpleNamespace(single_observation_space=SimpleNamespace(shape=(3,))),
            EncodedPolicy(copy.deepcopy(memory.encoder)), input_size=5, hidden_size=7)
        wrapper.policy.encoder.load_state_dict(memory.encoder.state_dict())
        wrapper.lstm.load_state_dict(memory.lstm.state_dict())
        observations = torch.randn(2, 40, 3)
        actual = memory.sequence(observations)
        expected, _ = wrapper(observations, dict(lstm_h=None, lstm_c=None))
        torch.testing.assert_close(actual.flatten(0, 1), expected)
        state = None
        for t in range(40):
            state = memory.step(observations[:, t], state)
            torch.testing.assert_close(state[0], actual[:, t])

    def test_three_step_successor_continues_across_replay_segment_origin(self):
        torch.manual_seed(42)
        replay = PrioritizedReplay(1, 2, 64, 3, 1, 'cpu', .4, 1e-6,
                                   length=32, n_steps=3, track_memory=True)
        observations = torch.randn(2, 65, 3)
        for t in range(64):
            replay.storage['observations'][0, t] = observations[:, t]
            replay.storage['next_observations'][0, t] = observations[:, t+1]
            # Agent 1 starts a new segment after an earlier environment boundary.
            replay.record(0, t, torch.ones(2, dtype=torch.bool),
                          torch.tensor([False, t == 6]))
        self.assertFalse(replay.memory_ends.any())
        self.assertFalse(replay.storage['dones'].any())
        self.assertFalse(replay.storage['truncations'].any())
        successors, ends = replay_successor_history(replay, torch.tensor([0]), True)
        history = torch.cat((observations[0:1, :1], successors), 1)
        resets = torch.cat((torch.zeros(1, 1, dtype=torch.bool), ends), 1)
        memory = ObservationMemory(nn.Identity(), 3, 'cpu')
        actual = memory.sequence(history, resets, resets.any(0).nonzero().flatten())
        expected = memory.sequence(observations[0:1, :35])
        torch.testing.assert_close(actual[:, 32:35], expected[:, 32:35])
        # Replay/BPTT cuts never introduce collector memory resets, even on wrap.
        for t in range(32):
            replay.record(0, t, torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool))
        self.assertFalse(replay.memory_ends.any())

    def test_terminal_and_timeout_do_not_reset_final_observation_history(self):
        for n_steps in (1, 3):
            replay = PrioritizedReplay(1, 2, 64, 3, 1, 'cpu', .4, 1e-6,
                                       length=32, n_steps=n_steps, track_memory=True)
            for t in range(32):
                replay.storage['dones'][0, t] = int(t == 31)
                replay.storage['truncations'][0, t, 1] = int(t == 31)
                replay.record(0, t, torch.ones(2, dtype=torch.bool),
                              torch.full((2,), t == 31))
            self.assertFalse(replay.memory_ends.any())
            replay.end_memory(0, 31)
            self.assertFalse(replay.memory_ends.any())
            self.assertEqual(replay.storage['dones'].sum().item(), 2)
            self.assertEqual(replay.storage['truncations'].sum().item(), 1)

    def test_nonrecurrent_segments_keep_existing_bookkeeping(self):
        replay = PrioritizedReplay(1, 1, 64, 3, 1, 'cpu', .4, 1e-6, length=32)
        for t in range(64):
            replay.record(0, t, torch.tensor([True]), torch.tensor([False]))
        self.assertIsNone(replay.memory_ends)
        self.assertEqual(replay.valid_count, 2)
        self.assertEqual(replay.segment_lengths[0, [0, 32], 0].tolist(), [32, 32])


if __name__ == '__main__':
    unittest.main()
