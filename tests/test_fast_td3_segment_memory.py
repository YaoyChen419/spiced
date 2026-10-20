"""Regression checks for zero-state replay segment boundaries."""
import unittest

import torch
from torch import nn

from pufferlib.fast_td3_recurrent import ObservationMemory, replay_successor_history
from pufferlib.fast_td3_utils import PrioritizedReplay


class SegmentMemoryTests(unittest.TestCase):
    def test_three_step_successor_resets_at_next_segment_origin(self):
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
        self.assertEqual(replay.memory_ends[0, :, 0].nonzero().flatten().tolist(), [31, 63])
        self.assertEqual(replay.memory_ends[0, :, 1].nonzero().flatten().tolist(), [38])
        self.assertFalse(replay.storage['dones'].any())
        self.assertFalse(replay.storage['truncations'].any())
        successors, ends = replay_successor_history(replay, torch.tensor([0]), True)
        history = torch.cat((observations[0:1, :1], successors), 1)
        resets = torch.cat((torch.zeros(1, 1, dtype=torch.bool), ends), 1)
        memory = ObservationMemory(nn.Identity(), 3, 'cpu')
        actual = memory.sequence(history, resets, resets.any(0).nonzero().flatten())
        expected = memory.sequence(observations[0:1, 32:35])
        torch.testing.assert_close(actual[:, 32:35], expected)
        # Ring overwrite clears the old marker, then records the new segment end.
        for t in range(32):
            replay.record(0, t, torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool))
        self.assertTrue(replay.memory_ends[0, 31, 0])
        self.assertFalse(replay.memory_ends[0, 6, 0])
        self.assertTrue(replay.memory_ends[0, 6, 1])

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
