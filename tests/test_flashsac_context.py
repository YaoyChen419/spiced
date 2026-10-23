"""Numerical regression tests for compact FlashSAC recurrent contexts.

Run with: python -m unittest tests.test_flashsac_context -v
No simulator, maps or training run is required.
"""
import copy
from types import SimpleNamespace
import unittest

import gymnasium as gym
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from pufferlib.flashsac_models import SharedDriveLSTM
from pufferlib.flashsac_replay import RecurrentContext, RecurrentReplay, _Query, _Window


def environment():
    return SimpleNamespace(
        ego_features=7, max_partner_objects=3, partner_features=4,
        max_road_objects=4, road_features=5,
        single_observation_space=gym.spaces.Box(-1, 1, (39,), np.float32),
        single_action_space=gym.spaces.Box(-1, 1, (3,), np.float32))


def observations(count, device='cpu'):
    values = torch.randn(count, 39, device=device)
    # Drive's categorical road feature must remain in [0, 6].
    values[:, 19:].reshape(count, 4, 5)[:, :, -1] = 0
    return values


def expanded_context(queries, horizon=32):
    """The pre-optimization implementation, with one sequence per query."""
    sequences = []
    for query in queries:
        start = query.prefix_end // horizon * horizon
        sequences.append(torch.stack([
            *query.window.observations[start:query.prefix_end], query.observation]))
    values = pad_sequence(sequences, batch_first=True)
    return RecurrentContext(values,
        torch.tensor([len(seq) for seq in sequences], device=values.device),
        torch.arange(len(queries), device=values.device))


class CompactContextTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        # Check FP32 equivalence without batch-shape-dependent TF32 rounding.
        cudnn_tf32 = torch.backends.cudnn.allow_tf32
        matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        self.addCleanup(setattr, torch.backends.cudnn, 'allow_tf32', cudnn_tf32)
        self.addCleanup(setattr, torch.backends.cuda.matmul, 'allow_tf32', matmul_tf32)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    def test_complete_segments_and_duplicate_samples(self):
        queries = []
        for agent in range(64):
            window = _Window(0, list(observations(32)), agent)
            queries.extend(_Query(obs, window, t, True)
                           for t, obs in enumerate(window.observations))
        context = RecurrentContext.pack(queries, 32)
        self.assertEqual(tuple(context.observations.shape), (64, 32, 39))
        self.assertEqual(len(context.lengths), 2048)
        self.assertEqual(context.observations.numel() * 32,
                         expanded_context(queries).observations.numel())
        repeated = RecurrentContext.pack(queries + queries[:32], 32)
        self.assertEqual(repeated.observations.shape[0], 64)
        torch.testing.assert_close(repeated.query_rows[-32:], context.query_rows[:32])

    def _check_forward_and_gradients(self, device, amp=False):
        # Same agent/collection values deliberately appear in distinct windows:
        # only the actual window object and memory fragment can identify a group.
        windows = [_Window(0, list(observations(70, device)), 0) for _ in range(2)]
        queries = [_Query(window.observations[t], window, t, True)
                   for window in windows for t in (31, 0, 12, 31, 32, 35, 63, 64, 69)]
        # A final observation at an existing position must NOT merge with it.
        final = _Query(observations(1, device)[0], windows[0], 31, True)
        boundary_final = _Query(observations(1, device)[0], windows[0], 32, True)
        queries += [final, final, boundary_final]
        first, second = queries[:11], queries[11:]
        compact = RecurrentContext.concatenate(
            RecurrentContext.pack(first, 32), RecurrentContext.pack(second, 32)).to(device)
        expanded = expanded_context(queries)
        model = SharedDriveLSTM(environment(),
            dict(input_size=8, hidden_size=16), dict(input_size=16, hidden_size=16)).to(device)
        reference = copy.deepcopy(model)
        # Each sampled row keeps its original order/multiplicity and loss weight.
        weights = torch.randn(len(queries), 16, device=device)
        raw = torch.stack([query.observation for query in queries])
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
            actual, _ = model.training_features(raw, compact.state())
            expected, _ = reference.training_features(raw, expanded.state())
            loss = (actual * weights).sum()
            reference_loss = (expected * weights).sum()
        atol, rtol = (4e-3, 3e-2) if amp else (2e-5, 2e-4)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        loss.backward()
        reference_loss.backward()
        for (name, parameter), (_, baseline) in zip(model.named_parameters(), reference.named_parameters()):
            self.assertIsNotNone(parameter.grad, name)
            torch.testing.assert_close(parameter.grad, baseline.grad, atol=atol, rtol=rtol,
                                       msg=lambda message: f'{name}: {message}')

    def test_cpu_outputs_and_gradients(self):
        self._check_forward_and_gradients('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_outputs_and_gradients(self):
        self._check_forward_and_gradients('cuda')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_amp_outputs_and_gradients(self):
        # The training recipe uses AMP and allows TF32.
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        self._check_forward_and_gradients('cuda', amp=True)

    def test_unresolved_bootstrap_rejected(self):
        query = _Query(observations(1)[0], _Window(0), 0, False)
        with self.assertRaisesRegex(RuntimeError, 'not been resolved'):
            RecurrentContext.pack([query], 32)

    def test_replay_aliases_only_live_next_observations(self):
        cfg = dict(buffer_max_length=128, buffer_min_length=1,
                   sample_batch_size=32, n_step=3, gamma=0.99, buffer_device_type='cpu')
        replay = RecurrentReplay(environment(), 1, cfg, 32)
        stream = observations(12).numpy()
        final_observation = observations(1).numpy()[0]
        for t in range(9):
            reset = t == 4
            replay.add(dict(agent_ids=np.array([0]), collection_id=np.array([int(t >= 6)]),
                memory_start=np.array([t in (0, 6)]), observation=stream[t:t+1],
                next_observation=(final_observation if reset else stream[t+1])[None],
                action=np.zeros((1, 3), np.float32), reward=np.array([1], np.float32),
                terminated=np.array([False]), truncated=np.array([reset]),
                valid=np.array([True]), reset=np.array([reset])))
        records = replay._records[:len(replay)]
        live_next = records[0].next
        self.assertIs(live_next.observation, live_next.window.observations[live_next.prefix_end])
        torch.testing.assert_close(live_next.observation, torch.from_numpy(stream[3]))
        # n-step endpoints for starts 2, 3 and 4 all end at the truncation.
        for record in records[2:5]:
            torch.testing.assert_close(record.next.observation, torch.from_numpy(final_observation))
            self.assertIsNot(record.next.observation,
                             record.next.window.observations[record.next.prefix_end])
        # An in-flight next query follows the actual new collection boundary.
        self.assertEqual(records[5].current.window.collection_id, 0)
        self.assertEqual(records[5].next.window.collection_id, 1)
        sample = replay.sample(np.arange(len(replay)))
        for context, queries in ((sample.current, [record.current for record in records]),
                                 (sample.next, [record.next for record in records])):
            expanded = expanded_context(queries)
            for row, length in enumerate(context.lengths.tolist()):
                torch.testing.assert_close(
                    context.observations[context.query_rows[row], :length],
                    expanded.observations[row, :length])


if __name__ == '__main__':
    unittest.main()
