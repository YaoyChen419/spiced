"""Regression coverage for Actor delay and original-SPiCED memory semantics."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from tensordict import TensorDict

from pufferlib.fast_td3_recurrent import RecurrentActor, replay_successor_history
from pufferlib.fast_td3_utils import PrioritizedReplay
from pufferlib.models import LSTMWrapper


def output_batch(length, count=6):
    return TensorDict(dict(observations=torch.empty(count*length, 3),
                           actions=torch.empty(count*length, 2),
                           next=dict(observations=torch.empty(count*length, 3),
                                     rewards=torch.empty(count*length),
                                     dones=torch.empty(count*length, dtype=torch.long),
                                     truncations=torch.empty(count*length, dtype=torch.long),
                                     effective_n_steps=torch.empty(count*length, dtype=torch.long))),
                      batch_size=[count*length])


class EchoPolicy(nn.Module):
    is_continuous = True
    def encode_observations(self, x, state=None):
        return x
    def decode_actions(self, x):
        return x, x.sum(-1, keepdim=True)


class SpicedLifecycleTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_production_actor_delay_persists_across_blocks(self):
        tree = ast.parse((Path(__file__).resolve().parents[1] / 'pufferlib/fast_td3_train.py').read_text())
        train = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'train')
        count = next(n for n in ast.walk(train) if isinstance(n, ast.AugAssign)
                     and isinstance(n.target, ast.Name) and n.target.id == 'critic_updates')
        due = next(n for n in ast.walk(train) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'update_actor' for t in n.targets))
        code = compile(ast.Module(body=[count, due], type_ignores=[]), '<production Actor delay>', 'exec')
        for updates, frequency in ((64, 2), (16, 1), (3, 2), (2, 4), (1, 2), (1, 3)):
            scope = dict(critic_updates=0, args=SimpleNamespace(policy_frequency=frequency))
            actual = []
            for block in range(5):
                for i in range(updates):
                    scope.update(i=i, global_step=100 + block * 128)
                    exec(code, scope)
                    if scope['update_actor']:
                        actual.append(scope['critic_updates'])
            self.assertEqual(actual, list(range(frequency, updates*5+1, frequency)))

    def test_episode_and_dead_slots_preserve_context_but_not_loss(self):
        replay = PrioritizedReplay(1, 1, 64, 3, 2, 'cpu', .4, 1e-6, 32,
                                   track_memory=True, keep_episode_memory=True)
        observations = torch.randn(1, 32, 3)
        expected_mask = []
        for t in range(32):
            valid = t not in (5, 6, 7, 8)
            replay.storage['observations'][0, t, 0] = observations[0, t]
            replay.record(0, t, torch.tensor([valid]), torch.tensor([t in (4, 8, 19)]))
            expected_mask.append(valid)
            if t < 31:
                self.assertEqual(replay.valid_count, 0)
        self.assertEqual(replay.valid_count, 1)
        sampled, _ = replay.sample(output_batch(32, 1), .4)
        torch.testing.assert_close(sampled['observations'].reshape(1, 32, 3), observations)
        self.assertEqual(sampled['mask'].tolist(), expected_mask)
        self.assertFalse(replay.memory_ends.any())
        actor = RecurrentActor(n_obs=3, n_act=2, num_envs=1, hidden_dim=6,
                               init_scale=.01, device='cpu')
        wrapper = LSTMWrapper(SimpleNamespace(single_observation_space=SimpleNamespace(shape=(3,))),
                              EchoPolicy(), input_size=3, hidden_size=3)
        wrapper.lstm.load_state_dict(actor.memory.lstm.state_dict())
        embedded = actor.memory.encoder(observations.flatten(0, 1)).reshape(1, 32, 3)
        expected, _ = wrapper(embedded, dict(lstm_h=None, lstm_c=None))
        torch.testing.assert_close(actor.memory.sequence(observations).flatten(0, 1), expected)

    def test_all_invalid_segments_are_not_published(self):
        replay = PrioritizedReplay(1, 1, 8, 3, 2, 'cpu', .4, 1e-6, 4,
                                   track_memory=True, keep_episode_memory=True)
        for t in range(8):
            replay.record(0, t, torch.tensor([False]), torch.tensor([t == 2]))
        self.assertEqual(replay.valid_count, 0)
        self.assertFalse(replay.ready.any())
        self.assertEqual(replay.lengths.sum().item(), 0)

    def test_successor_actions_match_independent_history_with_episode_and_window_boundaries(self):
        checks = 0
        for steps in (1, 3, 8):
            for alpha in (0., .4):
                with self.subTest(steps=steps, alpha=alpha):
                    replay = PrioritizedReplay(1, 2, 8, 3, 2, 'cpu', alpha, 1e-6,
                                               4, n_steps=steps, track_memory=True,
                                               keep_episode_memory=True)
                    actor = RecurrentActor(n_obs=3, n_act=2, num_envs=2, hidden_dim=16,
                                           init_scale=.01, device='cpu')
                    observations = torch.randn(2, 41, 3)
                    finals = observations[:, 1:].clone()
                    ledger, cuts = {}, set()
                    for t in range(40):
                        valid = torch.tensor([(t+a) % 9 not in (5, 6) for a in range(2)])
                        done = torch.tensor([(t+a) % 7 == 4 for a in range(2)])
                        timeout = torch.tensor([(t+a) % 11 == 7 for a in range(2)])
                        end = done | timeout
                        finals[:, t] += end[:, None] * 2
                        slot = t % 8
                        replay.storage['observations'][0, slot] = observations[:, t]
                        replay.storage['next_observations'][0, slot] = finals[:, t]
                        replay.storage['rewards'][0, slot] = .2
                        replay.storage['dones'][0, slot] = end.long()
                        replay.storage['truncations'][0, slot] = timeout.long()
                        replay.record(0, slot, valid, end)
                        for a in range(2):
                            ledger[a, t] = bool(valid[a]), bool(end[a])
                        if t % 6 == 3:
                            replay.end_memory(0, slot)
                            cuts.add(t)
                        if not replay.valid_count or t % 3:
                            continue
                        sampled, anchors = replay.sample(output_batch(4), .4)
                        future, resets, terminal_states, branches = replay_successor_history(replay, anchors, True)
                        data = sampled.to_dict()
                        current = data['observations'].reshape(-1, 4, 3)
                        data.update(_sequence_length=4,
                                    _successor_states=torch.cat((current[:, :1], future), 1),
                                    _successor_final_states=torch.cat((current[:, :1], terminal_states), 1),
                                    _successor_memory_resets=torch.cat((torch.zeros_like(resets[:, :1]), resets), 1),
                                    _successor_branches=torch.cat((torch.zeros_like(branches[:, :1]), branches), 1),
                                    _successor_indices=torch.arange(4)[None, :]+data['next']['effective_n_steps'].reshape(-1, 4))
                        data['_successor_reset_steps'] = (data['_successor_memory_resets'] | data['_successor_branches']).any(0).nonzero().flatten()
                        with torch.no_grad():
                            actual = actor.sequence(data, successor=True).reshape(-1, 4, 2)
                            for row, anchor in enumerate(anchors.tolist()):
                                a, slot_start = anchor % 2, anchor // 2 % 8
                                start = t - (t-slot_start) % 8
                                for position in range(4):
                                    flat = row*4+position
                                    if not data['mask'][flat]:
                                        continue
                                    last = start+position+int(data['next']['effective_n_steps'][flat])-1
                                    state = None
                                    for when in range(start, last+1):
                                        if when-1 in cuts:
                                            state = None
                                        state = actor.memory.step(observations[a:a+1, when], state)
                                    if not ledger[a, last][1] and last in cuts:
                                        state = None
                                    expected_state = actor.memory.step(finals[a:a+1, last], state)
                                    expected = actor.decode(expected_state[0])
                                    torch.testing.assert_close(actual[row, position], expected[0], atol=2e-6, rtol=2e-5)
                                    # TD rewards must still stop at actual episode boundaries.
                                    k = 0
                                    for when in range(start+position, min(t+1, start+position+steps)):
                                        if not ledger[a, when][0]:
                                            break
                                        k += 1
                                        if ledger[a, when][1]:
                                            break
                                    self.assertEqual(int(data['next']['effective_n_steps'][flat]), k)
                                    checks += 1
        self.assertGreater(checks, 200)

    def test_standard_evaluators_do_not_apply_episode_resets(self):
        root = Path(__file__).resolve().parents[1]
        for filename in ('pufferlib/pufferl.py', 'pufferlib/ocean/benchmark/evaluator.py'):
            tree = ast.parse((root / filename).read_text())
            calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Name) and n.func.id == 'recurrent_action']
            self.assertTrue(calls)
            self.assertTrue(all(len(call.args) == 3 for call in calls))


if __name__ == '__main__':
    unittest.main()
