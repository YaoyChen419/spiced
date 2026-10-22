"""Recurrent interfaces: SPICED zero-state training and ft-per compatibility."""
import copy
import unittest
from types import SimpleNamespace

import torch
from torch import nn
from tensordict import TensorDict

from pufferlib.fast_td3_recurrent import (
    ObservationMemory, RecurrentActor, RecurrentCritic,
    recurrent_action,
)
from pufferlib.fast_td3_utils import PrioritizedReplay
from pufferlib.models import LSTMWrapper


def batch(count=3, length=4):
    return TensorDict({
        'observations': torch.empty(count * length, 3),
        'actions': torch.empty(count * length, 2),
        'next': {'observations': torch.empty(count * length, 3),
                 'rewards': torch.empty(count * length),
                 'dones': torch.empty(count * length, dtype=torch.long),
                 'truncations': torch.empty(count * length, dtype=torch.long),
                 'effective_n_steps': torch.empty(count * length, dtype=torch.long)},
    }, batch_size=[count * length])


def networks():
    actor = RecurrentActor(n_obs=3, n_act=2, num_envs=3, init_scale=.01,
                           hidden_dim=16, device='cpu')
    critic = RecurrentCritic(n_obs=3, n_act=2, hidden_dim=32, num_atoms=11,
                             v_min=-5., v_max=5., sim_type='', sim_dimension=8,
                             seq_len=8, device='cpu')
    return actor, critic


class IdentityPolicy(nn.Module):
    is_continuous = True

    def encode_observations(self, x, state=None):
        return x

    def decode_actions(self, x):
        return x, x.sum(-1, keepdim=True)


class RecurrentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(4)

    def test_spiced_sequence_and_cell_start_from_zero(self):
        memory = ObservationMemory(nn.Identity(), 3, 'cpu')
        wrapper = LSTMWrapper(SimpleNamespace(single_observation_space=SimpleNamespace(shape=(3,))),
                              IdentityPolicy(), input_size=3, hidden_size=3)
        wrapper.lstm.load_state_dict(memory.lstm.state_dict())
        observations = torch.randn(4, 40, 3)
        actual = memory.sequence(observations)
        expected, _ = wrapper(observations, dict(lstm_h=None, lstm_c=None))
        torch.testing.assert_close(actual.flatten(0, 1), expected)
        state = None
        for t in range(40):
            state = memory.step(observations[:, t], state)
            torch.testing.assert_close(actual[:, t], state[0])
        # A separate training call starts at zero, regardless of preceding calls.
        again = memory.sequence(observations[:, 20:])
        expected, _ = wrapper(observations[:, 20:], dict(lstm_h=None, lstm_c=None))
        torch.testing.assert_close(again.flatten(0, 1), expected)
        self.assertIs(memory.cell.weight_ih, memory.lstm.weight_ih_l0)

    def test_bptt_reaches_first_learning_step(self):
        memory = ObservationMemory(nn.Linear(3, 5), 5, 'cpu')
        observations = torch.randn(2, 4, 3, requires_grad=True)
        memory.sequence(observations)[:, -1].square().sum().backward()
        self.assertGreater(observations.grad[:, 0].abs().sum().item(), 0)
        self.assertGreater(memory.lstm.weight_hh_l0.grad.abs().sum().item(), 0)

    def test_native_ft_per_samples_feed_zero_state_recurrent_networks(self):
        replay = PrioritizedReplay(1, 3, 8, 3, 2, 'cpu', .4, 1e-6, 4)
        for step in range(6):
            for agent in range(3):
                replay.storage['observations'][0, step, agent].fill_(step + 100 * agent)
                replay.storage['next_observations'][0, step, agent].fill_(step + 1 + 100 * agent)
            replay.record(0, step, torch.tensor([True, True, step != 2]),
                          torch.tensor([step % 3 == 1, step == 5, False]))
        sampled, anchors = replay.sample(batch(12, 4), .6)
        data = sampled.to_dict()
        current = data['observations'].reshape(12, 4, 3)
        successors = data['next']['observations'].reshape_as(current)
        data.update(_sequence_length=4, _successor_states=torch.cat((current[:, :1], successors), 1))
        actor, _ = networks()
        with torch.no_grad():
            actions = actor.sequence(data).reshape(12, 4, 2)
            next_actions = actor.sequence(data, successor=True).reshape(12, 4, 2)
            for row, length in enumerate(data['mask'].reshape(12, 4).sum(1).tolist()):
                expected = actor.decode(actor.memory.sequence(current[row:row+1, :length]))
                torch.testing.assert_close(actions[row, :length], expected[0])
                expected_next = actor.decode(actor.memory.sequence(data['_successor_states'][row:row+1, :length+1]))
                torch.testing.assert_close(next_actions[row, :length], expected_next[0, 1:])

    def test_successor_uses_continuing_history_and_target_has_own_memory(self):
        actor, critic = networks()
        target = copy.deepcopy(critic).eval()
        length = 4
        states = torch.randn(3, length + 1, 3)
        data = batch().to_dict()
        data['observations'] = states[:, :-1].flatten(0, 1)
        data['next']['observations'] = states[:, 1:].flatten(0, 1)
        data.update(_sequence_length=length,
                    _successor_states=states)
        with torch.no_grad():
            actual_actions = actor.sequence(data, successor=True).reshape(3, length, 2)
            for row in range(3):
                full = states[row:row+1]
                expected = actor.decode(actor.memory.sequence(full))[:, 1:]
                torch.testing.assert_close(actual_actions[row], expected[0])
            actions = actual_actions.flatten(0, 1)
            logits = target.sequence_values(data, actions, successor=True)
            for row in range(3):
                full = states[row:row+1]
                for q, module in enumerate((target.qnet1, target.qnet2)):
                    features = module.memory.sequence(full)[:, 1:].flatten(0, 1)
                    expected = module.fc_head(module.net(torch.cat((features, actual_actions[row]), -1)))
                    torch.testing.assert_close(logits[q].reshape(3, length, -1)[row], expected)
        self.assertIs(target.qnet1.memory.cell.weight_ih, target.qnet1.memory.lstm.weight_ih_l0)
        self.assertIsNot(target.qnet1.memory.cell.weight_ih, critic.qnet1.memory.cell.weight_ih)
        self.assertIsNot(critic.qnet1.memory.lstm.weight_ih_l0, critic.qnet2.memory.lstm.weight_ih_l0)

    def test_eval_memory_crosses_32_steps_and_only_resets_selected_agents(self):
        actor, _ = networks()
        observations = torch.randn(3, 40, 3)
        state = {}
        with torch.no_grad():
            for t in range(40):
                actions = recurrent_action(actor, observations[:, t], state,
                                           torch.tensor([t == 35, False, False]))
                for row in range(3):
                    start = 35 if row == 0 and t >= 35 else 0
                    expected = actor.decode(actor.memory.sequence(observations[row:row+1, start:t+1])[:, -1])
                    torch.testing.assert_close(actions[row], expected[0])

    def test_native_projection_with_short_terminal_and_timeout_history(self):
        actor, critic = networks()
        states = torch.randn(3, 5, 3)
        states[1:, 3:] = states[1:, 2:3]
        data = batch().to_dict()
        data['observations'] = states[:, :-1].flatten(0, 1)
        data['next']['observations'] = states[:, 1:].flatten(0, 1)
        data.update(_sequence_length=4,
                    _successor_states=states)
        rewards = torch.full((12,), .1)
        discount = torch.full((12,), .99)
        bootstrap = torch.ones(12)
        bootstrap[5] = 0  # True terminal; the other short fragment is a timeout.
        with torch.no_grad():
            actions = actor.sequence(data, successor=True)
            projected = critic.sequence_projection(data, actions, rewards, bootstrap, discount)
            for row, valid in enumerate((4, 2, 2)):
                for t in range(valid):
                    history = states[row:row+1, :t+2]
                    index = row * 4 + t
                    for q, module in enumerate((critic.qnet1, critic.qnet2)):
                        features = module.memory.sequence(history)[:, -1]
                        expected = module.projection(features, actions[index:index+1], rewards[index:index+1],
                                                     bootstrap[index:index+1], discount[index:index+1],
                                                     critic.q_support, critic.device)
                        torch.testing.assert_close(projected[q][index], expected[0])


if __name__ == '__main__':
    unittest.main()
