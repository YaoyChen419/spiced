"""Numerical and execution-count guards for semantics-preserving computation reuse."""
import unittest

import torch
from tensordict import TensorDict

from pufferlib.fast_dsac.config import BaseArgs
from pufferlib.fast_dsac.learner import build_fastdsac
from pufferlib.fast_dsac.per_computation import critic_means
from pufferlib.fast_dsac.recurrent_replay import RecurrentReplay
from pufferlib.observation_memory import build_drive_memory


class FastDSACComputation(unittest.TestCase):
    def test_actor_step_skips_q_std_and_q_parameter_backward(self):
        args = BaseArgs(cuda=False, amp=False, compile=False, obs_normalization=False,
                        num_envs=2, actor_hidden_dim=16, critic_hidden_dim=32)
        learner = build_fastdsac(args, 7, 3, "cpu")
        calls, backwards = [], []
        head_hook = learner.qnet.qnet1.std.register_forward_pre_hook(lambda *unused: calls.append(1))
        parameter = next(learner.qnet.parameters())
        grad_hook = parameter.register_post_accumulate_grad_hook(lambda *unused: backwards.append(1))
        data = TensorDict({"observations": torch.randn(2, 7), "actions": torch.randn(2, 3),
                           "next": {"observations": torch.randn(2, 7), "rewards": torch.ones(2),
                                    "dones": torch.zeros(2, dtype=torch.long),
                                    "truncations": torch.zeros(2, dtype=torch.long),
                                    "effective_n_steps": torch.ones(2, dtype=torch.long)}}, batch_size=[2])
        try:
            logs = learner.update(data, 12, 1)
        finally:
            head_hook.remove()
            grad_hook.remove()
        self.assertEqual(len(calls), 1)  # Q loss only; Actor loss uses means.
        self.assertEqual(len(backwards), 1)
        self.assertTrue(all(p.requires_grad for p in learner.qnet.parameters()))
        self.assertTrue(torch.isfinite(logs["actor_loss"]))
        self.assertIsNotNone(learner.log_alpha.grad)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in learner.actor.parameters() if p.grad is not None), 0)

    def test_mean_only_q_preserves_values_and_action_derivatives(self):
        args = BaseArgs(cuda=False, amp=False, compile=False, obs_normalization=False,
                        actor_hidden_dim=16, critic_hidden_dim=32)
        learner = build_fastdsac(args, 7, 3, "cpu")
        observations, actions = torch.randn(3, 7), torch.randn(3, 3, requires_grad=True)
        (first, _), (second, _) = learner.qnet(observations, actions)
        expected = torch.autograd.grad((first + second).sum(), actions)[0]
        means = critic_means(learner.qnet, observations, actions)
        torch.testing.assert_close(means[0], first, rtol=0, atol=0)
        torch.testing.assert_close(means[1], second, rtol=0, atol=0)
        actual = torch.autograd.grad(sum(means).sum(), actions)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_uniform_history_sharing_preserves_timeout_and_window_states(self):
        config = dict(observation_size=1125, ego_features=12, max_partner_objects=31,
                      partner_features=7, max_road_objects=128, road_features=7,
                      input_size=64, hidden_size=256)
        torch.manual_seed(31)
        observations = torch.zeros(5, 1, 1125)
        observations[:, :, :12] = torch.randn(5, 1, 12)
        observations[:, :, 0] = torch.arange(5)[:, None]
        memory = build_drive_memory(config, "cpu")
        for mode in ("ppo_proxy", "final_observation"):
            with self.subTest(timeout=mode):
                replay = RecurrentReplay(1, 4, 1125, 3, .99, "cpu", sequence_length=4,
                                         timeout_bootstrap=mode)
                final = observations[2].clone()
                final[:, 1] += 0.5
                for step in range(4):
                    successor = observations[step + 1]
                    if step == 1:
                        successor = observations[step] if mode == "ppo_proxy" else final
                    packet = TensorDict({"observations": observations[step], "actions": torch.zeros(1, 3),
                                         "next": {"observations": successor, "rewards": torch.zeros(1),
                                                  "dones": torch.tensor([int(step in (1, 2))]),
                                                  "truncations": torch.tensor([int(step == 1)])},
                                         "_collection_step": torch.tensor([step]),
                                         "_memory_window": torch.tensor([0]),
                                         "_memory_position": torch.tensor([step]),
                                         "_memory_end": torch.tensor([step == 3]),
                                         "_timeout_bootstrap": torch.tensor([int(mode == "final_observation")])}, batch_size=[1])
                    replay.extend(packet, torch.tensor([True]))
                batch = replay.sample(32)
                with torch.no_grad():
                    states, state = [], None
                    for observation in observations[:4]:
                        state = memory.step(observation, state)
                        states.append(state)
                    current = memory.sequence(batch.current_history)[batch.current_indices]
                    successor = memory.sequence(batch.successor_history)[batch.successor_indices]
                    for row, step in enumerate(batch.data["observations"][:, 0].long().tolist()):
                        torch.testing.assert_close(current[row], states[step][0][0], atol=2e-6, rtol=2e-5)
                        if step == 0:
                            expected = states[1][0][0]
                        elif step == 1:
                            expected = states[1][0][0] if mode == "ppo_proxy" else memory.step(final, states[1])[0][0]
                        elif step == 2:
                            expected = states[2][0][0]
                        else:
                            expected = memory.step(observations[4])[0][0]
                        torch.testing.assert_close(successor[row], expected, atol=2e-6, rtol=2e-5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
