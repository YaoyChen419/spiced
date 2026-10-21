import copy
from types import SimpleNamespace
import unittest

import gymnasium as gym
import numpy as np
import torch

from pufferlib.flash_sac.models import DriveMemory, Actor
from pufferlib.flash_sac.learner import Config, Learner, project_weights
from pufferlib.flash_sac.replay import PrioritizedSequenceReplay
from pufferlib.flash_sac.native.targets import _compute_categorical_td_target
from pufferlib.flash_sac_train import load_config


def environment():
    return SimpleNamespace(single_observation_space=gym.spaces.Box(-1, 1, (1125,), dtype=np.float32),
        single_action_space=gym.spaces.Box(-1, 1, (3,), dtype=np.float32),
        max_partner_objects=63, partner_features=7, max_road_objects=96, road_features=7, ego_features=12)


def sample(batch=2, length=32):
    rng = np.random.default_rng(3)
    obs = rng.normal(0, .1, (batch, length, 1125)).astype(np.float32)
    obs[:, :, 12 + 63 * 7 + 6::7] = 0
    next_obs = np.roll(obs, -1, axis=1).copy()
    mask = np.ones((batch, length), bool)
    mask[-1, -5:] = False
    return dict(observations=obs, next_observations=next_obs,
                actions=rng.uniform(-.5, .5, (batch, length, 3)).astype(np.float32),
                rewards=rng.uniform(-1, 1, (batch, length)).astype(np.float32),
                terminated=np.zeros((batch, length), bool), truncated=np.zeros((batch, length), bool),
                mask=mask, context_mask=np.ones_like(mask), weights=np.ones(batch),
                indices=np.arange(batch))


class NativeIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_shared_structure_and_initialization(self):
        from pufferlib.models import LSTMWrapper
        from pufferlib.ocean.torch import Drive
        env = environment()
        torch.manual_seed(42)
        original = LSTMWrapper(env, Drive(env, 64, 256), 256, 256)
        torch.manual_seed(42)
        actor = Actor(env)
        state = actor.memory.core.state_dict()
        for name, tensor in original.state_dict().items():
            if name.startswith(("policy.actor.", "policy.value_fn.")):
                continue
            torch.testing.assert_close(state[name], tensor, rtol=0, atol=0)
        self.assertIs(actor.memory.core.cell.weight_ih, actor.memory.core.lstm.weight_ih_l0)
        before = {name: p.detach().clone() for name, p in actor.memory.named_parameters()}
        project_weights(actor)
        for name, p in actor.memory.named_parameters():
            torch.testing.assert_close(p, before[name], rtol=0, atol=0)
        self.assertFalse(any("value_fn" in n or "policy.actor" in n for n, _ in actor.named_parameters()))

    def test_recurrent_next_state_uses_same_prefix(self):
        memory = DriveMemory(environment())
        data = sample(length=4)
        obs, nxt = torch.from_numpy(data["observations"]), torch.from_numpy(data["next_observations"])
        current, following = memory.pairs(obs, nxt)
        embedded = memory.core.policy.encode_observations(obs.reshape(-1, 1125)).reshape(2, 4, 256)
        reference, _ = memory.core.lstm(embedded.transpose(0, 1))
        torch.testing.assert_close(current, reference.transpose(0, 1), rtol=2e-5, atol=2e-6)
        for t in range(4):
            state = None
            for index in range(t + 1):
                state = memory.step(obs[:, index], state)
            expected, _ = memory.step(nxt[:, t], state)
            torch.testing.assert_close(following[:, t], expected)
        wrong, _ = memory.step(nxt[:, 2], None)
        self.assertGreater((following[:, 2] - wrong).abs().max().item(), 1e-4)

    def test_projection_terminal_and_truncation_bootstrap(self):
        logits = torch.log_softmax(torch.randn(3, 101), -1)
        rewards = torch.tensor([1., 1., -1.])
        done = torch.tensor([1., 0., 1.])
        projected = _compute_categorical_td_target(logits, rewards, done, torch.tensor([-.2, -.2, -.2]), .99, 101, -5., 5.)
        torch.testing.assert_close(projected.sum(-1), torch.ones(3), atol=1e-6, rtol=1e-6)
        bins = torch.linspace(-5, 5, 101)
        torch.testing.assert_close((projected * bins).sum(-1)[[0, 2]], rewards[[0, 2]], atol=1e-5, rtol=1e-5)
        self.assertGreater((projected[0] - projected[1]).abs().max().item(), .01)

    def test_critic_adapter_matches_native_shared_feature_case(self):
        learner = Learner(environment(), 2, Config(use_amp=False), "cpu")
        native = copy.deepcopy(learner.critic.head)
        features, actions = torch.randn(12, 256), torch.randn(12, 3)
        actual, info = learner.critic.values(features.unsqueeze(0).expand(2, -1, -1), actions, True)
        expected, reference_info = native(features, actions, True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(info["log_prob"], reference_info["log_prob"], rtol=0, atol=0)
        for key, tensor in native.state_dict().items():
            torch.testing.assert_close(learner.critic.head.state_dict()[key], tensor, rtol=0, atol=0)

    def test_full_update_gradients_delay_ema_and_restore(self):
        learner = Learner(environment(), 2, Config(use_amp=False, decay_updates=100), "cpu")
        data = sample()
        old_target = [p.detach().clone() for p in learner.target.parameters()]
        logs, errors = learner.update(data, data)
        self.assertIn("actor/loss", logs)
        self.assertTrue(np.isfinite(errors).all())
        self.assertTrue((errors[~data["mask"]] == 0).all())
        for memory in (learner.actor.memory, *learner.critic.memories):
            for component in (memory.core.policy.ego_encoder, memory.core.policy.partner_encoder,
                              memory.core.policy.road_encoder, memory.core.lstm):
                self.assertTrue(any(p.grad is not None and p.grad.abs().max() > 0 for p in component.parameters()))
                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in component.parameters()))
        for before, after, online in zip(old_target, learner.target.parameters(), learner.critic.parameters()):
            torch.testing.assert_close(after, before.lerp(online, .01))
        self.assertIs(learner.target.memories[0].core.cell.weight_ih, learner.target.memories[0].core.lstm.weight_ih_l0)
        saved = copy.deepcopy(learner.state_dict())
        restored = Learner(environment(), 2, learner.config, "cpu")
        restored.load_state_dict(saved)
        torch.manual_seed(91)
        expected, e1 = learner.update(data)
        torch.manual_seed(91)
        actual, e2 = restored.update(data)
        self.assertNotIn("actor/loss", actual)
        self.assertEqual(expected, actual)
        np.testing.assert_array_equal(e1, e2)

    def test_masked_positions_do_not_enter_native_batchnorm(self):
        learner = Learner(environment(), 2, Config(use_amp=False), "cpu")
        data = sample()
        counts = []
        hook = learner.critic.head.embedder.norm.register_forward_pre_hook(lambda module, inputs: counts.append(inputs[0].shape[1]))
        learner.update(data, data)
        hook.remove()
        valid = int(data["mask"].sum())
        self.assertEqual(counts, [valid, 2 * valid])

    def test_global_id_noise_and_memory_state(self):
        learner = Learner(environment(), 4, Config(use_amp=False), "cpu")
        data = sample(batch=4, length=1)["observations"][:, 0]
        first = learner.act(data[[3, 1]], np.array([3, 1]), np.array([True, True]))
        self.assertTrue(np.isfinite(first).all() and (np.abs(first) <= 1).all())
        torch.testing.assert_close(learner.h[[0, 2]], torch.zeros(2, 256))
        old = learner.h.clone()
        learner.act(data[[0, 3]], np.array([0, 3]), np.array([True, False]))
        self.assertGreater((learner.h[3] - old[3]).abs().max().item(), 0)
        torch.testing.assert_close(learner.h[1], old[1])

    def test_config_preserves_platform(self):
        args = load_config(["train", "puffer_drive"])
        self.assertEqual((args["vec"]["num_envs"], args["vec"]["num_workers"], args["vec"]["batch_size"]), (8, 8, 4))
        self.assertEqual(args["env"]["num_maps"], 50000)
        self.assertEqual(args["env"]["termination_mode"], 1)
        self.assertEqual(args["train"]["total_timesteps"], 20_000_000_000)
        self.assertEqual(args["env"]["action_type"], "continuous")
        self.assertEqual(args["env"]["reg_mode"], "None")


class PERTests(unittest.TestCase):
    def test_probabilities_weights_duplicate_max_and_uniform_switch(self):
        replay = PrioritizedSequenceReplay(2, 32, (1125,), (3,), length=32, alpha=.4)
        data = sample()
        for t in range(32):
            replay.add(dict(agent_ids=np.arange(2), observations=data["observations"][:, t],
                next_observations=data["next_observations"][:, t], actions=data["actions"][:, t],
                rewards=data["rewards"][:, t], terminated=data["terminated"][:, t],
                truncated=data["truncated"][:, t], valid=data["mask"][:, t], memory_starts=np.full(2, t == 0)))
        errors = np.ones((3, 32))
        errors[1] *= 2
        replay.update_priorities(np.array([0, 0, 1]), errors, np.ones_like(errors, bool))
        np.testing.assert_array_equal(replay.priorities[0], [64, 32])
        sample_ = replay.sample(2, indices=np.array([0, 1]), beta=1)
        mass = (np.array([64, 32]) + 1e-6)**.4
        probability = mass / mass.sum()
        np.testing.assert_allclose(sample_["probabilities"], probability)
        np.testing.assert_allclose(sample_["weights"], (2 * probability)**-1)
        uniform = replay.sample(2, indices=np.array([0, 1]), prioritized=False)
        np.testing.assert_array_equal(uniform["weights"], [1, 1])
        np.testing.assert_array_equal(uniform["probabilities"], [.5, .5])


if __name__ == "__main__":
    unittest.main()
