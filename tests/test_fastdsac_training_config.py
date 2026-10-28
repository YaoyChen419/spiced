"""Explicit SPiCED preset and complete-vector budget projection contracts."""
import json
from pathlib import Path
import shlex
import sys
import unittest
from unittest.mock import patch

import torch

from pufferlib.fast_dsac.config import BaseArgs
from pufferlib.fast_dsac.learner import build_fastdsac
from pufferlib.fast_dsac.platform_config import project_native, resolve_vector_units
from pufferlib.fast_dsac.replay_config import learning_budget
from pufferlib.drive_encoder import DriveEncoder

ROOT = Path(__file__).resolve().parents[1]


class FastDSACTrainingConfig(unittest.TestCase):
    def config(self, rounding="exact"):
        return {"train": {"seed": 42, "total_timesteps": 20_000_000_000,
                          "batch_size": 524288, "checkpoint_interval": 500},
                "eval": {"eval_interval": 500},
                "_explicit_config_keys": ["train.seed", "train.total_timesteps",
                                           "train.checkpoint_interval", "eval.eval_interval"],
                "fastdsac_platform_rounding": rounding}

    def test_exact_mode_still_rejects_fractional_vector_budget(self):
        config = self.config()
        native, config["fastdsac_platform_projection"] = project_native({}, config)
        with self.assertRaises(ValueError):
            resolve_vector_units(BaseArgs(**native), config, 8192)

    def test_ceil_mode_finishes_first_complete_vector_after_budget(self):
        config = self.config("ceil")
        native, config["fastdsac_platform_projection"] = project_native({}, config)
        args = BaseArgs(**native)
        resolve_vector_units(args, config, 8192)
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.total_timesteps, 2441407)
        self.assertEqual(args.total_timesteps * 8192, 20_000_006_144)
        self.assertLess((args.total_timesteps - 1) * 8192, 20_000_000_000)
        self.assertEqual(args.save_interval, 32000)
        self.assertEqual(args.eval_interval, 32000)
        self.assertEqual(args.render_interval, 32000)
        resolution = config["fastdsac_platform_projection"]["agent_unit_resolution"]
        self.assertEqual(resolution["train.total_timesteps"]["overshoot_agent_steps"], 6144)
        self.assertEqual(args.num_updates, 2)

    def test_rounding_is_opt_in_and_does_not_change_native_budget(self):
        config = {"train": {}, "eval": {}, "fastdsac_platform_rounding": "ceil"}
        native, config["fastdsac_platform_projection"] = project_native({"total_timesteps": 17}, config)
        args = BaseArgs(**native)
        resolve_vector_units(args, config, 8192)
        self.assertEqual(args.total_timesteps, 17)

    def test_launcher_configuration_resolves_without_starting_training(self):
        from pufferlib.pufferl import load_config
        from pufferlib.fast_dsac.train import _configuration

        script = (ROOT / "scripts/train_fastdsac_spiced.sh").read_text()
        controls = script[script.index("  --agent"):script.index('  "$@"')].replace("\\\n", " ")
        with patch.object(sys, "argv", ["acceptance", *shlex.split(controls)]):
            config = load_config("puffer_drive")
        # Resolve file paths for calls made from any working directory.
        for key in ("fastdsac_config", "fastdsac_per_config"):
            config[key] = str(ROOT / config[key])
        args, projected, _, checkpoint = _configuration("puffer_drive", config)
        self.assertIsNone(checkpoint)
        args.num_envs = 8192
        resolve_vector_units(args, projected, 8192)
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.buffer_size, 64)
        self.assertEqual(args.critic_hidden_dim, 256)
        self.assertEqual((args.v_min, args.v_max), (-2., 2.))
        self.assertEqual(projected["fastdsac_network"], "drive_lstm")
        self.assertEqual(projected["fastdsac_replay_spec"]["per_alpha"], 0.4)
        self.assertEqual(projected["fastdsac_replay_spec"]["per_beta0"], 0.4)
        self.assertEqual(projected["policy"], {"input_size": 64, "hidden_size": 256})
        self.assertEqual(projected["rnn"], {"input_size": 256, "hidden_size": 256})
        self.assertEqual(learning_budget(projected["fastdsac_replay_spec"], args,
                                        projected["fastdsac_collection_spec"]), 32768)

    def test_narrow_critics_keep_native_gaussian_heads_and_shared_memory(self):
        overrides = json.loads((ROOT / "configs/fastdsac/spiced_native.json").read_text())
        args = BaseArgs(**overrides, cuda=False, amp=False, compile=False, num_envs=1)
        encoder = dict(observation_size=1125, ego_features=12, max_partner_objects=31,
                       partner_features=7, max_road_objects=128, road_features=7,
                       input_size=64, hidden_size=256)
        learner = build_fastdsac(args, 1125, 3, "cpu", encoder_config=encoder, recurrent=True)
        self.assertEqual(learner.actor.fc_mu[0].in_features, 256)
        self.assertEqual(learner.actor.fc_mu[0].out_features, 128)
        self.assertEqual(learner.actor.fc_mu[2].out_features, 3)
        self.assertEqual(learner.qnet.qnet1.net[0].in_features, 259)
        self.assertEqual(learner.qnet.qnet1.net[0].out_features, 256)
        self.assertEqual(learner.qnet.qnet1.net[2].out_features, 128)
        self.assertEqual(learner.qnet.qnet1.mu[0].out_features, 64)
        self.assertEqual(learner.qnet.qnet1.std[0].out_features, 64)
        self.assertEqual(sum(isinstance(module, DriveEncoder) for module in learner.qnet.modules()), 1)
        self.assertIsNot(learner.qnet.qnet1, learner.qnet.qnet2)
        self.assertIsNot(learner.qnet.memory, learner.qnet_target.memory)
        with torch.no_grad():
            features = torch.zeros(1, 256)
            for head in (learner.qnet.qnet1, learner.qnet.qnet2):
                values, std = head(features, torch.zeros(1, 3))
                self.assertTrue(((values >= -2) & (values <= 2)).all())
                self.assertTrue((std > 0).all())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
