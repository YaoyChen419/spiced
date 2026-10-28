"""Project INI selection, override precedence and legacy input compatibility."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from pufferlib.pufferl import load_config
from pufferlib.fast_dsac.train import _configuration


class FastDSACUnifiedEntry(unittest.TestCase):
    def load(self, *controls):
        with patch.object(sys, "argv", ["configuration", *controls]):
            return load_config("puffer_drive")

    def test_ppo_does_not_read_fastdsac_sections(self):
        config = self.load("--agent", "ppo")
        self.assertNotIn("_fastdsac_defaults", config)
        self.assertNotIn("fastdsac", config)
        self.assertNotIn("fastdsac_per", config)
        self.assertEqual(config["train"]["optimizer"], "adam")
        self.assertEqual(config["train"]["learning_rate"], 0.004261385334377629)

    def test_algorithm_and_per_cli_override_ini_without_passing_json(self):
        config = self.load("--agent", "fastdsac", "--train.seed", "7",
                           "--fastdsac.critic-hidden-dim", "128", "--fastdsac-per.per-alpha", "0.2")
        args, projected, _, _ = _configuration("puffer_drive", config)
        self.assertEqual(args.seed, 7)
        self.assertEqual(args.critic_hidden_dim, 128)
        self.assertEqual(projected["fastdsac_replay_spec"]["per_alpha"], 0.2)
        self.assertEqual(projected["fastdsac_replay_spec"]["per_beta0"], 0.4)
        self.assertEqual(projected["fastdsac_parameter_source"], "project_ini")

    def test_native_json_retains_original_defaults_and_units(self):
        with tempfile.TemporaryDirectory() as directory:
            native = Path(directory) / "native.json"
            native.write_text(json.dumps({"seed": 9, "total_timesteps": 17, "buffer_size": 64,
                                          "use_wandb": False}))
            config = self.load("--agent", "fastdsac", "--fastdsac-config", str(native))
            args, projected, _, _ = _configuration("puffer_drive", config)
        self.assertEqual((args.seed, args.total_timesteps), (9, 17))
        self.assertEqual(args.critic_hidden_dim, 1024)
        self.assertEqual((args.v_min, args.v_max), (-250., 250.))
        self.assertFalse(args.use_wandb)
        self.assertFalse(projected["fastdsac_replay_spec"]["prioritized_replay"])
        self.assertEqual(projected["fastdsac_network"], "native_mlp")
        self.assertEqual(projected["fastdsac_parameter_source"], "external_json")

    def test_json_supplied_after_config_loading_is_not_overwritten_by_ini(self):
        config = self.load("--agent", "fastdsac")
        with tempfile.TemporaryDirectory() as directory:
            native = Path(directory) / "native.json"
            native.write_text(json.dumps({"seed": 3, "total_timesteps": 19, "buffer_size": 64}))
            config["fastdsac_config"] = str(native)
            args, projected, _, _ = _configuration("puffer_drive", config)
        self.assertEqual((args.seed, args.total_timesteps), (3, 19))
        self.assertEqual(args.critic_hidden_dim, 1024)
        self.assertEqual(projected["fastdsac_platform_projection"]["values"], {})

    def test_legacy_json_and_explicit_algorithm_cli_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            native = Path(directory) / "native.json"
            native.write_text(json.dumps({"seed": 9, "total_timesteps": 17, "buffer_size": 64,
                                          "critic_hidden_dim": 512}))
            config = self.load("--agent", "fastdsac", "--fastdsac-config", str(native),
                               "--fastdsac.critic-hidden-dim", "128")
            args, _, _, _ = _configuration("puffer_drive", config)
        self.assertEqual(args.critic_hidden_dim, 128)

    def test_per_file_and_single_cli_disable_keep_existing_semantics(self):
        with tempfile.TemporaryDirectory() as directory:
            replay = Path(directory) / "replay.json"
            replay.write_text('{"prioritized_replay": false}')
            config = self.load("--agent", "fastdsac", "--fastdsac-per-config", str(replay))
            _, projected, _, _ = _configuration("puffer_drive", config)
        self.assertEqual(projected["fastdsac_replay_spec"], {"prioritized_replay": False})
        config = self.load("--agent", "fastdsac", "--fastdsac-per.prioritized-replay", "False")
        _, projected, _, _ = _configuration("puffer_drive", config)
        self.assertEqual(projected["fastdsac_replay_spec"], {"prioritized_replay": False})

    def test_platform_and_native_cli_overlap_still_rejected(self):
        config = self.load("--agent", "fastdsac", "--train.learning-rate", "0.001",
                           "--fastdsac.actor-learning-rate", "0.002")
        with self.assertRaises(ValueError):
            _configuration("puffer_drive", config)


if __name__ == "__main__":
    unittest.main()
