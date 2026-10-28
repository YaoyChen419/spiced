"""Small numerical contracts for the FastDSAC platform extensions (CPU only)."""
import unittest
from dataclasses import replace

import pufferlib
from unittest.mock import patch

import torch

from pufferlib.fast_dsac.prioritized_segments import PrioritizedSegments, SegmentSample
from pufferlib.fast_dsac.per_computation import replay_mean
from pufferlib.fast_dsac.experiments import CarbsInterface
from pufferlib.fast_dsac.tools import sanity_config
from pufferlib.observation_memory import build_drive_memory


class FastDSACAcceptance(unittest.TestCase):
    def test_sanity_keeps_single_map_scope_and_rejects_invalid_wosac(self):
        config = {"eval": {"wosac_realism_eval": False, "map_dir": "training"}}
        result = sanity_config(config, "sanity", "straight")
        self.assertEqual(result["eval"]["num_eval_maps"], 1)
        self.assertEqual(config["eval"]["map_dir"], "training")
        config["eval"]["wosac_realism_eval"] = True
        with self.assertRaises(ValueError):
            sanity_config(config, "sanity", "straight")

    def test_per_probability_importance_duplicates_and_expiration(self):
        segments = PrioritizedSegments(1, 4, "cpu", alpha=0.4, eps=1e-6, length=2)
        for step in range(4):
            segments.record(step, torch.tensor([True]), torch.tensor([False]))
        self.assertEqual(segments.num_ready, 2)
        sample = segments.sample(32, beta=0.6)
        duplicate = replace(sample, **{key: getattr(sample, key)[:1].repeat(2)
                                      for key in ("segment_ids", "generations", "agents", "starts", "lengths", "probabilities")},
                            weights=None)
        segments.mass.flatten()[duplicate.segment_ids[0]] = 8.0  # Old mass must be replaced.
        segments.update(duplicate, torch.tensor([[0.2, 0.3], [0.5, 0.6]]),
                        torch.ones(2, 2, dtype=torch.bool))
        expected_mass = torch.tensor(1.1 + 1e-6).pow(0.4)
        torch.testing.assert_close(segments.mass.flatten()[duplicate.segment_ids[0]], expected_mass)
        sample = segments.sample(64, beta=0.6)
        probability = segments.mass.flatten()[sample.segment_ids].double() / segments.mass.double().sum()
        torch.testing.assert_close(sample.probabilities, probability, rtol=0, atol=0)
        torch.testing.assert_close(sample.weights, (2 * probability).pow(-0.6).float())
        self.assertIsNone(segments.sample(2, beta=None).weights)
        segments.record(4, torch.tensor([True]), torch.tensor([False]))
        old = SegmentSample(segment_ids=torch.tensor([0]), generations=torch.tensor([0]),
                            agents=torch.tensor([0]), starts=torch.tensor([0]), lengths=torch.tensor([2]),
                            probabilities=torch.tensor([0.5]), weights=None, source=sample.source)
        with self.assertRaises(pufferlib.APIUsageError):
            segments.update(old, torch.ones(1, 2), torch.ones(1, 2, dtype=torch.bool))

    def test_importance_loss_uses_valid_count_not_weight_sum(self):
        values = torch.tensor([1., 2., 4.], requires_grad=True)
        weights = torch.tensor([0.5, 2., 3.])
        loss = replay_mean(values, weights)
        torch.testing.assert_close(loss, torch.tensor(5.5))
        loss.backward()
        torch.testing.assert_close(values.grad, weights / 3)

    def test_memory_cell_sequence_and_parameter_sharing(self):
        config = dict(observation_size=1125, ego_features=12, max_partner_objects=31,
                      partner_features=7, max_road_objects=128, road_features=7,
                      input_size=64, hidden_size=256)
        memory = build_drive_memory(config, "cpu")
        observations = torch.zeros(2, 3, 1125)
        observations[:, :, :12] = torch.randn(2, 3, 12)
        with torch.no_grad():
            sequence = memory.sequence(observations)
            state = None
            for step in range(3):
                state = memory.step(observations[:, step], state)
                torch.testing.assert_close(sequence[:, step], state[0], atol=2e-6, rtol=2e-5)
        self.assertIs(memory.cell.weight_ih, memory.lstm.weight_ih_l0)
        self.assertIs(memory.cell.weight_hh, memory.lstm.weight_hh_l0)

    def test_carbs_preserves_dotted_paths_and_minimize_direction(self):
        class Searcher:
            def __init__(self, space, **kwargs):
                self.names = list(space)

            def suggest(self, config):
                for index, name in enumerate(self.names):
                    config["train"][name] = 0.2 + index

            def observe(self, config, score, cost):
                return score, cost

        leaf = dict(distribution="uniform", min=0.1, mean=0.2, max=0.3)
        space = {"goal": "minimize", "fastdsac": {"gamma": leaf},
                 "fastdsac_per": {"per_alpha": leaf}}
        with patch("pufferlib.sweep.Carbs", Searcher):
            adapter = CarbsInterface(space, ["fastdsac.gamma", "fastdsac_per.per_alpha"], 10)
            config = {"fastdsac": {}, "fastdsac_per": {}}
            adapter.suggest(config)
            self.assertEqual(config["fastdsac"]["gamma"], 0.2)
            self.assertEqual(config["fastdsac_per"]["per_alpha"], 1.2)
            self.assertEqual(adapter.observe(config, 3., 5.), (-3., 5.))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
