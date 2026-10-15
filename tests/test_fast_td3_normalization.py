"""CPU regression tests for streaming and padded replay normalization."""
import importlib.util
from pathlib import Path
import unittest

import torch


spec = importlib.util.spec_from_file_location(
    "normalization_under_test",
    Path(__file__).resolve().parents[1] / "pufferlib" / "fast_td3_utils.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
EmpiricalNormalization = module.EmpiricalNormalization


class TestEmpiricalNormalization(unittest.TestCase):
    def assert_moments(self, normalizer, samples):
        torch.testing.assert_close(normalizer.mean, samples.mean(0))
        torch.testing.assert_close(normalizer._var.squeeze(0), samples.var(0, unbiased=False))
        torch.testing.assert_close(normalizer.std, samples.std(0, unbiased=False))
        self.assertEqual(normalizer.count.item(), len(samples))

    def test_separated_singletons(self):
        samples = torch.tensor([[0.0], [10.0]])
        normalizer = EmpiricalNormalization(1, device="cpu")
        for batch in samples.split(1):
            normalizer.update(batch)
        self.assert_moments(normalizer, samples)

    def test_unequal_multifeature_batches_and_order(self):
        samples = torch.tensor([[-9., 100.], [2., 50.], [8., -30.],
                                [20., 12.], [-4., -7.], [15., 80.]])
        batches = (samples[:1], samples[1:4], samples[4:])
        for ordered in (batches, batches[::-1]):
            normalizer = EmpiricalNormalization(2, device="cpu")
            for batch in ordered:
                normalizer.update(batch)
            self.assert_moments(normalizer, samples)

    def test_masked_replay_after_collection(self):
        collected = torch.tensor([[-10., 2.], [3., -4.]])
        replay = torch.tensor([[[10., 20.], [14., -6.], [1e6, 1e6]],
                               [[30., 8.], [1e6, 1e6], [1e6, 1e6]]])
        mask = torch.tensor([[True, True, False], [True, False, False]])
        samples = torch.cat((collected, replay[mask]))
        normalizer = EmpiricalNormalization(2, device="cpu")
        normalizer.update(collected)
        normalizer.update_masked(replay, mask)
        self.assert_moments(normalizer, samples)
        expected = (samples - samples.mean(0)) / (samples.std(0, unbiased=False) + normalizer.eps)
        torch.testing.assert_close(normalizer(samples, update=False), expected)
        self.assertEqual(normalizer.count.item(), len(samples))

    def test_constant_feature(self):
        samples = torch.full((7, 2), 3.0)
        normalizer = EmpiricalNormalization(2, device="cpu")
        for batch in samples.split(3):
            normalizer.update(batch)
        self.assert_moments(normalizer, samples)
        torch.testing.assert_close(normalizer(samples, update=False), torch.zeros_like(samples))


if __name__ == "__main__":
    unittest.main()
