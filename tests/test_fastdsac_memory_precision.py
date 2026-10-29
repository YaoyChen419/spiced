"""Recurrent precision contracts: AMP encoder, FP32 state and fused sequence path."""
import unittest

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from pufferlib.observation_memory import ObservationMemory
from pufferlib.observation_history import observation_history


class Encoder(nn.Module):
    hidden_size = 8

    def __init__(self, device):
        super().__init__()
        self.linear = nn.Linear(4, self.hidden_size, device=device)

    def forward(self, observations):
        return self.linear(observations)


class MemoryPrecision(unittest.TestCase):
    def test_amp_step_dense_and_packed_preserve_fp32_state_and_gradients(self):
        torch.manual_seed(42)
        memory = ObservationMemory(Encoder('cpu'), 'cpu')
        observations = torch.randn(3, 4, 4)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            embedded = memory.encoder(observations.flatten(0, 1)).reshape(3, 4, 8)
            self.assertEqual(embedded.dtype, torch.bfloat16)
            dense = memory.sequence(observations)
            packed = pack_padded_sequence(observations, [4, 3, 2], batch_first=True)
            packed_result = memory.sequence(packed)
            state = None
            for step in range(4):
                state = memory.step(observations[:, step], state)
                self.assertTrue(all(value.dtype == torch.float32 for value in state))
                torch.testing.assert_close(state[0], dense[:, step], atol=2e-6, rtol=2e-5)
        with torch.autocast('cpu', enabled=False):
            expected, _ = memory.lstm(embedded.float())
        with torch.autocast('cpu', dtype=torch.bfloat16):
            packed_embedded = memory.encoder(packed.data)
        expected_packed, _ = memory.lstm(packed._replace(data=packed_embedded.float()))
        torch.testing.assert_close(dense, expected, rtol=0, atol=0)
        torch.testing.assert_close(packed_result, expected_packed.data, rtol=0, atol=0)
        self.assertEqual(dense.dtype, torch.float32)
        self.assertEqual(packed_result.dtype, torch.float32)
        (dense.square().mean() + packed_result.square().mean()).backward()
        self.assertGreater(float(memory.encoder.linear.weight.grad.norm()), 0)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in memory.lstm.parameters()))
        self.assertIs(memory.cell.weight_ih, memory.lstm.weight_ih_l0)

    def test_fork_history_preserves_prefix_gradients_under_amp(self):
        torch.manual_seed(42)
        memory = ObservationMemory(Encoder('cpu'), 'cpu')
        paths = torch.tensor([[0, 1, 2], [0, 1, 3]])
        history, indices = observation_history(
            torch.randn(4, 4), paths, torch.tensor([0, 1]), torch.tensor([2, 2]))
        embedded = torch.randn(4, 8).to(torch.bfloat16).requires_grad_()
        parameters = [embedded, *memory.lstm.parameters()]
        with torch.autocast('cpu', dtype=torch.bfloat16):
            actual = memory.unroll_history(embedded[history.observation_indices], history.sequence_plan)[indices]
        actual_grad = torch.autograd.grad(actual.square().sum(), parameters)
        expected, _ = memory.lstm(embedded[paths].float())
        expected = expected[:, -1]
        expected_grad = torch.autograd.grad(expected.square().sum(), parameters)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        for a, b in zip(actual_grad, expected_grad):
            # The cast back to BF16 quantizes the accumulated embedding gradient.
            if a.dtype == torch.bfloat16:
                torch.testing.assert_close(a.float(), b.float(), atol=5e-4, rtol=1e-2)
            else:
                torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
        self.assertGreater(float(actual_grad[0][:2].float().abs().sum()), 0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for cuDNN backend check')
    def test_cuda_bf16_encoder_uses_fp32_cudnn_for_dense_packed_and_history(self):
        memory = ObservationMemory(Encoder('cuda'), 'cuda')
        observations = torch.randn(3, 4, 4, device='cuda')
        paths = torch.tensor([[0, 1, 2], [0, 1, 3]], device='cuda')
        history, _ = observation_history(
            observations.reshape(-1, 4)[:4], paths,
            torch.tensor([0, 1], device='cuda'), torch.tensor([2, 2], device='cuda'))
        inputs = [observations,
                  pack_padded_sequence(observations, [4, 3, 2], batch_first=True), history]
        encoder_dtypes = []
        hook = memory.encoder.register_forward_hook(
            lambda module, inputs, output: encoder_dtypes.append(output.dtype))
        try:
            for value in inputs:
                memory.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                        output = memory.sequence(value)
                        output.square().mean().backward()
                        torch.cuda.synchronize()
                self.assertEqual(output.dtype, torch.float32)
                keys = {event.key for event in profile.key_averages()}
                self.assertIn('aten::_cudnn_rnn', keys)
                self.assertIn('aten::_cudnn_rnn_backward', keys)
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in memory.lstm.parameters()))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                state = memory.step(observations[:, 0])
                state = memory.step(observations[:, 1], state)
            self.assertTrue(all(value.dtype == torch.float32 for value in state))
            self.assertTrue(all(dtype == torch.bfloat16 for dtype in encoder_dtypes))
        finally:
            hook.remove()


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
