"""Small-batch checks for the Drive execution optimizations."""
import copy
import unittest

import torch
from torch.nn import functional as F

from tests.test_fast_td3_drive_encoder import ENCODER, networks, observations
from pufferlib.drive_encoder import DriveEncoder


def original_objects(encoder, x):
    end = encoder.ego_dim + encoder.max_partner_objects * encoder.partner_features
    partners = x[:, encoder.ego_dim:end].reshape(-1, encoder.max_partner_objects, 7)
    roads = x[:, end:].reshape(-1, encoder.max_road_objects, 7)
    return (x[:, :encoder.ego_dim], partners,
            torch.cat((roads[..., :-1], F.one_hot(roads[..., -1].long(), 7).to(x.dtype)), -1),
            partners.ne(0).any(-1), roads.ne(0).any(-1))


class TestDriveExecution(unittest.TestCase):
    def test_prepare_preserves_raw_masks_and_categories(self):
        encoder = DriveEncoder(**ENCODER)
        x = observations()
        # This category would round to 1 in BF16, but native long() gives 0.
        x[2, 25] = .999
        # Raw mask semantics must survive underflow in the prepared tensor.
        x[3, 5:12] = 0
        x[3, 5] = 1e-42
        baseline = original_objects(encoder, x)
        actual = encoder.prepare_observations(x, dtype=torch.bfloat16)
        for expected, value in zip(baseline[:3], actual[:3]):
            torch.testing.assert_close(value, expected.to(torch.bfloat16), rtol=0, atol=0)
        for expected, value in zip(baseline[3:], actual[3:]):
            self.assertTrue(torch.equal(value, expected))
        self.assertTrue(actual[3][3, 0])

    def test_target_compiles_forward_but_not_scatter(self):
        torch._dynamo.reset()
        actor, target = networks()
        x, a = observations(), torch.zeros(8, 3)
        args = (torch.linspace(-5., 5., 8), torch.tensor([0., 1.] * 4),
                torch.full((8,), .99))
        with torch.no_grad():
            expected = target.projection(x, a, *args)
        for module in (target.qnet1, target.qnet2):
            scatter = torch.compiler.disable(module._scatter_projection.__func__)
            module._scatter_projection = scatter.__get__(module, type(module))
        graphs, executions = [], []

        def backend(gm, example_inputs):
            graphs.append(str(gm.graph))
            def run(*inputs):
                executions.append(str(gm.graph))
                return gm.forward(*inputs)
            return run

        compiled = torch.compile(target.projection, backend=backend)
        with torch.no_grad():
            actual = compiled(x, a, *args)
        for left, right in zip(actual, expected):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        # Both independent target Q networks must execute compiled linear/LN.
        self.assertGreaterEqual(sum('layer_norm' in g for g in executions), 2)
        self.assertTrue(any('softmax' in g for g in graphs))
        self.assertTrue(any('floor' in g for g in graphs))
        self.assertFalse(any('index_add_' in g for g in graphs))
        torch._dynamo.reset()

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA/BF16 required')
    def test_amp_preparation_matches_original_outputs_and_gradients(self):
        torch.manual_seed(29)
        optimized = DriveEncoder(**dict(ENCODER, input_size=64, hidden_size=256)).cuda()
        original = copy.deepcopy(optimized)
        x = observations(device='cuda').requires_grad_()
        other = x.detach().clone().requires_grad_()
        prepared = optimized.prepare_observations(other, dtype=torch.bfloat16)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            expected = original.encode_objects(*original_objects(original, x))
            actual = optimized(other, objects=prepared)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        expected.float().square().sum().backward()
        actual.float().square().sum().backward()
        torch.testing.assert_close(other.grad, x.grad, rtol=0, atol=0)
        for left, right in zip(optimized.parameters(), original.parameters()):
            torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
