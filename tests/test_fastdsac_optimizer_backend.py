"""AdamW backend contracts: unchanged updates, schedules and checkpoint state."""
import copy
import io
import unittest

import torch

from pufferlib.fast_dsac.checkpoint import _restore_optimizer_state
from pufferlib.fast_dsac.config import BaseArgs
from pufferlib.fast_dsac.learner import build_fastdsac


class OptimizerBackend(unittest.TestCase):
    def test_cpu_retains_unfused_adamw(self):
        learner = build_fastdsac(BaseArgs(cuda=False, amp=False, compile=False,
            obs_normalization=False, actor_hidden_dim=16, critic_hidden_dim=32), 7, 3, 'cpu')
        for optimizer in (learner.q_optimizer, learner.actor_optimizer, learner.alpha_optimizer):
            self.assertFalse(optimizer.param_groups[0]['fused'])
            self.assertEqual(optimizer.param_groups[0]['weight_decay'], learner.args.weight_decay)

    def test_restore_old_cpu_optimizer_preserves_lr_moments_and_runtime_backend(self):
        old_param = torch.nn.Parameter(torch.tensor([.3, -.4]))
        old = torch.optim.AdamW([old_param], lr=torch.tensor(.0003), weight_decay=.1)
        old_param.grad = torch.tensor([.1, -.2])
        old.step()
        saved = copy.deepcopy(old.state_dict())
        param = torch.nn.Parameter(old_param.detach().clone())
        current = torch.optim.AdamW([param], lr=torch.tensor(.01), weight_decay=.1, fused=False)
        _restore_optimizer_state(current, saved, torch.device('cpu'))
        self.assertFalse(current.param_groups[0]['fused'])
        self.assertIsNone(saved['param_groups'][0]['fused'])
        torch.testing.assert_close(current.param_groups[0]['lr'], old.param_groups[0]['lr'])
        param.grad = old_param.grad.clone()
        current.step()
        old.step()
        torch.testing.assert_close(param, old_param, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for fused AdamW')
    def test_fused_respects_grad_scaler_overflow_skip(self):
        param = torch.nn.Parameter(torch.ones(2, device='cuda'))
        optimizer = torch.optim.AdamW([param], lr=torch.tensor(.0003, device='cuda'), fused=True)
        scaler = torch.amp.GradScaler('cuda')
        before = param.detach().clone()
        scaler.scale(param.square().sum()).backward()
        param.grad.fill_(float('inf'))
        scaler.unscale_(optimizer)
        scaler.step(optimizer)
        scaler.update()
        torch.testing.assert_close(param, before, rtol=0, atol=0)
        self.assertEqual(optimizer.state[param]['step'].item(), 0)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(param.square().sum()).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([param], 1.)
        scaler.step(optimizer)
        scaler.update()
        self.assertEqual(optimizer.state[param]['step'].item(), 1)
        self.assertTrue(torch.isfinite(param).all())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for fused AdamW')
    def test_cuda_fused_matches_native_dynamic_lr_moments_and_cpu_checkpoint_resume(self):
        torch.manual_seed(42)
        initial = [torch.randn(8, 8, device='cuda'), torch.tensor(-9.21, device='cuda')]
        parameters = [[torch.nn.Parameter(value.clone()) for value in initial] for _ in range(2)]
        optimizers = [torch.optim.AdamW(params, lr=torch.tensor(.0003, device='cuda'),
                      weight_decay=.1, **({'fused': True} if index else {}))
                      for index, params in enumerate(parameters)]
        schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=20, eta_min=torch.tensor(.0001, device='cuda')) for opt in optimizers]
        for _ in range(10):
            gradients = [torch.randn_like(value) for value in initial]
            for params, opt, scheduler in zip(parameters, optimizers, schedulers):
                for param, grad in zip(params, gradients):
                    param.grad = grad.clone()
                torch.nn.utils.clip_grad_norm_(params, 1.)
                opt.step()
                scheduler.step()
        for a, b in zip(*parameters):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
        for a, b in zip(*[list(opt.state.values()) for opt in optimizers]):
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                torch.testing.assert_close(a[key].cpu(), b[key].cpu(), atol=2e-6, rtol=2e-6)

        # Old native checkpoint, loaded on CPU as read_checkpoint does.
        buffer = io.BytesIO()
        torch.save(optimizers[0].state_dict(), buffer)
        buffer.seek(0)
        saved = torch.load(buffer, map_location='cpu', weights_only=False)
        resumed_params = [torch.nn.Parameter(value.detach().clone()) for value in parameters[0]]
        resumed = torch.optim.AdamW(resumed_params, lr=torch.tensor(.01, device='cuda'),
                                   weight_decay=.1, fused=True)
        resumed_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(resumed, T_max=20)
        _restore_optimizer_state(resumed, saved, torch.device('cuda'))
        resumed_scheduler.load_state_dict(copy.deepcopy(schedulers[0].state_dict()))
        self.assertTrue(resumed.param_groups[0]['fused'])
        self.assertIsNone(saved['param_groups'][0]['fused'])
        self.assertTrue(all(state['step'].device.type == 'cuda' for state in resumed.state.values()))
        for param, original in zip(resumed_params, parameters[0]):
            param.grad = original.grad.clone()
        resumed.step()
        optimizers[0].step()
        resumed_scheduler.step()
        schedulers[0].step()
        for a, b in zip(resumed_params, parameters[0]):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(resumed.param_groups[0]['lr'], optimizers[0].param_groups[0]['lr'])


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
