"""Dense replay preserves context, gradients and PER feedback under coupled noise."""
import os
from itertools import product
import unittest
from unittest.mock import patch
import torch
from test_fastdsac_fixed_batch import replay
from pufferlib.fast_dsac.config import BaseArgs
from pufferlib.fast_dsac.learner import build_fastdsac
from pufferlib.pufferl import load_config
import sys


class DenseHistory(unittest.TestCase):
    def test_cli_opt_in(self):
        with patch.object(sys, 'argv', ['config', '--agent', 'fastdsac', '--fastdsac-dense-history']):
            self.assertTrue(load_config('puffer_drive')['fastdsac_dense_history'])

    def test_unsupported_semantics_rejected(self):
        with self.assertRaisesRegex(Exception, 'ppo_proxy'):
            replay('final_observation').sample(32, dense_history=True, fixed_shape=True)

    @unittest.skipUnless(os.environ.get('FASTDSAC_CUDA_COMPILE_SMOKE') == '1',
                         'explicit opt-in CUDA compilation smoke test')
    def test_cuda_dense_reduce_overhead(self):
        torch.set_num_threads(1)
        encoder = dict(observation_size=1125, ego_features=12, max_partner_objects=31,
            partner_features=7, max_road_objects=128, road_features=7, input_size=4, hidden_size=8)
        args = BaseArgs(cuda=True, amp=True, amp_dtype='bf16', compile=True,
            compile_mode='reduce-overhead', obs_normalization=False,
            actor_hidden_dim=16, critic_hidden_dim=32, num_envs=3,
            use_grad_norm_clipping=True, max_grad_norm=1)
        learner = build_fastdsac(args,1125,3,'cuda',encoder_config=encoder,recurrent=True,shared=True)
        buffer = replay(device='cuda')
        for step in range(3):
            torch.compiler.cudagraph_mark_step_begin()
            logs = None
            for index in range(2):
                batch = buffer.sample(32,beta=.4,fixed_shape=True,dense_history=True)
                logs = learner.update(batch,12+step,index,logs,priority_feedback=buffer.update_priorities)
                self.assertTrue(all(bool(torch.isfinite(value).all()) for value in logs.values()))
        torch.cuda.synchronize()

    def test_dense_matches_original_shared_updates(self):
        torch.set_num_threads(1)
        for beta, steps in product((None, .4), (None, 3)):
            a, b = replay(steps=steps), replay(steps=steps)
            encoder = dict(observation_size=1125, ego_features=12, max_partner_objects=31,
                partner_features=7, max_road_objects=128, road_features=7, input_size=4, hidden_size=8)
            args = BaseArgs(cuda=False, amp=False, compile=False, obs_normalization=False,
                actor_hidden_dim=16, critic_hidden_dim=32, num_envs=3,
                use_grad_norm_clipping=True, max_grad_norm=1)
            torch.manual_seed(20)
            first = build_fastdsac(args,1125,3,'cpu',encoder_config=encoder,recurrent=True,shared=True)
            torch.manual_seed(20)
            second = build_fastdsac(args,1125,3,'cpu',encoder_config=encoder,recurrent=True,shared=True)
            for step in range(2):
                for index in range(2):
                    torch.manual_seed(40+step*2+index)
                    old = a.sample(32,beta=beta,fixed_shape=True)
                    torch.manual_seed(40+step*2+index)
                    dense = b.sample(32,beta=beta,fixed_shape=True,dense_history=True)
                    for name in ('segment_ids','probabilities','generations'):
                        torch.testing.assert_close(getattr(old.sample,name),getattr(dense.sample,name),
                            rtol=3e-5 if name == 'probabilities' else 0,atol=0)
                    torch.testing.assert_close(old.learning_mask,dense.learning_mask)
                    torch.testing.assert_close(old.data[old.learning_mask],dense.data[dense.learning_mask])
                    self.assertEqual(dense.current_history.sequence_plan.chunks[0].packed.shape,(8,4))
                    self.assertEqual(dense.successor_history.sequence_plan.chunks[0].packed.shape,(8,5))
                    mask = dense.learning_mask
                    for role in ('current', 'successor'):
                        old_features = first.shared_model.memory.sequence(getattr(old, role+'_history'))[
                            getattr(old, role+'_indices')][mask]
                        dense_features = second.shared_model.memory.sequence(getattr(dense, role+'_history'))[
                            getattr(dense, role+'_indices')][mask]
                        torch.testing.assert_close(old_features,dense_features,atol=3e-6,rtol=3e-5)
                    # Couple Gaussian noise: padding/duplicate compute changes RNG consumption,
                    # but every valid draw retains the same distribution and multiplicity.
                    normal = torch.distributions.Normal
                    noise = lambda self, sample_shape=torch.Size(): self.loc + .25*self.scale
                    with patch.object(normal,'rsample',noise), patch.object(normal,'sample',noise):
                        x=first.update(old,12+step,index,priority_feedback=a.update_priorities)
                        y=second.update(dense,12+step,index,priority_feedback=b.update_priorities)
                    for key in x.keys():
                        torch.testing.assert_close(x[key],y[key],atol=3e-5,rtol=3e-4,msg=key)
                    # Includes the shared trunk, heads and target through checkpoint model.
                    for name in ('shared_model','target_model'):
                        for p,q in zip(getattr(first,name).parameters(),getattr(second,name).parameters()):
                            torch.testing.assert_close(p,q,atol=3e-6,rtol=3e-4)
                            if p.grad is not None:
                                torch.testing.assert_close(p.grad,q.grad,atol=3e-5,rtol=3e-4)
                    torch.testing.assert_close(a.segments.mass,b.segments.mass,atol=3e-6,rtol=3e-5)
                    for key in ('mean_std1','mean_std2'):
                        torch.testing.assert_close(first.meanstd[key],second.meanstd[key],atol=3e-6,rtol=3e-5)


if __name__ == '__main__':
    unittest.main()
