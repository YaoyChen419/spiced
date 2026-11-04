"""Fixed segment batches preserve valid losses, EMA, gradients and PER feedback."""
import os
import unittest
from unittest.mock import patch
import numpy as np
import torch
from tensordict import TensorDict
from pufferlib.fast_dsac.config import BaseArgs
from pufferlib.fast_dsac.learner import build_fastdsac
from pufferlib.fast_dsac.prioritized_replay import PrioritizedRecurrentReplay
from pufferlib.fast_dsac.computation import replay_mean


def replay(mode='ppo_proxy', device='cpu', length=4, steps=None):
    result = PrioritizedRecurrentReplay(3, 2*length, 1125, 3, .99, device,
        alpha=.4, eps=1e-6, length=length, sequence_length=length, timeout_bootstrap=mode)
    result.partition_workers(3)
    steps = 2*length if steps is None else steps
    for step in range(steps):
        obs = torch.zeros(3, 1125, device=device); obs[:, :4] = step*.01
        terminal = torch.tensor([step%4 == 1, False, False], device=device)
        timeout = torch.tensor([False, step%4 == 2, False], device=device)
        successor = obs+.01
        successor[:, 12:] = 0
        if mode == 'ppo_proxy':
            successor = torch.where(timeout[:, None], obs, successor)
        valid = torch.tensor([True, True, step%4 < 2], device=device)
        packet = TensorDict(dict(observations=obs, actions=torch.zeros(3,3,device=device), next=dict(
            observations=successor, rewards=torch.tensor([.1,-.1,.2],device=device),
            dones=(terminal|timeout).long(), truncations=timeout.long())), batch_size=[3])
        result.extend_workers(packet, valid, np.arange(3), metadata={0:(step,0,step,step==steps-1,int(mode=='final_observation'))},
            cpu_events=(valid.cpu(),(terminal|timeout).cpu()))
    return result


class FixedBatch(unittest.TestCase):
    def test_full_size_batch_keeps_1024_segments_without_raw_observation_expansion(self):
        buffer = replay(length=32)
        batch = buffer.sample(32768,beta=.4,fixed_shape=True)
        self.assertEqual(batch.sample.segment_ids.numel(),1024)
        self.assertEqual(batch.data.batch_size[0],32768)
        self.assertEqual(batch.numel(),int(batch.learning_mask.sum()))
        self.assertLess(batch.numel(),32768)
        self.assertNotIn('observations',batch.data.keys())
        self.assertNotIn('observations',batch.data['next'].keys())
        self.assertLess(batch.current_history.observations.shape[0],32768)

    @unittest.skipUnless(os.environ.get('FASTDSAC_CUDA_COMPILE_SMOKE') == '1',
                         'explicit opt-in CUDA compilation smoke test')
    def test_cuda_reduce_overhead_consecutive_updates(self):
        self.assertTrue(torch.cuda.is_available())
        encoder = dict(observation_size=1125, ego_features=12, max_partner_objects=31,
            partner_features=7, max_road_objects=128, road_features=7, input_size=4, hidden_size=8)
        args = BaseArgs(cuda=True, amp=True, amp_dtype='bf16', compile=True,
            compile_mode='reduce-overhead', obs_normalization=False,
            actor_hidden_dim=16, critic_hidden_dim=32, num_envs=3,
            use_grad_norm_clipping=True, max_grad_norm=1)
        learner = build_fastdsac(args,1125,3,'cuda',encoder_config=encoder,recurrent=True)
        buffer = replay(device='cuda')
        for step in range(2):
            torch.compiler.cudagraph_mark_step_begin()
            logs = None
            for index in range(2):
                batch = buffer.sample(32,beta=.4,include_actor=index==1,fixed_shape=True)
                logs = learner.update(batch,12+step,index,logs,priority_feedback=buffer.update_priorities)
                self.assertEqual(batch.data.batch_size[0],32)
                self.assertTrue(all(bool(torch.isfinite(value).all()) for value in logs.values()))

    def test_masked_reduction_preserves_scale_and_ignores_invalid_nan(self):
        values = torch.tensor([1., float('nan'), 3.], requires_grad=True)
        weights = torch.tensor([2., float('nan'), .5])
        mask = torch.tensor([True, False, True])
        loss = replay_mean(values, weights, mask)
        self.assertEqual(loss.item(), 1.75)
        loss.backward()
        torch.testing.assert_close(values.grad, torch.tensor([1.,0.,.25]))

    def test_recurrent_per_update_matches_compact_batch(self):
        for mode in ('ppo_proxy', 'final_observation'):
            for beta in (None, .4):
                with self.subTest(mode=mode, beta=beta):
                    a, b = replay(mode), replay(mode)
                    # Two optimizer blocks exercise initialized and running EMA.
                    args = BaseArgs(cuda=False, amp=False, compile=False, obs_normalization=False,
                        actor_hidden_dim=16, critic_hidden_dim=32, num_envs=3,
                        use_grad_norm_clipping=True, max_grad_norm=1)
                    encoder = dict(observation_size=1125, ego_features=12, max_partner_objects=31,
                        partner_features=7, max_road_objects=128, road_features=7, input_size=4, hidden_size=8)
                    torch.manual_seed(20)
                    first = build_fastdsac(args,1125,3,'cpu',encoder_config=encoder,recurrent=True)
                    torch.manual_seed(20)
                    second = build_fastdsac(args,1125,3,'cpu',encoder_config=encoder,recurrent=True)
                    for update in range(2):
                        torch.manual_seed(40+update)
                        compact = a.sample(32,beta=beta)
                        torch.manual_seed(40+update)
                        fixed = b.sample(32,beta=beta,fixed_shape=True)
                        self.assertEqual(fixed.data.batch_size[0],32)
                        self.assertLess(fixed.numel(),32)
                        self.assertEqual(fixed.numel(),compact.numel())
                        torch.testing.assert_close(fixed.data[fixed.learning_mask],compact.data)
                        self.assertEqual(fixed.current_history.num_nodes,compact.current_history.num_nodes)
                        for name in ('segment_ids','probabilities','generations'):
                            torch.testing.assert_close(getattr(fixed.sample,name),getattr(compact.sample,name),rtol=0,atol=0)
                        # Couple valid stochastic outputs, independently of padding RNG consumption.
                        normal = torch.distributions.Normal
                        noise = lambda self, sample_shape=torch.Size(): self.loc + .25*self.scale
                        with patch.object(normal,'rsample',noise), patch.object(normal,'sample',noise):
                            x=first.update(compact,12+update,1,priority_feedback=a.update_priorities)
                            y=second.update(fixed,12+update,1,priority_feedback=b.update_priorities)
                        for key in x.keys():
                            torch.testing.assert_close(x[key],y[key],atol=2e-5,rtol=2e-4,msg=key)
                        for name in ('actor','qnet','qnet_target'):
                            for p,q in zip(getattr(first,name).parameters(),getattr(second,name).parameters()):
                                torch.testing.assert_close(p,q,atol=2e-6,rtol=2e-4)
                                if p.grad is not None:
                                    torch.testing.assert_close(p.grad,q.grad,atol=2e-5,rtol=3e-4)
                        torch.testing.assert_close(first.log_alpha,second.log_alpha,atol=1e-6,rtol=1e-6)
                        torch.testing.assert_close(a.segments.mass,b.segments.mass,atol=2e-6,rtol=2e-5)
                        for key in ('mean_std1','mean_std2'):
                            torch.testing.assert_close(first.meanstd[key],second.meanstd[key],atol=2e-6,rtol=2e-5)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
