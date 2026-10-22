"""Exercise the production Actor-only factory and learner update functions."""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F
from torch.amp import autocast, GradScaler

from pufferlib.fast_td3 import Actor, Critic
from pufferlib.fast_td3_recurrent import RecurrentActor


class ActorOnlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        path = Path(__file__).resolve().parents[1] / 'pufferlib/fast_td3_train.py'
        tree = ast.parse(path.read_text())
        cls.train = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'train')

    def factory(self):
        branch = next(n for n in self.train.body if isinstance(n, ast.If)
                      and ast.unparse(n.test) == "args.agent == 'fasttd3'")
        assignments = [n for n in branch.body[0].orelse if isinstance(n, ast.Assign)]
        scope = dict(use_rnn=True, Actor=Actor, Critic=Critic, RecurrentActor=RecurrentActor)
        exec(compile(ast.Module(body=assignments, type_ignores=[]), '<production factory>', 'exec'), scope)
        return scope['actor_cls'], scope['critic_cls']

    def test_native_full_size_critic_layout(self):
        actor_cls, critic_cls = self.factory()
        self.assertIs(actor_cls, RecurrentActor)
        self.assertIs(critic_cls, Critic)
        kwargs = dict(n_obs=1125, n_act=3, hidden_dim=1024, num_atoms=101,
                      v_min=-250., v_max=250., sim_type='', sim_dimension=64,
                      seq_len=8, device='cpu')
        critic = critic_cls(**kwargs)
        reference = Critic(**kwargs)
        self.assertEqual({k: v.shape for k, v in critic.state_dict().items()},
                         {k: v.shape for k, v in reference.state_dict().items()})
        self.assertFalse(any('.memory.' in key for key in critic.state_dict()))
        for q in (critic.qnet1, critic.qnet2):
            self.assertEqual(q.net[0].in_features, 1128)
            self.assertEqual(q.net[0].out_features, 1024)
            self.assertEqual(q.net[2].out_features, 512)
            self.assertEqual(q.fc_head[0].out_features, 256)
            self.assertEqual(q.fc_head[2].out_features, 101)

    def test_actual_updates_use_raw_critic_observations_and_train_actor_memory(self):
        for steps in (1, 3):
            with self.subTest(steps=steps):
                torch.manual_seed(42)
                actor_cls, critic_cls = self.factory()
                actor = actor_cls(n_obs=3, n_act=2, num_envs=2, hidden_dim=16,
                                   init_scale=.01, device='cpu')
                qnet = critic_cls(n_obs=3, n_act=2, hidden_dim=32, num_atoms=11,
                                  v_min=-5., v_max=5., sim_type='', sim_dimension=8,
                                  seq_len=8, device='cpu')
                target = copy.deepcopy(qnet).eval()
                states = torch.randn(2, 32 + steps, 3)
                data = dict(
                    observations=states[:, :32].flatten(0, 1), actions=torch.randn(64, 2),
                    next=dict(observations=states[:, steps:32+steps].flatten(0, 1),
                              rewards=torch.randn(64).clamp(-1, 1),
                              dones=torch.zeros(64, dtype=torch.long),
                              truncations=torch.zeros(64, dtype=torch.long),
                              effective_n_steps=torch.full((64,), steps, dtype=torch.long)),
                    mask=torch.ones(64, dtype=torch.bool), weights=torch.ones(64),
                    _sequence_length=32, _successor_states=states,
                    _successor_indices=torch.arange(32)[None, :].expand(2, -1) + steps,
                )
                data['mask'][-3:] = False
                captured = {}
                projection = target.projection

                def capture_projection(observations, *args):
                    captured['successor'] = observations.detach().clone()
                    return projection(observations, *args)

                target.projection = capture_projection
                hook = qnet.register_forward_pre_hook(
                    lambda module, args: captured.update(current=args[0].detach().clone()))
                namespace = dict(
                    torch=torch, F=F, autocast=autocast, amp_device_type='cpu',
                    amp_dtype=torch.bfloat16, amp_enabled=False,
                    actor=actor, qnet=qnet, qnet_target=target,
                    envs=SimpleNamespace(asymmetric_obs=False), use_rnn=True, use_drive=False, use_shared_memory=False,
                    use_per=True, use_per_beta=True, use_segments=True,
                    policy_noise=.001, noise_clip=.5, action_low=-1., action_high=1.,
                    scaler=GradScaler(enabled=False),
                    q_optimizer=torch.optim.AdamW(qnet.parameters(), lr=3e-4),
                    actor_optimizer=torch.optim.AdamW(actor.parameters(), lr=3e-4),
                    args=SimpleNamespace(disable_bootstrap=False, gamma=.99,
                                         use_cdq=True, use_grad_norm_clipping=True, max_grad_norm=1.),
                )
                functions = [n for n in self.train.body if isinstance(n, ast.FunctionDef)
                             and n.name in ('update_main', 'update_pol')]
                exec(compile(ast.Module(body=functions, type_ignores=[]), '<production updates>', 'exec'), namespace)
                main = namespace['update_main'](data)
                torch.testing.assert_close(captured['current'], data['observations'])
                torch.testing.assert_close(captured['successor'], data['next']['observations'])
                self.assertTrue(all(p.grad is None for p in target.parameters()))
                qnet.requires_grad_(False)
                before = actor.memory.lstm.weight_ih_l0.detach().clone()
                policy = namespace['update_pol'](data)
                self.assertTrue(torch.isfinite(main['qf_loss']))
                self.assertTrue(torch.isfinite(policy['actor_loss']))
                self.assertGreater(actor.memory.lstm.weight_ih_l0.grad.abs().sum().item(), 0)
                self.assertFalse(torch.equal(before, actor.memory.lstm.weight_ih_l0))
                hook.remove()


if __name__ == '__main__':
    unittest.main()
