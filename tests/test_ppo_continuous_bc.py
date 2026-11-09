"""Gaussian BC adapter numerical/checkpoint contracts; no simulator training."""
import tempfile,unittest
from pathlib import Path
import torch
from examples.train_bc_policy import BCPolicy,save_checkpoint,load_bc_policy

class ContinuousBC(unittest.TestCase):
 def test_gaussian_loss_gradient_and_checkpoint(self):
  torch.set_num_threads(1)
  kwargs=dict(obs_dim=1125,input_size=128,max_partner_objects=31,partner_features=7,
              max_road_objects=128,road_features=7,ego_dim=12,hidden_size=512,
              output_sizes=[51,51,127],action_type='continuous')
  torch.manual_seed(42)
  policy=BCPolicy(**kwargs)
  obs=torch.zeros(8,1125);obs[:,:12]=.01
  actions=torch.tensor([[-1.,0.,1.]]).expand(8,-1)
  dist=policy.get_action_dist_logits(obs)
  self.assertEqual(dist.loc.shape,(8,3))
  self.assertFalse(hasattr(policy,'log_std'))
  self.assertFalse(hasattr(policy,'mu'))
  features=policy.encode_observations(obs)
  loc,scale=policy.actor(features).split(3,dim=-1)
  torch.testing.assert_close(dist.loc,loc)
  torch.testing.assert_close(dist.scale,torch.nn.functional.softplus(scale)+1e-4)
  torch.testing.assert_close(policy.actor.bias,torch.zeros(6))
  torch.testing.assert_close(policy.actor.weight @ policy.actor.weight.T,
      torch.eye(6)*.0001,atol=1e-8,rtol=1e-4)
  expected=dist.log_prob(actions).mean()
  loss=-policy._log_prob(obs,actions)
  torch.testing.assert_close(loss,-expected)
  loss.backward()
  self.assertTrue(torch.isfinite(policy.actor.weight.grad).all())
  self.assertIsNotNone(policy.ego_encoder[0].weight.grad)
  with tempfile.TemporaryDirectory() as d:
   path=str(Path(d)/'anchor.pt')
   save_checkpoint(path,policy,{'val_loss':float(loss.detach())})
   frozen,_=load_bc_policy(path,device='cpu',**kwargs)
   self.assertTrue(all(not p.requires_grad for p in frozen.parameters()))
   torch.testing.assert_close(dist.loc,frozen.get_action_dist_logits(obs).loc)
   with self.assertRaisesRegex(ValueError,'action_type'):
    load_bc_policy(path,device='cpu',**dict(kwargs,action_type='discrete'))

 def test_discrete_model_matches_original_author_initialization(self):
  import ast,subprocess
  import examples.train_bc_policy as module
  source=subprocess.check_output(['git','show','9702c419:examples/train_bc_policy.py'],text=True)
  node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='BCPolicy')
  scope=dict(vars(module))
  exec(compile(ast.Module(body=[node],type_ignores=[]),'<author BCPolicy>','exec'),scope)
  kwargs=dict(obs_dim=1125,input_size=128,max_partner_objects=31,partner_features=7,
              max_road_objects=128,road_features=7,ego_dim=12,hidden_size=512,
              output_sizes=[51,51,127])
  torch.manual_seed(42);old=scope['BCPolicy'](**kwargs)
  torch.manual_seed(42);new=BCPolicy(**kwargs)
  self.assertEqual(list(old.state_dict()),list(new.state_dict()))
  for k,v in old.state_dict().items():torch.testing.assert_close(v,new.state_dict()[k],rtol=0,atol=0)

 def test_continuous_data_retains_legal_minus_one_and_fractional_labels(self):
  import numpy as np
  from types import SimpleNamespace
  from unittest.mock import patch
  from pufferlib.ocean.drive.drive import Drive,binding
  labels=np.array([[-1.,0.,1.],[.12345,-.23456,.34567]],dtype=np.float32)
  env=SimpleNamespace(dynamics_model='delta_local',_action_type_flag=1,num_agents=1,
      num_obs=1125,ego_features=12,c_envs=None,
      _hash_pair=lambda o,a:hash((o.tobytes(),a.tobytes())))
  def collect(c,actions,observations,continuous):
   assert continuous is True
   actions[:]=np.nan;actions[:2,0]=labels;observations[:]=0
  with patch.object(binding,'vec_collect_expert_data',side_effect=collect):
   total,_=Drive._prepare_human_data(env,continuous=True)
  self.assertEqual(total,2)
  torch.testing.assert_close(env.expert_actions_continuous,torch.from_numpy(labels),rtol=0,atol=0)

 def test_logging_adapter_preserves_payload_and_step_sequence(self):
  from unittest.mock import patch
  from types import SimpleNamespace
  from examples import bc_swanlab as logger
  import json
  with tempfile.TemporaryDirectory() as d:
   run=SimpleNamespace(dir=d)
   config={'dynamics_model':'delta_local','num_maps':200}
   with patch.object(logger.swanlab,'init',return_value=run), \
        patch.object(logger.swanlab,'log') as log, \
        patch.object(logger.swanlab,'finish') as finish:
    logger.start_run(config)
    a={'train/loss':1.25};b={'val/loss':.75};summary={'best_val_loss':.75}
    logger.log(a);logger.log(b);logger.log_summary(summary,run);logger.finish()
    self.assertEqual(log.call_args_list[0].args,(a,));self.assertEqual(log.call_args_list[0].kwargs,{'step':0})
    self.assertEqual(log.call_args_list[1].args,(b,));self.assertEqual(log.call_args_list[1].kwargs,{'step':1})
    self.assertEqual(log.call_args_list[2].args,(summary,));self.assertEqual(log.call_args_list[2].kwargs,{'step':1})
    self.assertEqual(json.loads((Path(d)/'bc_summary.json').read_text()),summary)
    finish.assert_called_once()


 def test_ppo_anchor_kl_dispatch(self):
  import ast
  source=ast.parse(Path('pufferlib/pufferl.py').read_text())
  node=next(n for n in ast.walk(source) if isinstance(n,ast.If)
            and n.lineno in range(500,600) and ast.unparse(n.test)=='isinstance(logits, torch.distributions.Normal)')
  mu=torch.randn(6,3,requires_grad=True)
  scale=torch.zeros(6,3,requires_grad=True)
  current=torch.distributions.Normal(mu,torch.nn.functional.softplus(scale)+1e-4)
  anchor=torch.distributions.Normal(torch.zeros(6,3),torch.ones(6,3)*.3)
  scope=dict(torch=torch,logits=current,anchor_logits_list=anchor)
  exec(compile(ast.Module(body=[node],type_ignores=[]),'<actual PPO KL branch>','exec'),scope)
  expected=torch.distributions.kl_divergence(
      torch.distributions.Independent(anchor,1),torch.distributions.Independent(current,1))
  torch.testing.assert_close(scope['per_sample_kl'],expected)
  scope['per_sample_kl'].mean().backward()
  self.assertGreater(float(mu.grad.abs().sum()),0)
  self.assertGreater(float(scale.grad.abs().sum()),0)
  self.assertTrue(torch.isfinite(mu.grad).all())
  old=[torch.randn(6,4),torch.randn(6,5)]
  ref=[torch.randn(6,4),torch.randn(6,5)]
  scope=dict(torch=torch,pufferlib=__import__('pufferlib'),logits=old,
             anchor_logits_list=ref,anchor_obs=torch.zeros(6,1125),device='cpu')
  exec(compile(ast.Module(body=[node],type_ignores=[]),'<actual discrete KL branch>','exec'),scope)
  expected=sum(torch.distributions.kl_divergence(
      torch.distributions.Categorical(logits=a),torch.distributions.Categorical(logits=b))
      for a,b in zip(ref,old))
  torch.testing.assert_close(scope['per_sample_kl'],expected)

 def test_environment_selects_continuous_anchor_loader(self):
  from types import SimpleNamespace
  from unittest.mock import patch
  from pufferlib.ocean.drive.drive import Drive,RegMode
  env=SimpleNamespace(reg_mode=RegMode.KL_ANCHOR,dynamics_model='delta_local',
      _action_type_flag=1,anchor_cpt_path='continuous.pt',num_obs=1125,
      max_partner_objects=31,partner_features=7,max_road_objects=128,road_features=7,ego_features=12)
  with patch('examples.train_bc_policy.load_bc_policy',return_value=(object(),{})) as load:
   Drive._init_regularization_strategy(env,device='cpu')
  self.assertEqual(load.call_args.kwargs['action_type'],'continuous')


 def test_standalone_bc_evaluator_adapter(self):
  from types import SimpleNamespace
  from scripts.evaluate_ppo_bc_policy import BCAdapter
  model=BCPolicy(obs_dim=1125,input_size=128,max_partner_objects=31,partner_features=7,
      max_road_objects=128,road_features=7,ego_dim=12,hidden_size=512,
      output_sizes=[],action_type='continuous').eval().requires_grad_(False)
  driver=SimpleNamespace(lambda_obs_idx=0,reward_veh_obs_idx=1,
                         reward_offroad_obs_idx=2,reward_goal_obs_idx=3)
  obs=torch.zeros(4,1125);original=obs.clone()
  dist,value=BCAdapter(model,driver).forward_eval(obs)
  expected_obs=obs.clone();expected_obs[:,:4]=torch.tensor([0.,-1.,-1.,1.])
  expected=model.get_action_dist_logits(expected_obs)
  torch.testing.assert_close(dist.loc,expected.loc,rtol=0,atol=0)
  torch.testing.assert_close(dist.scale,expected.scale,rtol=0,atol=0)
  torch.testing.assert_close(obs,original,rtol=0,atol=0)
  self.assertEqual(value.shape,(4,1))


 def test_author_evaluator_without_rendering(self):
  import numpy as np
  from types import SimpleNamespace
  from unittest.mock import Mock
  from pufferlib.ocean.benchmark.evaluator import Evaluator
  observations=np.zeros((4,1125),dtype=np.float32)
  info=[{'n':4,'score':.5,'collision_rate':.25,'collisions_per_agent':.25}]
  driver=SimpleNamespace(render=Mock(side_effect=AssertionError('render disabled')))
  env=SimpleNamespace(driver_env=driver,
      observation_space=SimpleNamespace(shape=(4,1125)),
      action_space=SimpleNamespace(shape=(4,3),low=np.full((4,3),-1),high=np.ones((4,3))),
      reset=lambda:(observations,{}),
      step=lambda actions,per_env_logs:(observations,np.zeros(4),np.zeros(4,dtype=bool),
                                       np.ones(4,dtype=bool),info))
  policy=SimpleNamespace(forward_eval=lambda obs,state:
      (torch.distributions.Normal(torch.zeros(4,3),torch.ones(4,3)),torch.zeros(4,1)))
  evaluator=Evaluator.__new__(Evaluator)
  evaluator.configs={'train':{'device':'cpu','use_rnn':False}}
  evaluator.sim_steps=1
  for mode in ('human_replay','self_play'):
   self.assertIs(evaluator._run_rollout(policy,env,mode,render_env_idx=None,per_env_logs=True),info)
  driver.render.assert_not_called()
