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
