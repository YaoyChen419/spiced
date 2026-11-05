"""Exercise the real round-two launcher and Protein through native configuration."""
import copy
import json
import shlex
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import pyro
from pufferlib import pufferl
from pufferlib.fast_dsac import tools
from pufferlib.fast_dsac.train import _configuration
from pufferlib.fast_dsac.settings import resolve_vector_units


class RoundTwo(unittest.TestCase):
 def test_real_search_keeps_trial002_and_maps_replay_controls(self):
  torch.set_num_threads(1)
  command=Path('scripts/fastdsac_shared_sweep_round2.sh').read_text().split(
      'exec python -m pufferlib.pufferl sweep puffer_drive',1)[1]
  flags=shlex.split(command.replace('\\\n',' '))
  with patch.object(sys,'argv',['configuration',*flags]):
   args=pufferl.load_config('puffer_drive')
  self.assertEqual(args['max_runs'],8)
  self.assertEqual(args['train']['total_timesteps'],200000000)
  args['max_runs']=3
  before=copy.deepcopy(args)
  base=json.loads(Path('configs/fastdsac/shared_sweep_round2_base.json').read_text())
  trials=[]
  def fake_train(env_name,args):
   native,c,_,_=_configuration(env_name,args)
   resolve_vector_units(native,c,8192)
   for key in ('actor_learning_rate','critic_learning_rate','actor_learning_rate_end',
               'critic_learning_rate_end','log_std_init','weight_decay'):
    self.assertEqual(getattr(native,key),base[key])
   self.assertIn(native.buffer_size,(64,128,256))
   self.assertTrue(.5<=native.max_grad_norm<=5)
   self.assertTrue(native.use_grad_norm_clipping)
   per=c['fastdsac_replay_spec']
   self.assertTrue(0<=per['per_alpha']<=1)
   self.assertTrue(0<=per['per_beta0']<=1)
   self.assertTrue(per['per_beta_enabled'])
   self.assertTrue(per['prioritized_replay'])
   self.assertEqual(per['per_sequence_length'],32)
   self.assertTrue(c['fastdsac_dense_history'])
   self.assertEqual(native.compile_mode,'default')
   self.assertEqual(args['train']['train_interval_agent_steps'],16384)
   self.assertEqual(native.total_timesteps*8192,200007680)
   if not trials:
    self.assertEqual(native.buffer_size,128)
    self.assertAlmostEqual(native.max_grad_norm,1)
    self.assertAlmostEqual(per['per_alpha'],.4)
    self.assertAlmostEqual(per['per_beta0'],.4)
   trials.append(copy.deepcopy(args))
   return [{'eval/sp_score':.9+.001*len(trials),'uptime':100.,
            'agent_steps':200007680,'fastdsac/vector_steps':native.total_timesteps}]
  # Each real sweep starts a fresh process; isolate Pyro globals in this suite.
  with pyro.get_param_store().scope():
   tools.sweep('puffer_drive',args,train_fn=fake_train,downsample_fn=pufferl.downsample)
  self.assertEqual(len(trials),3)
  self.assertEqual(args,before)
  self.assertEqual(len({x['swanlab_run_name'] for x in trials}),3)
