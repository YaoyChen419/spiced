"""Check standard evaluation's actual environment inputs without a simulator."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from pufferlib.fast_dsac import evaluate as ev
from pufferlib.fast_dsac.settings import SHARED_ARCHITECTURE

class EvaluationSeed(unittest.TestCase):
 def test_standard_map_seed_is_one_and_policy_seed_is_unchanged(self):
  seen=[]
  config={'load_model_path':'test.pt','fastdsac_network':'drive_lstm_shared',
   'fastdsac_eval_mode':'stochastic','train':{'use_rnn':True},'vec':{'seed':42},
   'env':{'seed':42,'dynamics_model':'delta_local','lambda_value':0},
   'eval':{'backend':'PufferEnv','wosac_realism_eval':False,
    'human_replay_eval':True,'self_play_eval':True,
    'render_human_replay_eval':False,'render_self_play_eval':False}}
  native={'seed':42,'torch_deterministic':True}
  class Evaluator:
   def __init__(self,c):
    self.hr_eval_config=copy.deepcopy(c); self.sp_eval_config=copy.deepcopy(c)
   def rollout(self,policy,mode):seen.append(mode)
   def collect_stats(self):return {'eval/sp_score':.5}
  def load_env(name,c):
   assert c['env']['seed']==1 and c['vec']['seed']==1
   assert c['env']['capture_transitions'] is False
   return SimpleNamespace(close=lambda:None)
  with tempfile.TemporaryDirectory() as d, \
       patch.object(ev,'read_checkpoint',return_value={'args':native}), \
       patch.object(ev,'checkpoint_model_spec',return_value={'architecture':SHARED_ARCHITECTURE}), \
       patch.object(ev,'checkpoint_collection_spec',return_value={}), \
       patch.object(ev,'validate_selection'), patch.object(ev,'validate_timeout_selection'), \
       patch.object(ev,'_seed_evaluation') as seed, patch.object(ev,'_workdir'), \
       patch.object(ev,'load_policy',return_value=object()), \
       patch('pufferlib.pufferl.load_env',side_effect=load_env), \
       patch('pufferlib.ocean.benchmark.evaluator.Evaluator',Evaluator):
   result=ev._evaluate({'config':config,'standard':True,'wosac':False,'render':False,'root':d},Path(d))
   seed.assert_called_once_with(native)
  self.assertEqual(seen,['human_replay','self_play'])
  self.assertEqual(result['standard_environment_constructor_seed'],1)
  self.assertEqual(result['policy_rng_seed'],42)
  self.assertEqual(result['environment_reset_seed'],0)
  self.assertEqual(result['policy_mode'],'stochastic')
