"""Check beta0-only comparisons and schedule-preserving early completion."""
import copy,json,shlex,sys,unittest
from pathlib import Path
from unittest.mock import patch
from pufferlib import pufferl
from pufferlib.fast_dsac.train import _configuration
from pufferlib.fast_dsac.settings import resolve_vector_units,training_stop_step,beta_value

class BetaControls(unittest.TestCase):
 def test_beta_controls_keep_original_horizon_and_baseline(self):
  text=Path('scripts/fastdsac_trial002_beta_controls.sh').read_text()
  self.assertIn('for beta0 in 0 0.2 0.6; do',text)
  command=text.split('python -m pufferlib.pufferl train puffer_drive',1)[1].rsplit('done',1)[0]
  base=json.loads(Path('configs/fastdsac/shared_sweep_round2_base.json').read_text())
  for beta0 in ('0','0.2','0.6'):
   flags=shlex.split(command.replace('\\\n',' ').replace('${beta0}',beta0).replace('$beta0',beta0))
   with patch.object(sys,'argv',['configuration',*flags]):args=pufferl.load_config('puffer_drive')
   native,c,_,checkpoint=_configuration('puffer_drive',args)
   self.assertIsNone(checkpoint)
   for k,v in base.items():self.assertEqual(getattr(native,k),v,k)
   self.assertTrue(c['fastdsac_dense_history'])
   self.assertEqual(args['train']['train_interval_agent_steps'],16384)
   per=c['fastdsac_replay_spec']
   self.assertEqual(per['per_alpha'],.4)
   self.assertEqual(per['per_beta0'],float(beta0))
   self.assertTrue(per['per_beta_enabled'])
   native.num_envs=8192  # Runtime obtains this from DriveTransitions before projection.
   resolve_vector_units(native,c,8192)
   horizon=native.total_timesteps
   stop=training_stop_step(native,c)
   self.assertEqual(stop,(75000000+8191)//8192)
   self.assertEqual(native.total_timesteps,horizon)
   self.assertEqual(horizon*8192,200007680)
   self.assertEqual(beta_value(per,0,horizon*8192),float(beta0))
   self.assertAlmostEqual(beta_value(per,stop*8192,horizon*8192),
      float(beta0)+(1-float(beta0))*stop/horizon)
   self.assertLess(beta_value(per,stop*8192,horizon*8192),1)
   no_cutoff=copy.deepcopy(c);no_cutoff['fastdsac_stop_agent_steps']=None
   self.assertEqual(training_stop_step(native,no_cutoff),horizon)
   for bad in (0,-1,True,300000000):
    bad_c=copy.deepcopy(c);bad_c['fastdsac_stop_agent_steps']=bad
    with self.assertRaises(ValueError):training_stop_step(native,bad_c)
