"""Validate exact alpha controls against the existing successful baseline."""
import json,shlex,sys,unittest
from pathlib import Path
from unittest.mock import patch
from pufferlib import pufferl
from pufferlib.fast_dsac.train import _configuration
from pufferlib.fast_dsac.settings import resolve_vector_units,beta_value

class AlphaControls(unittest.TestCase):
 def test_three_fresh_training_commands_only_change_alpha_and_name(self):
  text=Path('scripts/fastdsac_trial002_alpha_controls.sh').read_text()
  self.assertIn('for alpha in 0 0.6 0.85; do',text)
  command=text.split('python -m pufferlib.pufferl train puffer_drive',1)[1].rsplit('done',1)[0]
  base=json.loads(Path('configs/fastdsac/shared_sweep_round2_base.json').read_text())
  for alpha in ('0','0.6','0.85'):
   flags=shlex.split(command.replace('\\\n',' ').replace('${alpha}',alpha).replace('$alpha',alpha))
   self.assertNotIn('--fastdsac-experiments-config',flags)
   with patch.object(sys,'argv',['configuration',*flags]):args=pufferl.load_config('puffer_drive')
   native,c,_,checkpoint=_configuration('puffer_drive',args)
   self.assertIsNone(checkpoint)
   for key,value in base.items():self.assertEqual(getattr(native,key),value,key)
   self.assertIsNone(args['load_model_path'])
   self.assertTrue(c['fastdsac_dense_history'])
   self.assertEqual(args['train']['train_interval_agent_steps'],16384)
   per=c['fastdsac_replay_spec']
   self.assertEqual(per['per_alpha'],float(alpha))
   self.assertEqual(per['per_beta0'],.4)
   self.assertTrue(per['per_beta_enabled'])
   self.assertTrue(per['prioritized_replay'])
   self.assertEqual(per['per_sequence_length'],32)
   self.assertEqual(beta_value(per,0,200000000),.4)
   self.assertEqual(beta_value(per,200000000,200000000),1.)
   self.assertEqual(args['swanlab_run_name'],f'FastDSAC-trial002-alpha{alpha}-beta0.4-seed42')
   resolve_vector_units(native,c,8192)
   self.assertEqual(native.total_timesteps*8192,200007680)
