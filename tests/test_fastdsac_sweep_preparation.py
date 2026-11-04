import copy,json,sys,math,shlex
from pathlib import Path
from unittest.mock import patch
import torch
from pufferlib import pufferl
from pufferlib.fast_dsac import tools
from pufferlib.fast_dsac.train import _configuration
torch.set_num_threads(1)

import unittest

class FastDSACSweepPreparation(unittest.TestCase):
 def test_mock_sweep_contract(self):
  base=['--agent','fastdsac','--fastdsac-network','drive_lstm_shared','--fastdsac-config','configs/fastdsac/shared_sweep_base.json','--fastdsac-experiments-config','configs/fastdsac/shared_sweep_space.json','--train.seed','42','--train.batch-size','524288','--train.rollout-horizon','32','--train.train-interval-agent-steps','16384','--train.checkpoint-interval','500000','--eval.eval-interval','500','--eval.render-human-replay-eval','False','--eval.render-self-play-eval','False','--fastdsac-per.per-alpha','.4','--fastdsac-per.per-beta0','.4','--fastdsac-per.per-beta-enabled','True','--fastdsac-per.per-sequence-length','32','--swanlab','--swanlab-run-name','local-mock-sweep']
  base += ['--fastdsac-dense-history','--fastdsac-timeout-bootstrap','ppo_proxy']
  base += ['--fastdsac-per.prioritized-replay','True','--fastdsac-per.per-eps','1e-6']
  def load(*extra):
   with patch.object(sys,'argv',['config',*base,*extra]):return pufferl.load_config('puffer_drive')
  called=[]
  def no_train(*a,**kw):called.append(1);raise AssertionError('must not start a trial')
  for flags in [[],['--max-runs','2'],['--train.total-timesteps','300000000']]:
   try:tools.sweep('puffer_drive',load(*flags),train_fn=no_train,downsample_fn=pufferl.downsample)
   except Exception as e:assert 'explicit' in str(e),str(e)
   else:raise AssertionError('missing budget accepted')
  assert not called
  print('PASS missing budget rejected before training')
  args=load('--max-runs','2','--train.total-timesteps','300000000')
  before=copy.deepcopy(args);trials=[];observed=[]
  class Search:
   def __init__(self,space):self.space=space;self.index=0
   def suggest(self,trial):
    self.index+=1
    values={'actor_learning_rate':.0003 if self.index==1 else .0001,'critic_learning_rate':.0003 if self.index==1 else .0008,'log_std_init':-2 if self.index==1 else -2.5,'weight_decay':.1 if self.index==1 else .03}
    trial.setdefault('fastdsac',{}).update(values)
   def observe(self,trial,score,cost):observed.append((copy.deepcopy(trial),score,cost))
  def fake_train(env_name,args):
   native,config,device,checkpoint=_configuration(env_name,args)
   assert native.seed==42 and native.buffer_size==128 and native.actor_hidden_dim==512 and native.critic_hidden_dim==256
   assert native.actor_learning_rate==native.actor_learning_rate_end
   assert native.critic_learning_rate==native.critic_learning_rate_end
   assert not native.obs_normalization and not native.reward_normalization
   assert config['fastdsac_network']=='drive_lstm_shared'
   assert config['fastdsac_dense_history'] is True
   assert native.compile_mode == 'default'
   assert native.num_updates == 2 and native.policy_frequency == 2
   assert args['train']['train_interval_agent_steps'] == 16384
   assert config['fastdsac_collection_spec']['sequence_length']==32
   assert config['fastdsac_replay_spec']['per_alpha']==.4
   trials.append(copy.deepcopy(args))
   return [{'eval/sp_score':.2,'uptime':1.,'agent_steps':100,'fastdsac/vector_steps':1}, {'eval/sp_score':.8,'uptime':2.,'agent_steps':300000000,'fastdsac/vector_steps':36622}]
  with patch('pufferlib.sweep.Protein',Search):tools.sweep('puffer_drive',args,train_fn=fake_train,downsample_fn=pufferl.downsample)
  assert args==before
  assert len(trials)==len(observed)==2
  assert all(row[1]==.8 for row in observed)
  assert trials[0]['swanlab_run_name']!=trials[1]['swanlab_run_name']
  assert trials[0]['fastdsac']['actor_learning_rate']==.0003
  print('PASS SwanLab dispatch, trial isolation, LR linking, native config mapping and final-eval-only feedback')
  # Exercise the actual Protein search space without launching an environment.
  space=json.loads(Path('configs/fastdsac/shared_sweep_space.json').read_text())['sweep']
  for key in ('actor_learning_rate','critic_learning_rate'):
   assert space['fastdsac'][key]['min'] == 1e-5
   assert space['fastdsac'][key]['max'] == 3e-3
  assert space['fastdsac']['log_std_init']['min'] == -4
  assert space['fastdsac']['log_std_init']['max'] == 0
  assert space['fastdsac']['weight_decay']['max'] == .3
  from pufferlib.sweep import Protein
  search=Protein({k:v for k,v in space.items() if k!='method'})
  trial=copy.deepcopy(args);search.suggest(trial)
  for k,node in space['fastdsac'].items():assert math.isclose(trial['fastdsac'][k],node['mean'],rel_tol=1e-12,abs_tol=1e-12),(k,trial['fastdsac'][k])
  print('PASS real Protein accepts search space and proposes baseline center first')
  # Real Protein must accept feedback and propose a subsequent trial.
  tools.sweep("puffer_drive", args, train_fn=fake_train, downsample_fn=pufferl.downsample)
  # Explicit endpoint remains authoritative.
  fixed=load('--max-runs','1','--train.total-timesteps','300000000','--fastdsac.actor-learning-rate-end','.00005')
  captured=[]
  def endpoint_train(env_name,args):
   assert args['fastdsac']['actor_learning_rate_end']==.00005
   captured.append(True)
   return [{'eval/sp_score':.8,'uptime':1.,'agent_steps':300000000,'fastdsac/vector_steps':36622}]
  with patch('pufferlib.sweep.Protein',Search):tools.sweep('puffer_drive',fixed,train_fn=endpoint_train,downsample_fn=pufferl.downsample)
  assert captured==[True]
  print('PASS explicit LR endpoint respected; no simulator, online logger or actual trial was started')

 def test_round1_launcher_configuration(self):
  command = Path('scripts/fastdsac_shared_sweep_round1.sh').read_text().split(
      'exec python -m pufferlib.pufferl sweep puffer_drive',1)[1]
  flags = shlex.split(command.replace('\\\n',' '))
  with patch.object(sys,'argv',['configuration',*flags]):
   args = pufferl.load_config('puffer_drive')
  native,config,_,_ = _configuration('puffer_drive',args)
  assert args['max_runs'] == 8 and args['train']['total_timesteps'] == 200000000
  assert config['fastdsac_dense_history'] is True
  assert native.compile_mode == 'default' and native.compile is True
  assert native.seed == 42 and native.buffer_size == 128 and native.batch_size == 32768
  assert native.num_updates == 2 and native.policy_frequency == 2
  from pufferlib.fast_dsac.settings import resolve_vector_units
  resolve_vector_units(native,config,8192)
  assert native.total_timesteps == (200000000 + 8191) // 8192
  resolution = config['fastdsac_platform_projection']['agent_unit_resolution']
  assert resolution['train.total_timesteps']['requested_agent_steps'] == 200000000
  assert 0 <= resolution['train.total_timesteps']['overshoot_agent_steps'] < 8192
  assert native.eval_interval == 500 * 524288 // 8192
  assert native.save_interval == 500000 * 524288 // 8192
  assert config['fastdsac_collection_spec']['timeout_bootstrap'] == 'ppo_proxy'
  assert config['fastdsac_replay_spec']['prioritized_replay'] is True
  assert config['fastdsac_replay_spec']['per_alpha'] == .4
  assert config['fastdsac_replay_spec']['per_beta0'] == .4
  assert config['fastdsac_replay_spec']['per_sequence_length'] == 32

if __name__ == '__main__':
 unittest.main()
