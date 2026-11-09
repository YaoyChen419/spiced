"""Four-dimensional search keeps native tau/decay fixed and covers each initial stratum."""
import copy,json,math,sys
from pathlib import Path
from unittest.mock import patch
import pyro
import torch
from pufferlib import pufferl
from pufferlib.fast_dsac import tools
from pufferlib.fast_dsac.train import _configuration
from pufferlib.fast_dsac.settings import resolve_vector_units
from pufferlib.sweep import Hyperparameters


def test_joint_search_fixed_fields_and_initial_coverage():
    torch.set_num_threads(1)
    flags='''--agent fastdsac --fastdsac-network drive_lstm_shared
      --fastdsac-dense-history --fastdsac-timeout-bootstrap ppo_proxy
      --fastdsac-platform-rounding ceil
      --fastdsac-config configs/fastdsac/shared_sweep_base.json
      --fastdsac-experiments-config configs/fastdsac/shared_joint_search.json
      --fastdsac.tau 0.1 --fastdsac.weight-decay 0.1 --fastdsac.anchor-lambda 0
      --train.seed 42 --train.total-timesteps 200000000
      --train.batch-size 524288 --train.rollout-horizon 32
      --train.train-interval-agent-steps 16384
      --vec.num-workers 8 --vec.num-envs 8 --vec.batch-size 4
      --fastdsac-per.prioritized-replay True --fastdsac-per.per-alpha 0.4
      --fastdsac-per.per-beta0 0.4 --fastdsac-per.per-beta-enabled True
      --fastdsac-per.per-eps 1e-6 --fastdsac-per.per-sequence-length 32
      --eval.eval-interval 500 --swanlab --max-runs 20
      --fastdsac-sweep-initial-samples 8'''.split()
    with patch.object(sys,'argv',['check',*flags]):
        args=pufferl.load_config('puffer_drive')
    before=copy.deepcopy(args)
    base=json.loads(Path('configs/fastdsac/shared_sweep_base.json').read_text())
    space=json.loads(Path('configs/fastdsac/shared_joint_search.json').read_text())['sweep']
    hp=Hyperparameters(space,verbose=False)
    assert set(tools._space_paths(space)) == {
        'fastdsac.actor_learning_rate','fastdsac.critic_learning_rate',
        'fastdsac.log_std_init','fastdsac.std_min'}
    trials=[]
    def train(env_name,args):
        native,c,_,checkpoint=_configuration(env_name,args)
        assert checkpoint is None and native.anchor_lambda==0
        varied=set(space['fastdsac'])|{'actor_learning_rate_end','critic_learning_rate_end'}
        for k,v in base.items():
            if k not in varied:assert getattr(native,k)==v,k
        for k,bounds in space['fastdsac'].items():
            assert bounds['min']-1e-12<=getattr(native,k)<=bounds['max']+1e-12,k
        assert native.actor_learning_rate==native.actor_learning_rate_end
        assert native.critic_learning_rate==native.critic_learning_rate_end
        assert native.std_min<native.log_std_init<native.std_max
        assert c['fastdsac_dense_history']
        assert (c['fastdsac_replay_spec']['per_alpha'],c['fastdsac_replay_spec']['per_beta0'])==(.4,.4)
        native.num_envs=8192;resolve_vector_units(native,c,8192)
        assert native.total_timesteps*8192==200007680
        trials.append(copy.deepcopy(args))
        return [{'eval/sp_score':.9+.01*math.sin(len(trials)),
                 'uptime':100.,'agent_steps':200007680,'fastdsac/vector_steps':native.total_timesteps}]
    with pyro.get_param_store().scope():
        tools.sweep('puffer_drive',args,train_fn=train,downsample_fn=pufferl.downsample)
    assert args==before and len(trials)==20
    assert [t['fastdsac_search_phase'] for t in trials]==['center']+['stratified']*8+['protein']*11
    for k,bounds in space['fastdsac'].items():
        assert math.isclose(trials[0]['fastdsac'][k],bounds['mean'],rel_tol=1e-12)
    rows=[hp.from_dict(t) for t in trials[1:9]]
    for dimension in range(4):
        bins=[int((row[dimension]+1)*4) for row in rows]
        assert sorted(bins)==list(range(8)),bins
