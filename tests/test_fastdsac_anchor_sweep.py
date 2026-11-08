"""Validate lambda-only suggestions through the normal configuration entry point."""
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import pyro
import torch

from pufferlib import pufferl
from pufferlib.fast_dsac import tools
from pufferlib.fast_dsac.train import _configuration
from pufferlib.fast_dsac.settings import resolve_vector_units


def test_anchor_lambda_sweep_preserves_other_settings():
    torch.set_num_threads(1)
    flags = '''--agent fastdsac --fastdsac-network drive_lstm_shared
        --fastdsac-dense-history --fastdsac-timeout-bootstrap ppo_proxy
        --fastdsac-platform-rounding ceil
        --fastdsac-config configs/fastdsac/shared_sweep_base.json
        --fastdsac-experiments-config configs/fastdsac/anchor_lambda_sweep.json
        --fastdsac.actor-learning-rate 0.00009777162168810082
        --fastdsac.actor-learning-rate-end 0.00009777162168810082
        --fastdsac.critic-learning-rate 0.002712125221249977
        --fastdsac.critic-learning-rate-end 0.002712125221249977
        --fastdsac.tau 0.1240300366861746
        --fastdsac.log-std-init -2.117935711382161
        --fastdsac.weight-decay 0.131730523158611
        --fastdsac.anchor-path /test/anchor.pt
        --train.seed 42 --train.total-timesteps 200000000
        --train.batch-size 524288 --train.rollout-horizon 32
        --train.train-interval-agent-steps 16384
        --vec.num-workers 8 --vec.num-envs 8 --vec.batch-size 4
        --eval.eval-interval 500 --swanlab --max-runs 4'''.split()
    with patch.object(sys, 'argv', ['check', *flags]):
        args = pufferl.load_config('puffer_drive')
    expected, _, _, _ = _configuration('puffer_drive', args)
    space = json.loads(Path('configs/fastdsac/anchor_lambda_sweep.json').read_text())['sweep']
    assert tools._space_paths(space) == ['fastdsac.anchor_lambda']
    assert (space['metric'], space['goal']) == ('eval/hr_mean_did_collide', 'minimize')
    suggestions = []

    def train(env_name, args):
        native, config, _, checkpoint = _configuration(env_name, args)
        assert checkpoint is None
        for key, value in vars(expected).items():
            if key != 'anchor_lambda':
                assert getattr(native, key) == value, key
        assert 1e-6 <= native.anchor_lambda <= 3e-3
        assert set(args['fastdsac_experiment']['parameters']) == {'fastdsac.anchor_lambda'}
        native.num_envs = 8192
        resolve_vector_units(native, config, 8192)
        assert native.total_timesteps * 8192 == 200007680
        suggestions.append(native.anchor_lambda)
        return [{'eval/hr_mean_did_collide': 0.1 + native.anchor_lambda,
                 'uptime': 100., 'agent_steps': 200007680,
                 'fastdsac/vector_steps': native.total_timesteps}]

    with pyro.get_param_store().scope():
        tools.sweep('puffer_drive', args, train_fn=train, downsample_fn=pufferl.downsample)
    assert len(suggestions) == 4
    assert math.isclose(suggestions[0], 0.0001, rel_tol=1e-12)
