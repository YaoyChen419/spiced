"""Check the actual launcher keeps the LR003 configuration for each option."""
import json
import shlex
import sys
from pathlib import Path
from unittest.mock import patch

from pufferlib import pufferl
from pufferlib.fast_dsac.train import _configuration
from pufferlib.fast_dsac.settings import resolve_vector_units


def test_critic_lr_launcher_is_single_factor():
    script = Path('scripts/fastdsac_critic_lr_debug.sh').read_text()
    rates = next(line.split('set -- ', 1)[1].split() for line in script.splitlines()
                 if 'set -- ' in line)
    assert rates == ['0.0024', '0.0027', '0.0030']
    command = script.split('python -m pufferlib.pufferl train puffer_drive', 1)[1].rsplit('done', 1)[0]
    expected = json.loads(Path('configs/fastdsac/shared_sweep_base.json').read_text())
    expected.update(actor_learning_rate=9.102703266240237e-5,
                    actor_learning_rate_end=9.102703266240237e-5,
                    log_std_init=-2.117935711382161, weight_decay=0.131730523158611)
    for rate in rates + ['0.002098244363096211']:
        flags = shlex.split(command.replace('\\\n', ' ').replace('${critic_lr}', rate).replace('$critic_lr', rate))
        with patch.object(sys, 'argv', ['check', *flags]):
            args = pufferl.load_config('puffer_drive')
        native, config, _, checkpoint = _configuration('puffer_drive', args)
        assert checkpoint is None and not args.get('load_model_path')
        for key, value in expected.items():
            if key not in ('critic_learning_rate', 'critic_learning_rate_end'):
                assert getattr(native, key) == value, key
        assert native.critic_learning_rate == native.critic_learning_rate_end == float(rate)
        assert native.anchor_lambda == 0
        assert config['fastdsac_dense_history']
        per = config['fastdsac_replay_spec']
        assert (per['per_alpha'], per['per_beta0'], per['per_sequence_length']) == (.4, .4, 32)
        assert per['per_beta_enabled']
        native.num_envs = 8192
        resolve_vector_units(native, config, 8192)
        assert native.total_timesteps * 8192 == 200007680
