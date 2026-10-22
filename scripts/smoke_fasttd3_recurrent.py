"""Small real-Drive training runs, including an exact ft-per MLP comparison."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument('--device', default='cpu')
parser.add_argument('--compile', action='store_true')
parser.add_argument('--mlp', action='store_true', help='Disable recurrence')
parser.add_argument('--encoder', choices=('mlp', 'drive'), default='drive')
parser.add_argument('--uniform', action='store_true')
parser.add_argument('--horizon', type=int, default=4)
parser.add_argument('--full-size', action='store_true')
parser.add_argument('--async-workers', action='store_true')
parser.add_argument('--compare-baseline', action='store_true')
options = parser.parse_args()
sys.argv = sys.argv[:1]

import torch
from pufferlib.pufferl import NoLogger, load_config, load_env, load_fasttd3_policy
from pufferlib.fast_td3_train import train
from pufferlib.fast_td3_recurrent import RecurrentActor, SharedRecurrentActor, recurrent_action
from pufferlib.ocean.drive.drive import save_map_binary


class Logger(NoLogger):
    def close(self, model_path):
        self.path = model_path


torch.set_num_threads(1)
args = load_config('puffer_drive')
args['wandb'] = args['neptune'] = False
with tempfile.TemporaryDirectory(prefix='ftper-lstm-smoke-') as folder:
    folder = Path(folder)
    map_data = json.loads(Path('resources/drive/sanity/sanity_jsons/two_agent_forward_goal_in_front.json').read_text())
    map_data['scenario_id'] = str(map_data['scenario_id'])
    save_map_binary(map_data, folder / 'map_000.bin', 0)
    args['env'].update(num_agents=8, num_maps=1, map_dir=str(folder), episode_length=75,
                       termination_mode=0, resample_frequency=150, action_type='continuous')
    args['vec'].update(backend='Multiprocessing' if options.async_workers else 'Serial',
                       num_workers=2 if options.async_workers else 1,
                       num_envs=2 if options.async_workers else 1, batch_size=1)
    args['train'].update(device=options.device, compile=options.compile, amp=options.device=='cuda',
                         total_timesteps=1024, batch_size=max(32, options.horizon * 2),
                         buffer_size=max(16, options.horizon) * 2,
                         actor_hidden_dim=512 if options.full_size else 16,
                         critic_hidden_dim=1024 if options.full_size else 32,
                         num_atoms=101 if options.full_size else 11,
                         per_sequence_length=options.horizon,
                         actor_encoder=options.encoder, critic_encoder=options.encoder,
                         use_rnn=not options.mlp,
                         shared_drive_memory=not options.mlp and options.encoder == 'drive',
                         prioritized_replay=not options.uniform,
                         learning_starts=0, train_interval_agent_steps=32,
                         checkpoint_interval=0, data_dir=str(folder / 'checkpoints'))
    args['rnn_name'] = None if options.mlp else 'Recurrent'
    for key in ('self_play_eval', 'human_replay_eval', 'wosac_realism_eval'):
        args['eval'][key] = False
    args['eval']['eval_interval_agent_steps'] = 0

    def run(function, suffix):
        config = copy.deepcopy(args)
        logger = Logger(config)
        logger.run_id = suffix
        logs = function('puffer_drive', args=config, logger=logger)
        for row in logs:
            for key in ('actor_loss', 'qf_loss', 'actor_grad_norm', 'critic_grad_norm'):
                if key in row:
                    assert torch.isfinite(torch.as_tensor(row[key])).all(), (key, row[key])
        checkpoint = torch.load(logger.path, map_location='cpu', weights_only=False)
        for key in ('actor_state_dict', 'qnet_state_dict', 'qnet_target_state_dict'):
            assert all(torch.isfinite(p).all() for p in checkpoint[key].values())
        return checkpoint, logger.path

    if options.compare_baseline:
        assert options.mlp and options.encoder == 'mlp' and not options.compile and options.device == 'cpu'
        source = folder / 'baseline_trainer.py'
        source.write_bytes(subprocess.check_output(['git', 'show', 'ft-per:pufferlib/fast_td3_train.py']))
        spec = importlib.util.spec_from_file_location('ft_per_baseline', source)
        baseline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline)
        reference, _ = run(baseline.train, 'baseline')
    saved, checkpoint_path = run(train, 'current')
    if options.compare_baseline:
        for key in ('actor_state_dict', 'qnet_state_dict', 'qnet_target_state_dict',
                    'obs_normalizer_state', 'critic_obs_normalizer_state'):
            assert saved[key].keys() == reference[key].keys()
            for name in saved[key]:
                assert torch.equal(saved[key][name], reference[key][name]), (key, name)
        assert saved['agent_steps'] == reference['agent_steps']

    if not options.mlp:
        torch.manual_seed(42)
        encoder = saved['args'].get('actor_encoder_kwargs')
        n_obs = encoder['observation_size'] if encoder else saved['actor_state_dict']['memory.encoder.0.weight'].shape[1]
        actor_cls = SharedRecurrentActor if saved['args'].get('shared_drive_memory', False) else RecurrentActor
        initial = actor_cls(n_obs=n_obs,
                                  n_act=saved['actor_state_dict']['fc_mu.0.weight'].shape[0],
                                  num_envs=8, hidden_dim=args['train']['actor_hidden_dim'],
                                  init_scale=.01, device=options.device, encoder_kwargs=encoder)
        key = 'memory.lstm.weight_hh_l0'
        assert not torch.equal(initial.state_dict()[key].cpu(), saved['actor_state_dict'][key])

    args['load_model_path'] = checkpoint_path
    env = load_env('puffer_drive', args)
    actor, normalizer = load_fasttd3_policy(args, env, 'puffer_drive')
    with torch.no_grad():
        obs = torch.zeros(8, env.single_observation_space.shape[0], device=options.device)
        normalized = obs if isinstance(normalizer, torch.nn.Identity) else normalizer(obs, update=False)
        actions = recurrent_action(actor, normalized, {})
        assert torch.isfinite(actions).all()
    env.close()
    print('SMOKE_RESULT ' + json.dumps(dict(
        device=options.device, compile=options.compile, mlp=options.mlp, encoder=options.encoder,
        uniform=options.uniform, async_workers=options.async_workers, horizon=options.horizon,
        full_size=options.full_size,
        exact_baseline_match=options.compare_baseline, agent_steps=saved['agent_steps'],
    )))
