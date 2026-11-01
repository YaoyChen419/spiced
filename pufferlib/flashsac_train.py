"""Independent SPiCED FlashSAC entry with explicit native recipe selection."""
import argparse
import json
import math
from pathlib import Path
import re
import shlex
import sys

from pufferlib.training_runtime import load_config


UPSTREAM = Path(__file__).resolve().parents[1] / 'third_party/flashsac'
TRAIN_KEYS = {'seed', 'torch_deterministic', 'total_timesteps', 'batch_size',
              'rollout_horizon', 'data_dir', 'device', 'checkpoint_interval'}
SECTION_ALIASES = {
    'flashsac_adapter.recipe': 'recipe',
    'flashsac_adapter.network': 'network',
    'flashsac_adapter.updates_per_receive': 'updates_per_receive',
    'flashsac.buffer_max_length': 'buffer_max_transitions',
    'flashsac.sample_batch_size': 'sample_batch_size',
    'flashsac.compile_mode': 'compile_mode',
    'flashsac_per.enabled': 'per',
    'flashsac_per.length': 'per_sequence_length',
    'flashsac_per.alpha': 'per_alpha',
    'flashsac_per.beta0': 'per_beta0',
    'flashsac_per.epsilon': 'per_eps',
}


def load_native_recipe(name, seed, total_steps, *, receive_size=None,
                       updates_per_receive=None, device=None, buffer_max_transitions=262144,
                       compile_mode='default', sample_batch_size=None, native_overrides=None):
    """Compose untouched upstream YAML with the chosen official script overrides."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    overrides = []
    if sample_batch_size is not None:
        if not isinstance(sample_batch_size, int) or sample_batch_size < 1:
            raise ValueError('sample_batch_size must be a positive integer')
    script = None
    if name != 'base':
        script = UPSTREAM / f'scripts/run_{name}.sh'
        for line in script.read_text().splitlines():
            match = re.search(r'--overrides\s+(\S+)', line)
            if match:
                value = shlex.split(match.group(1))[0]
                if '$' not in value:
                    overrides.append(value)
    # Shared experiment seed and interaction budget; native schedule formulas stay unchanged.
    overrides.extend((f'seed={seed}', f'num_env_steps={total_steps}',
                      f'agent.buffer_max_length={buffer_max_transitions}',
                      f'agent.compile_mode={compile_mode}'))
    if sample_batch_size is not None:
        overrides.append(f'agent.sample_batch_size={sample_batch_size}')
    # Sparse project overrides are applied before resolving the official formulas.
    # Seed/device/capacity/batch/compile mode have one platform-owned input each.
    native_overrides = {key: value for key, value in (native_overrides or {}).items()
                        if value is not None}
    owned = {'seed', 'device_type', 'buffer_max_length', 'sample_batch_size',
             'compile_mode', 'temp_target_entropy', 'learning_rate_warmup_step',
             'learning_rate_decay_step', 'asymmetric_observation'}
    if owned & native_overrides.keys():
        raise ValueError(f'Derived or separately configured FlashSAC fields: {sorted(owned & native_overrides.keys())}')
    for key, value in native_overrides.items():
        native_key = 'normalized_G_max' if key == 'normalized_g_max' else key
        target = key if key in ('gamma', 'n_step') else f'agent.{native_key}'
        overrides.append(f'{target}={json.dumps(value)}')
    if receive_size is not None:
        overrides.extend((f'num_train_envs={receive_size}',
                          f'updates_per_interaction_step={updates_per_receive}',
                          f'agent.device_type={device}'))
    if not OmegaConf.has_resolver('eval'):
        # Same resolver as the pinned official train.py; only pinned configs are loaded here.
        OmegaConf.register_new_resolver('eval', lambda value: eval(value))
    with initialize_config_dir(version_base=None, config_dir=str(UPSTREAM / 'configs')):
        native = compose(config_name='flashSAC_base', overrides=overrides)
        OmegaConf.resolve(native)
    resolved = OmegaConf.to_container(native, resolve=True)
    if buffer_max_transitions < resolved['agent']['buffer_min_length']:
        raise ValueError('Replay capacity must be at least the native warmup threshold')
    batch_size = resolved['agent']['sample_batch_size']
    updates = resolved['updates_per_interaction_step']
    reference_envs = resolved['num_train_envs']
    return dict(
        recipe=name,
        source_script=str(script.relative_to(UPSTREAM)) if script else None,
        applied_overrides=overrides,
        resolved=resolved,
        reference_critic_sample_utd=batch_size * updates / reference_envs,
        interaction_mapping=('one vector recv' if receive_size is not None
                             else 'Pending explicit mapping to SPiCED receive batches'),
    )


def _boolean(value):
    if value.lower() not in ('true', 'false'):
        raise argparse.ArgumentTypeError('Expected True or False')
    return value.lower() == 'true'


def load_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2 or argv[0] not in ('train', 'eval') or argv[1] != 'puffer_drive':
        raise ValueError('Usage: python -m pufferlib.flashsac_train {train,eval} puffer_drive '
                         '[--recipe {base,mujoco,isaaclab}] [--describe] [platform options]')
    parser = argparse.ArgumentParser(description='SPiCED FlashSAC: shared PufferLib platform',
                                     add_help=False)
    parser.add_argument('--swanlab', action='store_true')
    parser.add_argument('--swanlab-project', default='spiced_self_play')
    parser.add_argument('--swanlab-group', default='flashsac')
    parser.add_argument('--swanlab-run-name', default=None)
    parser.add_argument('--swanlab-save-files', action='store_true',
                        help='Upload complete checkpoints; requires SwanLab private deployment')
    parser.add_argument('--recipe', '--flashsac-adapter.recipe', default='isaaclab', choices=('base', 'mujoco', 'isaaclab'),
                        help='Official config source; user-selected default: isaaclab')
    parser.add_argument('--network', '--flashsac-adapter.network', choices=('native', 'drive-lstm', 'drive-lstm-shared-q'), default='native',
                        help='Project INI selects shared-Q Drive/LSTM; native and legacy drive-lstm remain selectable')
    parser.add_argument('--compile-mode', '--flashsac.compile-mode', default='default',
                        choices=('default', 'auto', 'reduce-overhead', 'max-autotune',
                                 'max-autotune-no-cudagraphs'),
                        help='Execution mode: default avoids CUDA Graph pools for variable PER/LSTM shapes')
    parser.add_argument('--buffer-max-transitions', '--flashsac.buffer-max-length', type=int, default=262144,
                        help='Project replay capacity; native warmup stays unchanged')
    parser.add_argument('--sample-batch-size', '--flashsac.sample-batch-size', type=int, default=None,
                        help='Learning replay batch; omit to retain the official recipe default')
    parser.add_argument('--per', '--flashsac-per.enabled', type=_boolean, default=None)
    parser.add_argument('--per-sequence-length', '--flashsac-per.length', type=int, default=None,
                        help='Native PER uses 1; Drive/LSTM segment PER uses 32')
    parser.add_argument('--per-alpha', '--flashsac-per.alpha', type=float, default=0.4)
    parser.add_argument('--per-beta0', '--flashsac-per.beta0', type=float, default=0.4)
    parser.add_argument('--per-eps', '--flashsac-per.epsilon', type=float, default=1e-6)
    parser.add_argument('--updates-per-receive', '--flashsac-adapter.updates-per-receive', type=float, default=None,
                        help='Update credit per vector recv; defaults to the selected official recipe')
    parser.add_argument('--load-mode', choices=('policy', 'learning'), default=None,
                        help='Explicit training load: actor-only or native learning-state restore')
    parser.add_argument('--save-replay', action='store_true', help='Also save mature raw recurrent replay')
    parser.add_argument('--restore-replay', action='store_true', help='Require and restore saved mature replay')
    parser.add_argument('--describe', action='store_true',
                        help='Show resolved platform/reference configs without starting a simulator')
    args = load_config('puffer_drive', argv=argv[2:], parser=parser,
                       sections=('base', 'vec', 'env', 'policy', 'rnn', 'train', 'eval',
                                 'flashsac', 'flashsac_adapter', 'flashsac_per'),
                       train_keys=TRAIN_KEYS, section_aliases=SECTION_ALIASES)
    for action in parser._actions:
        value = args.get(action.dest)
        if action.choices is not None and value is not None and value not in action.choices:
            raise ValueError(f'Invalid configured {action.dest}: {value!r}')
    args['mode'] = argv[0]
    if sum(bool(args.get(key)) for key in ('swanlab', 'wandb', 'neptune')) > 1:
        raise ValueError('Select only one external logger')
    if args['swanlab_save_files'] and not args['swanlab']:
        raise ValueError('--swanlab-save-files requires --swanlab')
    if args['load_id']:
        raise ValueError('Use a local platform checkpoint path; load-id transport is not supported')
    if args['mode'] == 'eval' and not args['load_model_path']:
        raise ValueError('Evaluation requires --load-model-path')
    if args['mode'] == 'train' and args['load_model_path'] and args['load_mode'] is None:
        raise ValueError('Specify --load-mode policy or learning when loading for training')
    if args['load_mode'] is not None and not args['load_model_path']:
        raise ValueError('--load-mode requires --load-model-path')
    if args['mode'] == 'eval' and (args['save_replay'] or args['restore_replay'] or args['load_mode']):
        raise ValueError('Replay and learning-load switches apply only to training')
    if args['restore_replay'] and not (args['load_model_path'] and args['load_mode'] == 'learning'):
        raise ValueError('--restore-replay requires --load-model-path and --load-mode learning')
    recurrent = args['network'] != 'native'
    if args['per'] is None:
        args['per'] = recurrent
    if args['per_sequence_length'] is None:
        args['per_sequence_length'] = 32 if recurrent else 1
    if not recurrent and args['per'] and args['per_sequence_length'] != 1:
        raise ValueError('Native FlashSAC PER requires --per-sequence-length 1')
    if recurrent and (args['policy_name'] != 'Drive' or args['rnn_name'] != 'Recurrent'):
        raise ValueError('The drive-lstm path requires Drive and Recurrent components')
    if not recurrent:
        args['rnn_name'] = None
        args['train']['use_rnn'] = False
    if args['env']['action_type'] != 'continuous' or args['env']['dynamics_model'] != 'delta_local':
        raise ValueError('This integration uses the agreed continuous delta_local task')
    if args['env']['reg_mode'] not in (None, 'None'):
        raise ValueError('Keep reg_mode=None for the algorithm-only comparison')
    horizon = args['train']['rollout_horizon']
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError('An explicit positive platform rollout horizon is required')
    if recurrent and (args['per_sequence_length'] != 32 or horizon != 32):
        raise ValueError('This PER integration keeps the agreed 32-step platform memory fragments')
    if not math.isfinite(args['per_alpha']) or not 0 <= args['per_alpha'] <= 1:
        raise ValueError('per_alpha must be finite and in [0, 1]')
    if not math.isfinite(args['per_beta0']) or not 0 <= args['per_beta0'] <= 1:
        raise ValueError('per_beta0 must be finite and in [0, 1]')
    if not math.isfinite(args['per_eps']) or args['per_eps'] <= 0:
        raise ValueError('per_eps must be positive and finite')
    args['per_config'] = dict(enabled=args['per'], length=args['per_sequence_length'],
                              alpha=args['per_alpha'], beta0=args['per_beta0'],
                              epsilon=args['per_eps'])
    args['env'].update(reg_mode='None', capture_final_observations=True,
                       uses_memory=recurrent, memory_size=horizon if recurrent else 0)
    args['algorithm'] = 'FlashSAC'
    args['native_reference'] = load_native_recipe(
        args['recipe'], args['train']['seed'], args['train']['total_timesteps'],
        buffer_max_transitions=args['buffer_max_transitions'],
        compile_mode=args['compile_mode'], sample_batch_size=args['sample_batch_size'],
        native_overrides=args.get('flashsac'))
    args['configuration_source'] = dict(platform='pufferlib/config/ocean/drive.ini',
                                        native='pinned official recipe + project INI + explicit CLI',
                                        native_overrides={key: value for key, value in args.get('flashsac', {}).items()
                                                          if value is not None})
    if args['updates_per_receive'] is None:
        args['updates_per_receive'] = args['native_reference']['resolved']['updates_per_interaction_step']
        args['update_frequency_source'] = 'selected official recipe'
    else:
        args['update_frequency_source'] = 'explicit CLI override'
    args['native_reference']['interaction_mapping'] = 'one vector recv per official interaction'
    args['integration_stage'] = ('shared Drive/LSTM with optional PER' if recurrent else
                                 'native FlashSAC networks with optional transition PER; async Drive transport adapter')
    args['dashboard'] = dict(implementation='pufferlib.training_runtime.TrainingDashboard',
                             iteration_label='Collect', learning_metrics='SPiCED environment metrics and separate FlashSAC learning metrics')
    return args


def create_models(vecenv, args):
    from pufferlib.flashsac_models import build_models
    env = getattr(vecenv, 'driver_env', vecenv)
    return build_models(env, args['policy'], args['rnn'],
                        args.get('native_training', args['native_reference']['resolved'])['agent'], args['train']['device'],
                        network=args['network'])


def create_replay(vecenv, args):
    from pufferlib.flashsac_replay import RecurrentReplay
    env = getattr(vecenv, 'driver_env', vecenv)
    return RecurrentReplay(env, vecenv.num_agents,
                           args.get('native_training', args['native_reference']['resolved'])['agent'],
                           args['train']['rollout_horizon'], per_config=args['per_config'])


def create_collection(vecenv, models, args, replay):
    from pufferlib.flashsac_collection import FlashSACCollection
    return FlashSACCollection(vecenv, models, args.get('native_training', args['native_reference']['resolved'])['agent'], replay)


def main(argv=None):
    args = load_args(argv)
    if args['describe']:
        print(json.dumps(args, indent=2, ensure_ascii=False))
        return
    if args['mode'] == 'eval':
        from pufferlib.flashsac_checkpoint import run_evaluation
        run_evaluation(args)
    else:
        from pufferlib.flashsac_loop import run_training
        run_training(args)


if __name__ == '__main__':
    main()
