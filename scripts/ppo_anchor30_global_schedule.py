"""Native continuous PPO + Gaussian anchor; 20B schedule, 200M stopping budget."""
import argparse
from datetime import datetime
from pathlib import Path
import sys

SCHEDULE_STEPS = 20_000_000_000
STOP_STEPS = 200_000_000


def keep_author_schedule(learner_class):
    original = learner_class.__init__
    def initialize(self, config, *args, **kwargs):
        stop = config['total_timesteps']
        config['total_timesteps'] = SCHEDULE_STEPS
        try:
            original(self, config, *args, **kwargs)
        finally:
            config['total_timesteps'] = stop
        expected = SCHEDULE_STEPS // config['batch_size']
        if self.total_epochs != expected or self.scheduler.T_max != expected:
            raise RuntimeError('PPO global schedule was not initialized correctly')
        print(f'PPO schedule: {SCHEDULE_STEPS} steps / {expected} updates; stop: {stop}', flush=True)
    learner_class.__init__ = initialize


def configuration(pufferl, anchor):
    old_argv = sys.argv
    try:
        sys.argv = ['ppo_anchor30_global_schedule']
        args = pufferl.load_config('puffer_drive')
    finally:
        sys.argv = old_argv
    if args['train']['total_timesteps'] != SCHEDULE_STEPS:
        raise ValueError('Expected unmodified author 20B default budget')
    args['env'].update(action_type='continuous', dynamics_model='delta_local',
        reg_mode='kl_anchor', anchor_cpt_path=str(anchor), lambda_value=.075,
        fix_lambdas=True, fix_rewards=True)
    args['train']['total_timesteps'] = STOP_STEPS
    args['eval'].update(render_human_replay_eval=False, render_self_play_eval=False)
    args.update(load_model_path=None, load_id=None, wandb=False, neptune=False,
        swanlab=True, swanlab_project='spiced_self_play',
        swanlab_run_name='PPO-continuous-anchor0.5h-lambda0.075-global20B-stop200M-'+datetime.now().strftime('%Y%m%d-%H%M%S'),
        ppo_schedule_total_timesteps=SCHEDULE_STEPS,
        ppo_training_stop_timesteps=STOP_STEPS)
    return args


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--anchor-path', required=True, help='Explicitly approved continuous Gaussian BC checkpoint')
    parser.add_argument('--check-only', action='store_true')
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    import os
    os.chdir(root)
    sys.path.insert(0, str(root))
    import torch
    import numpy as np
    from pufferlib import pufferl
    from pufferlib.ocean.drive import binding
    anchor = Path(options.anchor_path).resolve()
    if not anchor.is_file():
        raise FileNotFoundError(anchor)
    args = configuration(pufferl, anchor)
    maps = Path(args['env']['map_dir'])
    missing = [i for i in range(args['env']['num_maps']) if not (maps/f'map_{i:03d}.bin').is_file()]
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)} maps, examples: {missing[:10]}')
    with torch.serialization.safe_globals([np.core.multiarray.scalar]):
        raw = torch.load(anchor, map_location='cpu', weights_only=True)
    if raw.get('action_type') != 'continuous' or raw.get('distribution_parameterization') != 'ppo_softplus_scale_v1':
        raise ValueError('Anchor must be continuous PPO-softplus Gaussian BC')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    print('Python:', sys.executable, 'Torch:', torch.__version__, 'binding:', binding.__file__)
    print('Anchor:', anchor)
    print('Maps:', maps.resolve(), args['env']['num_maps'])
    print('Initial LR:', args['train']['learning_rate'], 'schedule:', SCHEDULE_STEPS, 'stop:', STOP_STEPS)
    if options.check_only:
        print('Configuration and resource checks passed; training was not started.')
        return
    keep_author_schedule(pufferl.PuffeRL)
    pufferl.train('puffer_drive', args=args)


if __name__ == '__main__':
    main()
