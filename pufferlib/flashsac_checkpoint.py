"""Platform checkpoint envelopes around untouched official FlashSAC save/load."""
from dataclasses import asdict
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch


def read_checkpoint(path):
    path = Path(path).resolve()
    data = torch.load(path, map_location='cpu', weights_only=False)
    if data.get('algorithm') != 'FlashSAC' or data.get('format_version') != 1:
        raise ValueError('Expected a flashSAC-manual platform checkpoint, not a PPO/old migration checkpoint')
    return path, data


def _compatible(args, saved):
    if args.get('network', 'drive-lstm') != saved['full_args'].get('network', 'drive-lstm'):
        raise ValueError('Checkpoint network differs; select its original --network architecture')
    for key in ('policy', 'rnn'):
        if args[key] != saved['full_args'][key]:
            raise ValueError(f'Checkpoint {key} component settings differ')
    for key in ('action_type', 'dynamics_model'):
        if args['env'][key] != saved['full_args']['env'][key]:
            raise ValueError(f'Checkpoint action interface differs: {key}')


def save_checkpoint(trainer, final=False):
    run_dir = Path(trainer.config['data_dir']) / f'puffer_drive_{trainer.logger.run_id}'
    run_dir.mkdir(parents=True, exist_ok=True)
    name = f'model_puffer_drive_{trainer.epoch:06d}_step{trainer.global_step:012d}'
    model_path, native_dir = run_dir / f'{name}.pt', run_dir / f'{name}.flashsac'
    if not model_path.exists():
        with tempfile.TemporaryDirectory(dir=run_dir, prefix='.flashsac-') as temporary:
            trainer.learner.save(temporary)  # Native networks/optimizers/schedulers/temperature/RMS/AMP.
            if trainer.full_args['save_replay']:
                trainer.learner.save_replay_buffer(str(Path(temporary) / 'replay'))
            # Publish sidecar first, descriptor last. An incomplete sidecar is not a checkpoint.
            os.replace(temporary, native_dir)
        data = {
            'format_version': 1, 'algorithm': 'FlashSAC',
            'model_state_dict': trainer.eval_actor.state_dict(),
            'full_args': trainer.full_args, 'native_config': asdict(trainer.learner._cfg),
            'native_dir': native_dir.name, 'has_replay': trainer.full_args['save_replay'],
            'platform': {'global_step': trainer.global_step, 'epoch': trainer.epoch,
                         'valid_transitions': trainer.collection.valid_transitions,
                         'received_rows': trainer.metrics.received_rows,
                         'collection_id': trainer.collection.collection_id,
                         'update_credit': trainer._update_credit,
                         'critic_samples': trainer.learner.critic_samples,
                         'actor_update_calls': trainer.learner.actor_update_calls},
            'rng': {'python': random.getstate(), 'numpy': np.random.get_state(),
                    'torch': torch.get_rng_state(),
                    'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []},
        }
        torch.save(data, str(model_path) + '.tmp')
        os.replace(str(model_path) + '.tmp', model_path)
        latest = run_dir / 'trainer_state.pt'
        torch.save({'algorithm': 'FlashSAC', 'model_name': model_path.name,
                    'global_step': trainer.global_step, 'agent_step': trainer.global_step,
                    'update': trainer.epoch, 'run_id': trainer.logger.run_id}, str(latest) + '.tmp')
        os.replace(str(latest) + '.tmp', latest)
        if hasattr(trainer.logger, 'swanlab'):
            trainer.logger.checkpoint(model_path)
        if hasattr(trainer.logger, 'wandb'):
            wandb = trainer.logger.wandb
            artifact = wandb.Artifact(f'checkpoint-{trainer.logger.run_id}-{name}', type='checkpoint',
                                     metadata={'epoch': trainer.epoch, 'global_step': trainer.global_step})
            artifact.add_file(str(model_path))
            artifact.add_file(str(latest))
            artifact.add_dir(str(native_dir), name=native_dir.name)
            wandb.run.log_artifact(artifact)
    if final:
        # Same root-level final-model location as the platform. Resolve the symlink
        # on loading so relative native sidecars still refer to the actual run folder.
        alias = run_dir.parent / f'puffer_drive_{trainer.logger.run_id}.pt'
        temporary_alias = Path(str(alias) + '.tmp')
        temporary_alias.symlink_to(model_path.resolve())
        os.replace(temporary_alias, alias)
    return str(model_path.resolve())


def load_training(trainer):
    args = trainer.full_args
    if not args['load_model_path']:
        return None
    path, saved = read_checkpoint(args['load_model_path'])
    _compatible(args, saved)
    if args['load_mode'] == 'policy':
        trainer.eval_actor.load_state_dict(saved['model_state_dict'], strict=True)
        return None
    if args.get('reward_preprocessing') != saved['full_args'].get('reward_preprocessing'):
        raise ValueError('Learning restore requires identical reward preprocessing')
    if asdict(trainer.learner._cfg) != saved['native_config']:
        raise ValueError('Learning restore requires identical native configuration, including schedule length')
    if args['env'] != saved['full_args']['env'] or args['vec'] != saved['full_args']['vec']:
        raise ValueError('Learning restore requires the same platform environment/vector configuration')
    for key in ('seed', 'torch_deterministic', 'total_timesteps', 'batch_size',
                'rollout_horizon', 'device', 'use_rnn'):
        if args['train'][key] != saved['full_args']['train'][key]:
            raise ValueError(f'Learning restore platform setting differs: {key}')
    if not trainer.learner._cfg.load_optimizer or not trainer.learner._cfg.load_reward_normalizer:
        raise ValueError('Learning restore requires the native optimizer and reward-statistics loading switches')
    if args.get('per_config') != saved['full_args'].get('per_config'):
        raise ValueError('Learning restore requires the same PER configuration')
    native_dir = path.parent / saved['native_dir']
    trainer.learner.load(str(native_dir))  # Direct official optimizer/scheduler/AMP loading.
    trainer.learner.critic_samples = saved['platform']['critic_samples']
    trainer.learner.actor_update_calls = saved['platform']['actor_update_calls']
    if trainer.collection.normalizer is not None:
        # New simulator episodes: preserve moments/max, discard old per-agent episode accumulators.
        trainer.collection.normalizer.G_r.zero_()
    if args['restore_replay']:
        if not saved['has_replay']:
            raise ValueError('This checkpoint does not include replay; no silent empty-buffer fallback')
        trainer.learner.load_replay_buffer(str(native_dir / 'replay'))
    return saved


def restore_rng(saved):
    state = saved['rng']
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        if len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('Saved CUDA RNG topology differs from this runtime')
        torch.cuda.set_rng_state_all(state['cuda'])


def run_evaluation(args):
    from pufferlib.training_logging import NoLogger, NeptuneLogger, WandbLogger, SwanLabLogger
    from pufferlib.flashsac_evaluation import evaluate_weights
    _, saved = read_checkpoint(args['load_model_path'])
    _compatible(args, saved)
    args['native_training'] = saved['full_args']['native_training']
    logger_type = (SwanLabLogger if args['swanlab'] else NeptuneLogger if args['neptune']
                   else WandbLogger if args['wandb'] else NoLogger)
    logger = logger_type(args)
    completed = False
    try:
        step, epoch = saved['platform']['global_step'], saved['platform']['epoch']
        stats = {}
        if args['eval']['wosac_realism_eval']:
            from pufferlib.flashsac_wosac import run_checkpoint_wosac
            stats.update(run_checkpoint_wosac(args['load_model_path'], args))
        elif args['eval']['self_play_eval'] or args['eval']['human_replay_eval']:
            stats.update(evaluate_weights(args, saved['model_state_dict'], logger, step, epoch))
        if not stats:
            raise ValueError('No evaluation mode is enabled')
        logger.log(dict(stats, agent_steps=step), step)
        print(stats)
        completed = True
        return stats
    finally:
        if isinstance(logger, SwanLabLogger):
            logger.finish(completed)
        else:
            logger.finish()
