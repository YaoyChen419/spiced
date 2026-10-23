"""SPiCED collection windows and terminal UI around official FlashSAC learning."""
import math
import random
import time

import numpy as np
import torch

from pufferlib.training_runtime import TrainingDashboard, Profile, Utilization, load_env
from pufferlib.training_logging import NoLogger, NeptuneLogger, WandbLogger
from pufferlib.flashsac_logging import FlashSACMetrics


class FlashSACTraining(TrainingDashboard):
    iteration_label = 'Collect'
    collection_label = 'Collect'

    def __init__(self, args, vecenv, models, replay, collection, learner, logger):
        self.config = dict(args['train'], env='puffer_drive')
        self.vecenv, self.replay = vecenv, replay
        self.collection, self.learner = collection, learner
        self.logger = logger
        self.full_args, self.eval_actor = args, models.actor
        self.eval_stats = {}
        self.last_eval_step = None
        self.last_wosac_step = None
        self.resume_state = None
        self.updates_per_receive = args['updates_per_receive']
        self.epoch = self.global_step = self.last_log_step = 0
        self.start_time = self.last_log_time = time.time()
        self.profile = Profile()
        self.stats, self.last_stats, self.losses = {}, {}, {}
        self.last_environment = {}
        self.model_size = sum(parameter.numel() for model in
                              (models.actor, models.critic, models.temperature)
                              for parameter in model.parameters() if parameter.requires_grad)
        horizon = self.config['rollout_horizon']
        batch = self.config['batch_size']
        if batch == 'auto':
            batch = self.config['batch_size'] = vecenv.num_agents * horizon
        if not isinstance(batch, int) or batch < 1 or batch % horizon:
            raise ValueError('Platform collection batch must be positive and divisible by rollout_horizon')
        self.segments = batch // horizon
        if self.segments < vecenv.num_agents:
            raise ValueError('Platform collection segments must cover all concurrent agents')
        self._lengths = np.zeros(vecenv.num_agents, dtype=np.int64)
        self._full_rows = 0
        self._update_credit = 0.0
        self.metrics = FlashSACMetrics()
        self.utilization = None

    @property
    def uptime(self):
        return time.time() - self.start_time

    @property
    def sps(self):
        return (self.global_step - self.last_log_step) / max(time.time() - self.last_log_time, 1e-9)

    def _publish(self):
        self.stats, self.losses, logs = self.metrics.drain()
        self.last_environment.update(self.stats)
        self.stats = dict(self.last_environment)  # Display last known env values only; upload fresh logs.
        updates = self.learner._update_step
        cfg = self.learner._cfg
        samples = self.learner.critic_samples
        counters = {
            'flashsac/replay_size': len(self.replay),
            'flashsac/replay_capacity': cfg.buffer_max_length,
            'flashsac/replay_warmup': cfg.buffer_min_length,
            'flashsac/total_agents': self.vecenv.num_agents,
            'flashsac/agents_per_receive': self.vecenv.agents_per_batch,
            'flashsac/updates_per_receive': self.updates_per_receive,
            'flashsac/sample_batch_size': cfg.sample_batch_size,
            'flashsac/valid_transitions': self.collection.valid_transitions,
            'flashsac/received_transition_rows': self.metrics.received_rows,
            'flashsac/network_updates': updates,
            'flashsac/actor_update_calls': self.learner.actor_update_calls,
            'flashsac/critic_samples': samples,
            'flashsac/critic_sample_positions': updates * cfg.sample_batch_size,
            'flashsac/per_enabled': int(self.replay.priority is not None),
            'flashsac/nominal_sample_utd': self.updates_per_receive * cfg.sample_batch_size / self.vecenv.agents_per_batch,
            'flashsac/actor_learning_rate': self.learner._actor.optimizer.param_groups[0]['lr'],
            'flashsac/critic_learning_rate': self.learner._critic.optimizer.param_groups[0]['lr'],
            'flashsac/temperature_learning_rate': self.learner._temperature.optimizer.param_groups[0]['lr'],
        }
        if self.collection.valid_transitions:
            counters['flashsac/samples_per_valid_transition'] = samples / self.collection.valid_transitions
        logs.update(counters)
        logs.update(self.eval_stats)
        self.stats.update(self.eval_stats)
        self.stats.update(counters)
        if self.metrics.last_usage is not None:
            self.stats['perc_transitions_used'] = self.metrics.last_usage[1]
        logs.update({'SPS': self.sps, 'agent_steps': self.global_step, 'uptime': self.uptime,
                     'epoch': self.epoch, 'learning_rate': counters['flashsac/actor_learning_rate']})
        logs.update({f'performance/{key}': value['elapsed'] for key, value in self.profile})
        # Terminal and W&B use the same drained env and learning aggregates.
        self.profile.clear()
        self.print_dashboard()
        self.logger.log(logs, self.global_step)
        self.eval_stats.clear()
        self.last_log_step, self.last_log_time = self.global_step, time.time()

    def save_checkpoint(self, final=False):
        from pufferlib.flashsac_checkpoint import save_checkpoint
        path = save_checkpoint(self, final=final)
        if self.full_args['eval']['wosac_realism_eval'] and self.last_wosac_step != self.global_step:
            from pufferlib.flashsac_wosac import run_checkpoint_wosac
            self.eval_stats.update(run_checkpoint_wosac(path))
            self.last_wosac_step = self.global_step
        return path

    def _evaluate(self):
        config = self.full_args['eval']
        if not (config['self_play_eval'] or config['human_replay_eval']):
            return
        from pufferlib.flashsac_evaluation import evaluate_platform
        self.profile('benchmark', 0)
        try:
            self.eval_stats.update(evaluate_platform(
                self.full_args, self.eval_actor, self.logger, self.global_step, self.epoch))
            self.last_eval_step = self.global_step
        finally:
            self.profile.end()

    def run(self, seed):
        base_steps = 0
        if self.resume_state is not None:
            progress = self.resume_state['platform']
            self.collection.collection_id = progress['collection_id']
        self.collection.reset(seed)
        if self.resume_state is not None:
            from pufferlib.flashsac_checkpoint import restore_rng
            base_steps = progress['global_step']
            self.epoch = progress['epoch']
            self.collection.valid_transitions = progress['valid_transitions']
            self.metrics.received_rows = progress['received_rows']
            self._update_credit = progress['update_credit']
            restore_rng(self.resume_state)
        self.metrics.add_environment(self.collection.infos)
        # Same platform counter: mask.sum() of recv rows, including initial reset recv.
        self.global_step = base_steps + self.collection.received_slots
        self.last_log_step, self.last_log_time = base_steps, time.time()
        self.utilization = Utilization()
        try:
            self.print_dashboard(clear=True)
            while self.global_step < self.config['total_timesteps']:
                ids = self.collection.collector.agent_ids.copy()
                self.metrics.sent(self.collection.collection_id, len(ids))
                self.profile('eval', self.epoch)
                transition = self.collection.step(profile=self.profile, epoch=self.epoch)
                self.metrics.received(transition)
                self.metrics.add_environment(self.collection.infos)
                self.profile.end()
                self.global_step = base_steps + self.collection.received_slots
                self._lengths[ids] += 1
                complete = self._lengths[ids] >= self.config['rollout_horizon']
                self._full_rows += int(complete.sum())
                self._lengths[ids[complete]] = 0

                self.replay.set_progress(self.global_step / self.config['total_timesteps'])
                if self.learner.can_start_training():
                    # Official train.py credit accumulation, including fractional rates.
                    self._update_credit += self.updates_per_receive
                    self.profile('train', self.epoch)
                    self.profile('learn', self.epoch, nest=True)
                    while self._update_credit >= 1:
                        self.metrics.add_update(self.learner.update())
                        self._update_credit -= 1
                    self.profile.end()

                if self._full_rows >= self.segments:
                    # Original PPO collection boundary; never zero memory on done.
                    self.metrics.close_window(self.collection.collection_id)
                    self.collection.begin_collection()
                    self._lengths.fill(0)
                    self._full_rows = 0
                    self.epoch += 1
                    interval = self.full_args['eval']['eval_interval']
                    if interval and self.epoch % interval == 0:
                        self._evaluate()
                    checkpoint_interval = self.config['checkpoint_interval']
                    if checkpoint_interval and self.epoch % checkpoint_interval == 0:
                        self.save_checkpoint()
                if time.time() - self.last_log_time >= 0.25:
                    self._publish()
            if self.last_eval_step != self.global_step:
                self._evaluate()
            final_path = self.save_checkpoint(final=True)
            if self.global_step != self.last_log_step or self.metrics.pending or self.eval_stats:
                self._publish()
        finally:
            self.utilization.stop()
            self.utilization.join()
        return final_path


def run_training(args):
    # Unsupported integrations are explicit rather than silently ignored.
    interval = args['train']['checkpoint_interval']
    if not isinstance(interval, int) or interval < 0:
        raise ValueError('checkpoint_interval must be a nonnegative collection-window count')
    interval = args['eval']['eval_interval']
    if not isinstance(interval, int) or interval < 0:
        raise ValueError('eval_interval must be a nonnegative platform collection-window count')
    updates = args['updates_per_receive']
    if updates is None or not math.isfinite(updates) or updates <= 0:
        raise ValueError('updates_per_receive must be positive and finite')
    seed = args['train']['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.deterministic = args['train']['torch_deterministic']
    torch.backends.cudnn.benchmark = True
    vecenv = load_env('puffer_drive', args)
    logger = None
    logger_closed = False
    try:
        from pufferlib.flashsac_train import (
            load_native_recipe, create_models, create_replay, create_collection,
        )
        # Recompose official formulas with actual recv width and chosen update rate.
        # Warmup, n-step and LR formulas stay native; capacity/batch overrides are explicit.
        args['native_training'] = load_native_recipe(
            args['recipe'], seed, args['train']['total_timesteps'],
            receive_size=vecenv.agents_per_batch, updates_per_receive=updates,
            device=args['train']['device'],
            buffer_max_transitions=args['buffer_max_transitions'],
            compile_mode=args['compile_mode'],
            sample_batch_size=args['sample_batch_size'])['resolved']
        config = args['native_training']['agent']
        print(f"[FlashSAC] network={args['network']} agents={vecenv.num_agents} "
              f"recv={vecenv.agents_per_batch} batch={config['sample_batch_size']} "
              f"updates/recv={updates:g} critic_UTD="
              f"{updates * config['sample_batch_size'] / vecenv.agents_per_batch:g} "
              f"replay={config['buffer_max_length']} warmup={config['buffer_min_length']} "
              f"n_step={config['n_step']} compile={config['compile_mode']} "
              f"per={args['per']} per_length={args['per_sequence_length']}", flush=True)
        if args['network'] in ('native', 'drive-encoder'):
            from pufferlib.flashsac_native import NativeFlashSACLearner
            driver = getattr(vecenv, 'driver_env', vecenv)
            learner = NativeFlashSACLearner(driver, vecenv.num_agents, args['native_training']['agent'],
                                             per_config=args['per_config'],
                                             policy_config=args['policy'] if args['network'] == 'drive-encoder' else None)
            models, replay = learner.models(), learner._replay_buffer
            collection = create_collection(vecenv, models, args, replay)
            learner.reward_normalizer = collection.normalizer
        else:
            from pufferlib.flashsac_learning import FlashSACLearner
            models = create_models(vecenv, args)
            replay = create_replay(vecenv, args)
            collection = create_collection(vecenv, models, args, replay)
            learner = FlashSACLearner(models, replay, collection, args['native_training']['agent'])
        args['model_parameters'] = {
            name: sum(parameter.numel() for parameter in model.parameters())
            for name, model in vars(models).items() if name != 'sampling_actor'}
        if args['network'] == 'drive-encoder':
            args['model_parameters']['actor_encoder'] = sum(p.numel() for p in models.actor.features.parameters())
            for index, encoder in enumerate(models.critic.features, start=1):
                args['model_parameters'][f'q{index}_encoder'] = sum(p.numel() for p in encoder.parameters())
            print(f"[FlashSAC] Drive encoders: object_width={args['policy']['input_size']} "
                  f"feature_dim={args['policy']['hidden_size']} independent=True LSTM=False "
                  f"actor_width={config['actor_hidden_dim']} critic_width={config['critic_hidden_dim']} "
                  f"parameters={args['model_parameters']}", flush=True)
        args['reward_preprocessing'] = dict(clip_min=-1.0, clip_max=1.0,
                                            stage='single_step_before_n_step',
                                            native_normalization=config['normalize_reward'])
        logger_type = NeptuneLogger if args['neptune'] else WandbLogger if args['wandb'] else NoLogger
        logger = logger_type(args)
        print(f'[FlashSAC] actor={type(models.actor).__module__}.{type(models.actor).__name__} '
              f'critic={type(models.critic).__module__}.{type(models.critic).__name__}', flush=True)
        from pufferlib.flashsac_checkpoint import load_training
        trainer = FlashSACTraining(args, vecenv, models, replay, collection, learner, logger)
        trainer.resume_state = load_training(trainer)
        final_path = trainer.run(seed)
        logger.close(final_path)
        logger_closed = True
    finally:
        try:
            vecenv.close()
        finally:
            if logger is not None and not logger_closed:
                logger.finish()
