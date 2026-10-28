"""Recurrent input/initialization adapters for the untouched official agent.update()."""
from dataclasses import fields, replace
import math

import torch
from torch.amp.grad_scaler import GradScaler

from pufferlib.flashsac_models import _official_networks
from pufferlib.flashsac_replay import RecurrentContext

_official_networks()
from flash_rl.agents.flashSAC.agent import (
    FlashSACAgent, FlashSACConfig, _resolve_compile_mode,
)
from flash_rl.agents.utils.network import Network
from flash_rl.agents.utils.scheduler import warmup_cosine_decay_scheduler


class _RecurrentNetwork(Network):
    """Supply raw contexts at the official update's B / current+next 2B call sites."""

    def __init__(self, *args, actor=False, **kwargs):
        super().__init__(*args, **kwargs)
        self._actor_input = actor
        self._contexts = None

    def bind(self, contexts):
        # One immutable context tuple is shared by actor/online/target wrappers.
        # Every forward still creates its own h/c state and computation graph.
        self._contexts = contexts

    def unbind(self):
        self._contexts = None

    def __call__(self, *, observations, **kwargs):
        if self._contexts is None:
            raise RuntimeError('Bind a fresh replay sample before a native update')
        current, next_context, combined = self._contexts
        batch_size = current.lengths.shape[0]
        if observations.shape[0] == 2 * batch_size:
            context = combined
        elif observations.shape[0] == batch_size:
            # Native actor B calls are next-observation targets; critic B calls
            # are current observations for the actor objective. 2B order is [s,s_next].
            context = next_context if self._actor_input else current
        else:
            raise ValueError('Official update observation batch/context sizes disagree')
        if self._actor_input:
            kwargs['state'] = context.state()
        else:
            kwargs['states'] = [context.state() for _ in self.network.backbones]
        return super().__call__(observations=observations, **kwargs)


class _LearningReplay:
    """Return native batch fields while binding their raw history to each network."""

    def __init__(self, replay, networks, device):
        self.replay, self.networks, self.device = replay, networks, device
        self.critic_sample = None
        self.critic_contexts = None
        self.sample_slots = self.importance_weights = None
        self.last_sample_size = 0

    def can_sample(self):
        return self.replay.can_sample()

    def sample(self):
        if self.replay.priority is None:
            sample = self.replay.sample()
        else:
            sample, self.sample_slots, weights = self.replay.sample_prioritized()
            self.importance_weights = weights.to(self.device)
        self.critic_sample = sample.to(self.device)
        self.critic_contexts = (self.critic_sample.current, self.critic_sample.next,
                               RecurrentContext.concatenate(self.critic_sample.current, self.critic_sample.next))
        self.last_sample_size = len(self.critic_sample.batch['observation'])
        self.bind_critic_sample()
        return self.critic_sample.batch

    def bind_critic_sample(self):
        for network in self.networks:
            network.bind(self.critic_contexts)

    def uniform_actor_batch(self):
        sample = self.replay.sample().to(self.device)
        contexts = (sample.current, sample.next, RecurrentContext.concatenate(sample.current, sample.next))
        # The target critic is not used by the actor/temperature update.
        for network in self.networks[:2]:
            network.bind(contexts)
        batch = sample.batch
        batch['actor_observation'] = batch['observation']
        batch['actor_next_observation'] = batch['next_observation']
        return batch

    def update_priorities(self, errors):
        self.replay.priority.update(self.sample_slots, errors.detach().cpu().numpy())


class FlashSACLearner(FlashSACAgent):
    """Keep official update(), optimizer math and update order; adapt construction only."""

    def __init__(self, models, replay, collection, native_config):
        values = {field.name: native_config[field.name] for field in fields(FlashSACConfig)}
        cfg = FlashSACConfig(**values)
        action_dim = collection.collector.vecenv.single_action_space.shape[-1]
        temp_target_entropy = 0.5 * action_dim * math.log(2 * math.pi * math.e * cfg.temp_target_sigma**2)
        cfg = replace(cfg, temp_target_entropy=temp_target_entropy,
                      compile_mode=_resolve_compile_mode(cfg.compile_mode))
        self._cfg = cfg
        self._device = next(models.actor.parameters()).device
        self._update_step = 0
        self.critic_samples = self.actor_update_calls = 0
        self._grad_scaler = GradScaler(device=self._device.type, enabled=cfg.use_amp)
        # Use the very same statistics updated once by the collection adapter.
        self.reward_normalizer = collection.normalizer
        schedule = warmup_cosine_decay_scheduler(
            init_value=cfg.learning_rate_init, peak_value=cfg.learning_rate_peak,
            end_value=cfg.learning_rate_end, warmup_steps=cfg.learning_rate_warmup_step,
            decay_steps=cfg.learning_rate_decay_step)
        use_fused = self._device.type == 'cuda' and torch.cuda.is_available()

        def optimized(model, recurrent=False, actor=False):
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate_peak,
                                         fused=use_fused)
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lr_lambda=lambda step: schedule(step) / cfg.learning_rate_peak)
            wrapper = _RecurrentNetwork if recurrent else Network
            extra = dict(actor=actor) if recurrent else {}
            return wrapper(network=model, optimizer=optimizer, scheduler=scheduler,
                           compile_network=cfg.use_compile, compile_mode=cfg.compile_mode,
                           use_weight_normalization=recurrent, **extra)

        self._actor = optimized(models.actor, recurrent=True, actor=True)
        self._critic = optimized(models.critic, recurrent=True)
        self._target_critic = _RecurrentNetwork(
            network=models.target_critic, compile_network=cfg.use_compile,
            compile_mode=cfg.compile_mode, use_weight_normalization=True,
            ema_source=self._critic, ema_tau=cfg.critic_target_update_tau)
        self._temperature = optimized(models.temperature)
        if cfg.use_compile:
            self._actor.network.get_mean_and_std = torch.compile(
                self._actor.network.get_mean_and_std, mode=cfg.compile_mode)
        self._actor.normalize_parameters()
        self._critic.normalize_parameters()
        self._target_critic.normalize_parameters()
        self._context_networks = (self._actor, self._critic, self._target_critic)
        self._replay_buffer = _LearningReplay(replay, self._context_networks, self._device)
        self._per_update = None
        if replay.priority is not None:
            from pufferlib.flashsac_per_learning import bind_per_update
            self._per_update = bind_per_update(self)

    def update(self):
        try:
            # Direct source call includes native sampling, reward scaling, actor delay,
            # actor/temperature/critic/target ordering, AMP and metric conversion.
            actor_due = self._update_step % self._cfg.actor_update_period == 0
            info = self._per_update() if self._per_update is not None else super().update()
            self.critic_samples += self._replay_buffer.last_sample_size
            self.actor_update_calls += int(actor_due)
            priority = self._replay_buffer.replay.priority
            if priority is not None:
                info.update(priority.last_metrics)
            return info
        finally:
            for network in self._context_networks:
                network.unbind()
            self._replay_buffer.critic_sample = None
            self._replay_buffer.critic_contexts = None

    def save_replay_buffer(self, path):
        self._replay_buffer.replay.save(path)

    def load_replay_buffer(self, path):
        self._replay_buffer.replay.load(path)
