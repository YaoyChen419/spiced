"""Async Drive collection with shared memory and official FlashSAC exploration/stats."""
import importlib

import numpy as np
import torch

from pufferlib.drive_transition import DriveCollector
from pufferlib.flashsac_models import _official_networks


class _ReceiveActor:
    """Evaluate native feed-forward policy rows needed by the current receive.

    The official sampler still draws/refreshes full-size noise tables. Placeholder
    outputs outside ids are discarded, so global RNG and repeat rules are kept.
    This is valid only for deterministic get_mean_and_std with training=False.
    """
    def __init__(self, actor):
        self.actor = actor
        self.ids = None

    def apply(self, method, *, observations, training):
        if method != 'get_mean_and_std' or training or self.ids is None:
            raise ValueError('Receive actor supports native inference only')
        values = self.actor.apply(method, observations=observations[self.ids], training=False)
        return tuple(value.new_zeros((len(observations), *value.shape[1:])).index_copy_(
            0, self.ids, value) for value in values)


class FlashSACCollection:
    def __init__(self, vecenv, models, native_config, replay):
        driver = getattr(vecenv, 'driver_env', vecenv)
        if not driver.async_resets:
            raise ValueError('The training collector requires the platform async_resets=True path')
        _official_networks()  # Resolve the pinned package and its known dependency boundary.
        native = importlib.import_module('flash_rl.agents.flashSAC.agent')
        rewards = importlib.import_module('flash_rl.agents.utils.reward_normalization')
        self._sample_native = native._sample_flashsac_actions
        self._return_stats_native = rewards._update_reward_stats
        self.actor = models.actor
        self.recurrent = getattr(self.actor, 'is_recurrent', False)
        self._head_view = (models.sampling_actor if hasattr(models, 'sampling_actor') else
                           native.Network(network=self.actor.head if self.recurrent else self.actor))
        if not self.recurrent:
            self._head_view = _ReceiveActor(self._head_view)
        self.collector = DriveCollector(vecenv)
        self.replay = replay
        self.device = next(self.actor.parameters()).device
        n = vecenv.num_agents
        width = (self.actor.backbone.hidden_size if self.recurrent else
                 vecenv.single_observation_space.shape[-1])
        self._inputs = torch.zeros((n, width), device=self.device)
        self._h = self._inputs if self.recurrent else None
        self._c = torch.zeros_like(self._h) if self.recurrent else None
        self._memory_starts = np.ones(n, dtype=bool)
        self.collection_id = -1
        self._zeta_cdf = native._build_truncated_zeta_cdf(
            mu=native_config['actor_noise_zeta_mu'], max_n=native_config['actor_noise_zeta_max']
        ).to(self.device)
        self._repeat_n = torch.tensor(1, dtype=torch.int32, device=self.device)
        self._repeat_count = torch.tensor(0, dtype=torch.int32, device=self.device)
        self._noise = torch.randn((n, *vecenv.single_action_space.shape), device=self.device)
        self.normalizer = None
        if native_config['normalize_reward']:
            self.normalizer = rewards.RewardNormalizer(
                gamma=native_config['gamma'], G_max=native_config['normalized_G_max'],
                load_rms=native_config['load_reward_normalizer'], device=self.device)
            self.normalizer.G_r = torch.zeros(n, dtype=torch.float32, device=self.device)
        self.received_slots = 0
        self.valid_transitions = 0
        self._has_transition = False
        self._can_step = False

    @torch.no_grad()
    def begin_collection(self):
        """Called at the original platform collection boundary, never on agent done."""
        if self.recurrent:
            self._h.zero_()
            self._c.zero_()
        self._memory_starts.fill(True)
        self.collection_id += 1

    def reset(self, seed):
        self.collector.reset(seed)
        self.begin_collection()
        self.received_slots = int(self.collector.received_mask.sum())
        self.valid_transitions = 0
        self._has_transition = False
        self._can_step = True

    @torch.no_grad()
    def _actions(self, replay_ready):
        ids = torch.as_tensor(self.collector.agent_ids, dtype=torch.long, device=self.device)
        observations = torch.as_tensor(
            self.collector.observations, dtype=torch.float32, device=self.device)
        if self.recurrent:
            features, state = self.actor.backbone.step_features(
                observations, {'lstm_h': self._h[ids], 'lstm_c': self._c[ids]})
            self._h.index_copy_(0, ids, features)
            self._c.index_copy_(0, ids, state['lstm_c'])
        else:
            self._inputs.index_copy_(0, ids, observations)
        # Same readiness/previous-transition gate as official train.py. Memory still advances.
        if not replay_ready or not self._has_transition:
            return np.asarray(self.collector.vecenv.action_space.sample(), dtype=np.float32)
        # Native repeat counters stay scalar. Full tables refresh all cached noise at one
        # shared boundary, including agents whose workers are not in this receive batch.
        if not self.recurrent:
            self._head_view.ids = ids
        self._noise, actions, self._repeat_count, self._repeat_n = self._sample_native(
            actor=self._head_view, noise=self._noise, observations=self._inputs, temperature=1.0,
            cur_count=self._repeat_count, cur_n=self._repeat_n, zeta_cdf=self._zeta_cdf)
        return actions[ids].cpu().numpy()

    @torch.no_grad()
    def _observe(self, transition):
        valid = transition['valid']
        count = int(valid.sum())
        self.valid_transitions += count
        self._has_transition |= count > 0
        if self.normalizer is None:
            return
        # Removed-agent rows are excluded from moments/losses, but their done
        # events must still advance the native return state (zero-reward padding).
        inactive_done = ~valid & (transition['terminated'] | transition['truncated'])
        if inactive_done.any():
            inactive_ids = torch.as_tensor(transition['agent_ids'][inactive_done],
                                           dtype=torch.long, device=self.device)
            returns, _ = self._return_stats_native(
                reward=torch.as_tensor(transition['reward'][inactive_done], device=self.device),
                terminated=torch.as_tensor(transition['terminated'][inactive_done], device=self.device),
                truncated=torch.as_tensor(transition['truncated'][inactive_done], device=self.device),
                G_r=self.normalizer.G_r.index_select(0, inactive_ids),
                G_r_max=self.normalizer.G_r_max, gamma=self.normalizer.gamma)
            self.normalizer.G_r.index_copy_(0, inactive_ids, returns)
        if count == 0:
            return
        ids = torch.as_tensor(transition['agent_ids'][valid], dtype=torch.long, device=self.device)
        full_returns = self.normalizer.G_r
        self.normalizer.G_r = full_returns.index_select(0, ids)
        try:
            self.normalizer.update_reward_stats(
                reward=torch.as_tensor(transition['reward'][valid], device=self.device),
                terminated=torch.as_tensor(transition['terminated'][valid], device=self.device),
                truncated=torch.as_tensor(transition['truncated'][valid], device=self.device))
            full_returns.index_copy_(0, ids, self.normalizer.G_r)
        finally:
            self.normalizer.G_r = full_returns

    def step(self, *, profile=None, epoch=0):
        """Collect, insert into replay, then update official reward statistics once."""
        if not self._can_step:
            raise RuntimeError('Reset the collector before stepping')
        ids = self.collector.agent_ids
        starts = self._memory_starts[ids].copy()
        if profile is not None:
            profile('eval_forward', epoch, nest=True)
        actions = self._actions(self.replay.can_sample())
        if profile is not None:
            profile('env', epoch)
        self.collector.send(actions, memory_starts=starts, collection_id=self.collection_id)
        self._memory_starts[ids] = False
        transition = self.collector.recv()
        # SPiCED learning reward: clip each step before n-step aggregation
        # and native normalization; collector.infos retains raw C metrics.
        transition['reward'] = np.clip(transition['reward'], -1.0, 1.0)
        self.received_slots += int(self.collector.received_mask.sum())
        if profile is not None:
            profile('eval_copy', epoch)
        self.replay.add(transition)
        if profile is not None:
            profile('eval_misc', epoch)
        self._observe(transition)
        return transition

    @property
    def infos(self):
        return self.collector.infos
