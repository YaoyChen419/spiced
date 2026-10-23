"""Native FlashSAC agent; adapt only asynchronous, masked Drive transitions."""
from collections import deque
from dataclasses import fields
from types import SimpleNamespace

import torch

from pufferlib.flashsac_models import _official_networks

_official_networks()
from flash_rl.agents.flashSAC.agent import FlashSACAgent, FlashSACConfig


class NativeReplay:
    """Keep native storage and n-step math, paired by global agent ID.

    A recv can contain different workers each time. Native n-step aggregation
    therefore needs an explicit per-agent temporal axis before uniform insertion.
    Optional PER metadata is separate from native transition storage.
    """
    priority = None

    def __init__(self, buffer, num_agents, n_step, gamma, per_config=None):
        self._native = buffer
        self.n_step, self.gamma = n_step, gamma
        self._aggregate = buffer._get_n_step_prev_transition.__func__
        # Records inserted below already contain native n-step returns.
        buffer._n_step = 1
        buffer._n_step_transitions = deque(maxlen=1)
        self._counts = torch.zeros(num_agents, dtype=torch.long, device=buffer._device)
        self._history = {}
        self.last_sample_size = 0
        self.priority = None
        if per_config and per_config['enabled']:
            from pufferlib.flashsac_native_per import TransitionPriorityIndex
            self.priority = TransitionPriorityIndex(
                buffer._max_length, buffer._device, per_config['alpha'],
                per_config['beta0'], per_config['epsilon'])
        self.sample_slots = self.importance_weights = None

    def __len__(self):
        return len(self._native)

    def can_sample(self):
        return self._native.can_sample()

    def add(self, transition):
        ids = torch.as_tensor(transition['agent_ids'], dtype=torch.long,
                              device=self._native._device)
        if not len(ids):
            return
        names = ('observation', 'action', 'reward', 'terminated', 'truncated',
                 'next_observation', 'valid')
        values = {key: self._native._to_tensor(transition[key]) for key in names}
        if not self._history:
            self._history = {key: value.new_empty((self.n_step, len(self._counts), *value.shape[1:]))
                             for key, value in values.items()}
        positions = self._counts[ids] % self.n_step
        for key, value in values.items():
            self._history[key][positions, ids] = value
        self._counts[ids] += 1
        ids = ids[self._counts[ids] >= self.n_step]
        if not len(ids):
            return
        order = (self._counts[ids][None] + torch.arange(
            self.n_step, device=ids.device)[:, None]) % self.n_step
        temporal = {key: value[order, ids[None]] for key, value in self._history.items()}
        done = temporal['terminated'].bool() | temporal['truncated'].bool()
        # Exclude invalid positions only until the first terminal/truncation,
        # exactly as the Drive recurrent adapter does for removed vehicles.
        before_done = torch.cat((torch.ones_like(done[:1]),
                                 done.cumsum(0)[:-1] == 0), dim=0)
        usable = (temporal['valid'].bool() | ~before_done).all(dim=0)
        if not usable.any():
            return
        transitions = deque({key: value[t, usable] for key, value in temporal.items()
                             if key != 'valid'} for t in range(self.n_step))
        view = SimpleNamespace(_n_step_transitions=transitions,
                               _n_step=self.n_step, _gamma=self.gamma)
        batch = self._aggregate(view)  # Untouched upstream reward/done/next-obs math.
        # A receive can be wider than a deliberately small test replay ring.
        for start in range(0, len(batch['reward']), self._native._max_length):
            chunk = {key: value[start:start + self._native._max_length]
                     for key, value in batch.items()}
            first = self._native._current_idx
            self._native.add(chunk)
            if self.priority is not None:
                slots = (torch.arange(len(chunk['reward']), device=self._native._device)
                         + first) % self._native._max_length
                self.priority.store(slots)

    def sample(self):
        if self.priority is None:
            batch = self._native.sample()
        else:
            self.sample_slots, self.importance_weights = self.priority.sample(
                self._native._sample_batch_size, len(self))
            self.importance_weights = self.importance_weights.to(self.learner_device, non_blocking=True)
            batch = self._native.sample(self.sample_slots)
        self.last_sample_size = len(batch['reward'])
        return batch

    def uniform_actor_batch(self):
        # Actor loss consumes observations and (only for BC) replay actions.
        # Draw the same uniform indices as native.sample(), without gathering
        # unused reward/done fields or doing any reward normalization here.
        native = self._native
        slots = torch.randint(0, len(self), (native._sample_batch_size,), device=native._device)
        batch = {
            'observation': native._observations[slots].to(self.learner_device, non_blocking=True),
            'next_observation': native._next_observations[slots].to(self.learner_device, non_blocking=True),
        }
        if self.actor_bc_alpha > 0:
            batch['action'] = native._actions[slots].to(self.learner_device, non_blocking=True)
        batch['actor_observation'] = batch['observation'][:, :self.actor_observation_dim]
        batch['actor_next_observation'] = batch['next_observation'][:, :self.actor_observation_dim]
        return batch

    def bind_critic_sample(self):
        pass  # Native feed-forward networks have no bound recurrent context.

    def update_priorities(self, errors):
        self.priority.update(self.sample_slots, errors)

    def set_progress(self, progress):
        if self.priority is not None:
            self.priority.beta = self.priority.beta0 + (1 - self.priority.beta0) * min(max(progress, 0.0), 1.0)

    def save(self, path):
        self._native.save(path)
        if self.priority is not None:
            torch.save(self.priority.state_dict(), str(path) + '.per.pt')

    def load(self, path):
        self._native.load(path)
        if self.priority is not None:
            state = torch.load(str(path) + '.per.pt', map_location=self._native._device, weights_only=False)
            self.priority.load_state_dict(state, len(self))
        # Like upstream, a restart begins new episodes and drops pending n-step rows.
        self._counts.zero_()
        self._history.clear()


class NativeFlashSACLearner(FlashSACAgent):
    """Official networks/update with counters and an explicitly enabled PER reduction."""

    def __init__(self, env, num_agents, native_config, per_config=None, policy_config=None):
        cfg = FlashSACConfig(**{item.name: native_config[item.name]
                               for item in fields(FlashSACConfig)})
        if policy_config is None:
            super().__init__(env.single_observation_space, env.single_action_space, {}, cfg)
        else:
            from pufferlib.flashsac_drive import initialize_drive_agent
            initialize_drive_agent(self, env, cfg, policy_config)
        self._replay_buffer = NativeReplay(self._replay_buffer, num_agents, cfg.n_step, cfg.gamma, per_config)
        self._replay_buffer.learner_device = self._device
        self._replay_buffer.actor_observation_dim = self._actor_observation_dim
        self._replay_buffer.actor_bc_alpha = cfg.actor_bc_alpha
        self._per_update = None
        if self._replay_buffer.priority is not None:
            from pufferlib.flashsac_per_learning import bind_per_update
            self._per_update = bind_per_update(self)
        self.critic_samples = self.actor_update_calls = 0

    def update(self):
        actor_due = self._update_step % self._cfg.actor_update_period == 0
        info = self._per_update() if self._per_update is not None else super().update()
        if self._replay_buffer.priority is not None:
            metrics = self._replay_buffer.priority.last_metrics
            keys = [key for key, value in metrics.items() if isinstance(value, torch.Tensor)]
            # One device-to-host transfer for all PER diagnostics; preserve the
            # existing per-update metric averaging performed by FlashSACMetrics.
            values = torch.stack([metrics[key].double() for key in keys]).cpu().tolist()
            info.update(zip(keys, values))
            info['per/beta'] = metrics['per/beta']
        self.critic_samples += self._replay_buffer.last_sample_size
        self.actor_update_calls += int(actor_due)
        return info

    def models(self):
        # Platform snapshots use uncompiled state-dict names, as in the Drive path.
        def original(network):
            return getattr(network.network, '_orig_mod', network.network)
        return SimpleNamespace(actor=original(self._actor), critic=original(self._critic),
                               target_critic=original(self._target_critic),
                               temperature=original(self._temperature), sampling_actor=self._actor)
