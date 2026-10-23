"""Native FlashSAC agent; adapt only asynchronous, masked Drive transitions."""
from collections import deque
from dataclasses import fields
from types import SimpleNamespace

import torch

from pufferlib.flashsac_models import _official_networks

_official_networks()
from flash_rl.agents.flashSAC.agent import FlashSACAgent, FlashSACConfig


class NativeReplay:
    """Keep native uniform storage and n-step math, paired by global agent ID.

    A recv can contain different workers each time. Native n-step aggregation
    therefore needs an explicit per-agent temporal axis before uniform insertion.
    No features, recurrent contexts or custom sampling weights are stored.
    """
    priority = None

    def __init__(self, buffer, num_agents, n_step, gamma):
        self._native = buffer
        self.n_step, self.gamma = n_step, gamma
        self._aggregate = buffer._get_n_step_prev_transition.__func__
        # Records inserted below already contain native n-step returns.
        buffer._n_step = 1
        buffer._n_step_transitions = deque(maxlen=1)
        self._counts = torch.zeros(num_agents, dtype=torch.long, device=buffer._device)
        self._history = {}
        self.last_sample_size = 0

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
            self._native.add({key: value[start:start + self._native._max_length]
                              for key, value in batch.items()})

    def sample(self):
        batch = self._native.sample()
        self.last_sample_size = len(batch['reward'])
        return batch

    def set_progress(self, progress):
        pass  # Native uniform replay has no PER beta schedule.

    def save(self, path):
        self._native.save(path)

    def load(self, path):
        self._native.load(path)
        # Like upstream, a restart begins new episodes and drops pending n-step rows.
        self._counts.zero_()
        self._history.clear()


class NativeFlashSACLearner(FlashSACAgent):
    """Use the official constructor and update; add platform counters only."""

    def __init__(self, env, num_agents, native_config):
        cfg = FlashSACConfig(**{item.name: native_config[item.name]
                               for item in fields(FlashSACConfig)})
        super().__init__(env.single_observation_space, env.single_action_space, {}, cfg)
        self._replay_buffer = NativeReplay(self._replay_buffer, num_agents, cfg.n_step, cfg.gamma)
        self.critic_samples = self.actor_update_calls = 0

    def update(self):
        actor_due = self._update_step % self._cfg.actor_update_period == 0
        info = super().update()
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
