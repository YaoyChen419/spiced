"""Shared SPiCED Drive/LSTM inputs around the official FlashSAC networks.

This module contains no losses, optimizer, exploration rule, replay or EMA update.
Recurrent state is explicit: callers decide collection-window boundaries.
"""
from dataclasses import dataclass
import importlib
from pathlib import Path
import sys

import torch
from torch import nn

from pufferlib.ocean.torch import Drive, Recurrent


class _DriveFeatures(Drive):
    def decode_actions(self, hidden):
        # Preserve LSTMWrapper's output contract while exposing its actual hidden features.
        return hidden, hidden.new_zeros(hidden.shape[0])


class SharedDriveLSTM(nn.Module):
    def __init__(self, env, policy_config, rnn_config):
        super().__init__()
        if policy_config['hidden_size'] != rnn_config['input_size']:
            raise ValueError('Drive output and LSTM input widths must agree')
        self.recurrent = Recurrent(
            env, _DriveFeatures(env, **policy_config), **rnn_config)
        # Construct first so the common component initialization stays the platform's own.
        # Only the unused PPO output heads are removed, after the original initialization.
        del self.recurrent.policy.actor
        del self.recurrent.policy.value_fn
        self.hidden_size = self.recurrent.hidden_size

    @staticmethod
    def _state(state):
        if state is None or 'lstm_h' not in state or 'lstm_c' not in state:
            raise ValueError('Pass explicit LSTM h/c; use None values only at platform collection/training-fragment boundaries')
        if (state['lstm_h'] is None) != (state['lstm_c'] is None):
            raise ValueError('LSTM h/c must both be present or both be None')
        return dict(state)

    @torch.compiler.disable
    def training_features(self, observations, state):
        # Native actor updates temporarily freeze the critic. Keep the recurrent
        # frontend outside Dynamo so a frozen encoder graph cannot be reused by
        # the critic update without its parameter gradients. Heads stay compiled.
        state = self._state(state)
        context = state.pop('context', None)
        if context is not None:
            if state['lstm_h'] is not None or state['lstm_c'] is not None:
                raise ValueError('Replay contexts start at the original zero-state training boundary')
            context = context.to(observations.device)
            if context.lengths.shape[0] != observations.shape[0]:
                raise ValueError('Context rows must match the native observation batch')
            features, _ = self.recurrent(context.observations, state)
            time = context.observations.shape[1]
            indices = context.query_rows * time + context.lengths - 1
            # Only real query positions reach native head BatchNorm/losses; padded h/c is not reusable.
            return features.index_select(0, indices), None
        if state['lstm_h'] is not None:
            expected = (1, observations.shape[0], self.hidden_size)
            if state['lstm_h'].shape != expected or state['lstm_c'].shape != expected:
                raise ValueError(f'Training LSTM h/c must have shape {expected}')
        features, _ = self.recurrent(observations, state)
        return features, state

    def step_features(self, observations, state):
        if observations.ndim != 2:
            raise ValueError('Collection needs one observation per agent, without a time axis')
        state = self._state(state)
        if state['lstm_h'] is not None:
            expected = (observations.shape[0], self.hidden_size)
            if state['lstm_h'].shape != expected or state['lstm_c'].shape != expected:
                raise ValueError(f'Collection LSTM h/c must have shape {expected}')
        features, _ = self.recurrent.forward_eval(observations, state)
        return features, state


class RecurrentActor(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, observations, training, *, state):
        features, _ = self.backbone.training_features(observations, state)
        return self.head(features, training=training)

    def get_mean_and_std(self, observations, training, *, state):
        features, _ = self.backbone.training_features(observations, state)
        return self.head.get_mean_and_std(features, training=training)

    def distribution_step(self, observations, state):
        features, state = self.backbone.step_features(observations, state)
        mean, std = self.head.get_mean_and_std(features, training=False)
        return mean, std, state


class RecurrentDoubleCritic(nn.Module):
    def __init__(self, backbones, head):
        super().__init__()
        self.backbones = nn.ModuleList(backbones)
        self.head = head
        if len(backbones) not in (1, head.num_qs):
            raise ValueError('Use one shared backbone or one backbone per native Q')

    def forward(self, observations, actions, training, *, states):
        if len(states) != len(self.backbones):
            raise ValueError('Pass one recurrent state per registered backbone')
        if len(self.backbones) == 1:
            # Encode once. The official fused double-Q expands the same features
            # and keeps all Q parameters independent along its ensemble axis.
            features = self.backbones[0].training_features(observations, states[0])[0]
        else:
            features = torch.stack([
                backbone.training_features(observations, state)[0]
                for backbone, state in zip(self.backbones, states)
            ])
        return self.head(features, actions.reshape(-1, actions.shape[-1]), training=training)


@dataclass
class SharedModels:
    actor: RecurrentActor
    critic: RecurrentDoubleCritic
    target_critic: RecurrentDoubleCritic
    temperature: nn.Module


def _official_networks():
    root = Path(__file__).resolve().parents[1] / 'third_party/flashsac'
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        native = importlib.import_module('flash_rl.agents.flashSAC.network')
    except ModuleNotFoundError as exc:
        if exc.name == 'jax':
            raise RuntimeError(
                'Pinned official flash_rl.types imports JAX. Its compatibility dependency '
                'is unresolved; no package or type shim has been installed.') from exc
        raise
    expected = root / 'flash_rl/agents/flashSAC/network.py'
    if Path(native.__file__).resolve() != expected.resolve():
        raise RuntimeError('A different FlashSAC installation shadows the pinned source')
    return native


def build_actor(env, policy_config, rnn_config, native_config, *, network='drive-lstm'):
    """Same actor construction for training and actor-only evaluation snapshots."""
    native = _official_networks()
    if network == 'native':
        return native.FlashSACActor(
            num_blocks=native_config['actor_num_blocks'],
            input_dim=env.single_observation_space.shape[-1],
            hidden_dim=native_config['actor_hidden_dim'],
            action_dim=env.single_action_space.shape[-1])
    if network not in ('drive-lstm', 'drive-lstm-shared-q'):
        raise ValueError(f'Unknown FlashSAC network: {network}')
    actor_memory = SharedDriveLSTM(env, policy_config, rnn_config)
    return RecurrentActor(actor_memory, native.FlashSACActor(
        num_blocks=native_config['actor_num_blocks'], input_dim=actor_memory.hidden_size,
        hidden_dim=native_config['actor_hidden_dim'], action_dim=env.single_action_space.shape[0]))


def build_models(env, policy_config, rnn_config, native_config, device, *, network='drive-lstm'):
    """Build actual component paths, with optimizer/update wiring in flashsac_learning.py."""
    if env.single_action_space.shape != (3,):
        raise ValueError('The agreed continuous delta_local action interface has three components')
    native = _official_networks()
    if network not in ('drive-lstm', 'drive-lstm-shared-q'):
        raise ValueError(f'Unknown recurrent FlashSAC network: {network}')
    shared_q = network == 'drive-lstm-shared-q'
    if shared_q:
        head_type = native.FlashSACDoubleCritic
    else:
        from pufferlib.flashsac_native_critic import FlashSACDoubleCritic as head_type

    def memory():
        return SharedDriveLSTM(env, policy_config, rnn_config)

    actor = build_actor(env, policy_config, rnn_config, native_config, network=network)

    def critic():
        head = head_type(
            num_blocks=native_config['critic_num_blocks'],
            input_dim=rnn_config['hidden_size'] + env.single_action_space.shape[0],
            hidden_dim=native_config['critic_hidden_dim'], num_bins=native_config['critic_num_bins'],
            min_v=native_config['critic_min_v'], max_v=native_config['critic_max_v'])
        return RecurrentDoubleCritic([memory() for _ in range(1 if shared_q else head.num_qs)], head)

    online = critic()
    target = critic()
    target.load_state_dict(online.state_dict())
    temperature = native.FlashSACTemperature(initial_value=native_config['temp_initial_value'])
    return SharedModels(*(model.to(device) for model in (actor, online, target, temperature)))
