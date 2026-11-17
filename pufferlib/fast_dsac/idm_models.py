"""Typed IDM shared model; reuses native heads and recurrent computation."""
from copy import deepcopy
from dataclasses import asdict
from tools.waymo_task_clustering.observation_schema import ObservationLayout, SCHEMA_VERSION
import torch
from torch import nn
from torch.nn.utils.rnn import PackedSequence
from pufferlib.idm_encoder import IDMEncoder
from pufferlib.observation_memory import ObservationMemory
from pufferlib.observation_history import ObservationHistory
from .models import GaussianActorHead, SharedRecurrentTarget
from .networks import Critic
from .computation import _actor_parameters, sample_actor


def idm_model_spec(args, n_obs, n_act, layout, *, input_size=64, hidden_size=256):
    """Validate the new contract independently of legacy Drive layout metadata."""
    if not isinstance(layout, ObservationLayout):
        raise ValueError("IDM requires an explicit ObservationLayout")
    if n_obs != layout.pack(layout.empty()).size or n_act != 3:
        raise ValueError("IDM requires its recorded observation layout and three delta_local actions")
    if args.obs_normalization is not False or args.reward_normalization is not False or args.num_steps != 1:
        raise ValueError("IDM requires raw categories/masks, one-step replay and no reward normalization")
    if args.anchor_lambda != 0 or args.anchor_path:
        raise ValueError("IDM does not accept BC anchor settings")
    if (type(args.actor_hidden_dim) is not int or args.actor_hidden_dim < 4
            or type(args.critic_hidden_dim) is not int or args.critic_hidden_dim < 4
            or type(input_size) is not int or input_size <= 0
            or type(hidden_size) is not int or hidden_size <= 0
            or hidden_size != args.actor_hidden_dim // 2):
        raise ValueError("Invalid IDM widths or native Actor/LSTM width contract")
    return dict(architecture="idm_drive_lstm_shared_v1",
                encoder=dict(schema=SCHEMA_VERSION, layout=asdict(layout), input_size=input_size,
                             hidden_size=hidden_size, summary_size=47, normalization="idm_physical_v1"),
                hidden_size=hidden_size, feature_size=hidden_size + 47, gradient_owner="critic",
                obs_normalization=False)


class IDMObservationMemory(ObservationMemory):
    def head_features(self,hidden,raw):
        return torch.cat([hidden,self.encoder.key_features(raw)],dim=-1)

    def sequence(self,observations):
        hidden=super().sequence(observations)
        if isinstance(observations,ObservationHistory):
            if observations.levels:
                tokens=torch.cat([level.tokens for level in observations.levels])
            else:
                plan=observations.sequence_plan
                tokens=torch.cat([chunk.packed.data if isinstance(chunk.packed,PackedSequence) else chunk.packed.flatten() for chunk in plan.chunks])
                if plan.restore is not None:tokens=tokens[plan.restore]
            raw=observations.observations[observations.observation_indices[tokens]]
        elif isinstance(observations,PackedSequence):raw=observations.data
        else:raw=observations
        return self.head_features(hidden,raw)


class IDMPolicyMixin:
    @torch.no_grad()
    def collect_actions(self,observations,state=None,is_deterministic=False):
        action, next_state, _ = self.collect_actions_with_mean(observations, state, is_deterministic)
        return action, next_state

    @torch.no_grad()
    def collect_actions_with_mean(self, observations, state=None, is_deterministic=False):
        """One recurrent step and one native sample; mean is a separate side channel."""
        h, c = self.memory.step(observations, state)
        features = self.memory.head_features(h, observations)
        parameters = _actor_parameters(self.actor_head, features)
        mean = parameters[0]
        action = mean if is_deterministic else sample_actor(self.actor_head, parameters)[0]
        return action, (h, c), mean


class IDMRecurrentPolicy(IDMPolicyMixin, nn.Module):
    """Inference memory and actor only; checkpoint keys match the shared model."""
    def __init__(self, args, spec, device):
        super().__init__()
        cfg = spec['encoder']
        layout = ObservationLayout(**cfg['layout'])
        self.hidden_size = spec['hidden_size']
        self.memory = IDMObservationMemory(IDMEncoder(layout, cfg['input_size'], self.hidden_size).to(device),
                                           device, hidden_size=self.hidden_size)
        self.actor_head = GaussianActorHead(3, args.num_envs, args.actor_hidden_dim, args.std_min, args.std_max,
            args.log_std_init, device, feature_dim=spec['feature_size'])


class IDMSharedRecurrentModel(IDMPolicyMixin, nn.Module):
    def __init__(self,args,device,*,layout=None,input_size=64,hidden_size=256):
        super().__init__()
        layout = layout or ObservationLayout()
        self.model_spec = idm_model_spec(args, layout.pack(layout.empty()).size, 3, layout,
                                         input_size=input_size, hidden_size=hidden_size)
        encoder=IDMEncoder(layout,input_size,hidden_size).to(device)
        # Same encoder initialization policy as build_drive_memory.
        for name,p in encoder.named_parameters():
            if 'bias' in name:nn.init.zeros_(p)
            elif 'weight' in name and p.ndim>=2:nn.init.orthogonal_(p,1.)
        self.memory=IDMObservationMemory(encoder,device,hidden_size=hidden_size)
        self.hidden_size=hidden_size;self.feature_size=hidden_size+encoder.summary_size
        self.actor_head=GaussianActorHead(3,args.num_envs,args.actor_hidden_dim,args.std_min,args.std_max,
            args.log_std_init,device,feature_dim=self.feature_size)
        self.critic_head=Critic(n_obs=self.feature_size,n_act=3,hidden_dim=args.critic_hidden_dim,
            v_min=args.v_min,v_max=args.v_max,device=device)
        assert self.model_spec["encoder"] == encoder.spec

    def sequence_features(self,history):return self.memory.sequence(history)

    def policy_from_features(self,features,is_deterministic=False,clip=None):
        return self.actor_head(features,is_deterministic=is_deterministic,clip=clip)

    def values_from_features(self,features,actions):return self.critic_head(features,actions)

    def make_target(self):
        target=SharedRecurrentTarget(deepcopy(self.memory),deepcopy(self.critic_head))
        target.memory.lstm.flatten_parameters();target.requires_grad_(False)
        return target
