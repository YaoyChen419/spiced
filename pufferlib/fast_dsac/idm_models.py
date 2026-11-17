"""New IDM model components; training factory/checkpoint wiring is a later step."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn.utils.rnn import PackedSequence
from pufferlib.idm_encoder import IDMEncoder
from pufferlib.observation_memory import ObservationMemory
from pufferlib.observation_history import ObservationHistory
from .models import GaussianActorHead, SharedRecurrentTarget
from .networks import Critic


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


class IDMSharedRecurrentModel(nn.Module):
    def __init__(self,args,device,*,layout=None,input_size=64,hidden_size=256):
        super().__init__()
        if hidden_size!=args.actor_hidden_dim//2:raise ValueError('Preserve native Actor/LSTM width contract')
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
        self.model_spec=dict(architecture='idm_drive_lstm_shared_v1',encoder=encoder.spec,
                             hidden_size=hidden_size,feature_size=self.feature_size,gradient_owner='critic')

    def sequence_features(self,history):return self.memory.sequence(history)

    def policy_from_features(self,features,is_deterministic=False,clip=None):
        return self.actor_head(features,is_deterministic=is_deterministic,clip=clip)

    def values_from_features(self,features,actions):return self.critic_head(features,actions)

    @torch.no_grad()
    def collect_actions(self,observations,state=None,is_deterministic=False):
        h,c=self.memory.step(observations,state)
        features=self.memory.head_features(h,observations)
        action,_=self.actor_head.get_actions(features,is_deterministic=is_deterministic)
        return action,(h,c)

    def make_target(self):
        target=SharedRecurrentTarget(deepcopy(self.memory),deepcopy(self.critic_head))
        target.memory.lstm.flatten_parameters();target.requires_grad_(False)
        return target
