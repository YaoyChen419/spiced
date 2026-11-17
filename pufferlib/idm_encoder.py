"""Typed observation encoder adapted from PufferDrive 3.0 DriveBackbone.

Source: Emerge-Lab/PufferDrive@73ffdcbbe8e0c37ad82e4785af84f42daba828be,
_create_encoder and _encode_and_pool. MIT notice in ocean/drive/idm_relations.py.
Project additions: explicit hole masks, ordered lane points, fixed-role summaries.
"""
from dataclasses import asdict
import math
import torch
from torch import nn
from torch.nn import functional as F
import pufferlib.pytorch
from tools.waymo_task_clustering.observation_schema import ObservationLayout, SCHEMA_VERSION


class IDMEncoder(nn.Module):
    def __init__(self, layout=None, input_size=64, hidden_size=256):
        super().__init__();self.layout=layout or ObservationLayout()
        if type(input_size) is not int or input_size<=0 or type(hidden_size) is not int or hidden_size<=0:raise ValueError('Invalid encoder widths')
        self.hidden_size=hidden_size;self.ranges={};offset=0
        for name,array in self.layout.empty().items():
            self.ranges[name]=(offset,offset+array.size,array.shape);offset+=array.size
        self.observation_size=offset;self.summary_size=47
        self.spec=dict(schema=SCHEMA_VERSION,layout=asdict(self.layout),input_size=input_size,hidden_size=hidden_size,
                       summary_size=self.summary_size,normalization='idm_physical_v1')
        for name,values in dict(ego_scale=[35,10,8,1,1,1,1,1,1,1],context_scale=[200,200,1,1,1,1],
            partner_scale=[50,50,30,30,math.pi,10,4],lane_scale=[50,50,2,math.pi,5,1,35,1],
            edge_scale=[50,50,math.pi,10],summary_scale=[4,math.pi,.1,35,50,30,1,1,1,1,1]).items():
            self.register_buffer(name,torch.tensor(values,dtype=torch.float32))
        self.ego_encoder=self._mlp(28,input_size)
        self.partner_encoder=self._mlp(18,input_size)
        self.lane_encoder=self._mlp(self.layout.points_per_lane*20,input_size)
        self.boundary_encoder=self._mlp(17,input_size)
        self.control_encoder=self._mlp(22,input_size)
        self.reference_encoder=self._mlp(20+self.summary_size,input_size)
        self.fusion=nn.Sequential(nn.GELU(),pufferlib.pytorch.layer_init(nn.Linear(6*input_size,hidden_size)),nn.ReLU())

    @staticmethod
    def _mlp(width,out):
        return nn.Sequential(pufferlib.pytorch.layer_init(nn.Linear(width,out)),nn.LayerNorm(out),nn.ReLU(),
                             pufferlib.pytorch.layer_init(nn.Linear(out,out)))

    def part(self,obs,name):
        a,b,shape=self.ranges[name]
        return obs[...,a:b].reshape(*obs.shape[:-1],*shape)

    @staticmethod
    def _onehot(value,count):
        return F.one_hot(value.long(),count).to(value.dtype)

    @staticmethod
    def _pool(values,mask,encoder):
        # Mask before encoding as well: NaN/invalid categorical padding is not data.
        values=torch.where(mask.unsqueeze(-1),values,0.)
        encoded=encoder(values)
        encoded=encoded.masked_fill(~mask.unsqueeze(-1),torch.finfo(encoded.dtype).min)
        pooled=encoded.max(dim=1).values
        return torch.where(mask.any(dim=1,keepdim=True),pooled,0.)

    def key_features(self,obs):
        leading=obs.shape[:-1];flat=obs.reshape(-1,self.observation_size)
        lanes=self.part(flat,'lane_summaries');mask=self.part(flat,'lane_summaries_mask')>.5
        lanes=torch.where(mask.unsqueeze(-1),lanes/self.summary_scale,0.)
        target=self.part(flat,'reference_summary');valid=target[:,6:7]>.5
        target=torch.where(valid,target/self.summary_scale,0.)
        keys=torch.cat([lanes.flatten(1),target,mask.to(flat.dtype)],dim=-1)
        return keys.reshape(*leading,self.summary_size)

    def forward(self,obs):
        if obs.ndim!=2 or obs.shape[-1]!=self.observation_size:raise ValueError('IDM encoder observation layout mismatch')
        ego=torch.cat([self.part(obs,'baseline_ego'),self.part(obs,'ego')/self.ego_scale,
                       self.part(obs,'context')/self.context_scale],dim=-1)
        pm=self.part(obs,'partners_mask')>.5;p=torch.where(pm.unsqueeze(-1),self.part(obs,'partners'),0.)
        partners=torch.cat([p[...,:7]/self.partner_scale,self._onehot(p[...,7],4),self._onehot(p[...,8],6),p[...,9:10]],-1)
        lm=self.part(obs,'lanes_mask')>.5;l=torch.where(lm.unsqueeze(-1),self.part(obs,'lanes'),0.)
        lanes=torch.cat([l[...,:8]/self.lane_scale,self._onehot(l[...,8],4),self._onehot(l[...,9],6),l[...,10:11]],-1)
        lanes=torch.where(lm.unsqueeze(-1),lanes,0.)
        # Within-lane order is retained, including holes. Across-lane pooling is a set operation.
        lanes=torch.cat([lanes.flatten(2),lm.to(obs.dtype)],dim=-1)
        bm=self.part(obs,'boundaries_mask')>.5;b=torch.where(bm.unsqueeze(-1),self.part(obs,'boundaries'),0.)
        raw=b[...,4];category=torch.where((raw>=101)&(raw<=108),raw-98,torch.where(raw<=2,raw,0))
        boundaries=torch.cat([b[...,:4]/self.edge_scale,self._onehot(category,11),b[...,5:7]],-1)
        cm=self.part(obs,'controls_mask')>.5;c=torch.where(cm.unsqueeze(-1),self.part(obs,'controls'),0.)
        controls=torch.cat([c[...,:2]/50,self._onehot(c[...,2],3),self._onehot(c[...,3],9),c[...,4:5],
                            self._onehot(c[...,5],6),c[...,6:7]],-1)
        ref=self.part(obs,'reference')
        context=torch.cat([self._onehot(ref[:,0],4),self._onehot(ref[:,1],6),ref[:,2:3],self._onehot(ref[:,3],3),
                           ref[:,4:5],self._onehot(ref[:,5],4),ref[:,6:7]/35,self.key_features(obs)],-1)
        encoded=[self.ego_encoder(ego),self._pool(partners,pm,self.partner_encoder),
                 self._pool(lanes,lm.any(-1),self.lane_encoder),self._pool(boundaries,bm,self.boundary_encoder),
                 self._pool(controls,cm,self.control_encoder),self.reference_encoder(context)]
        return self.fusion(torch.cat(encoded,-1))
