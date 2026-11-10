"""Independent prediction of native Drive embeddings; no SAC losses or heads."""
import math

import torch
from torch import nn

from .decision_state import DecisionState
from .dynamics import DeltaLocalDynamics


class WorldModel(nn.Module):
    def __init__(self, embedding_size, memory_size, dt):
        super().__init__()
        self.dynamics = DeltaLocalDynamics(dt)
        self.register_buffer("delta_scale", torch.tensor([3.5, .1, math.pi / 6]))
        width = embedding_size
        self.trunk = nn.Sequential(
            nn.Linear(embedding_size + 2 * memory_size + 6, width), nn.LayerNorm(width), nn.Mish(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.Mish())
        self.embedding = nn.Linear(width, embedding_size)
        self.events = nn.Linear(width, 4)  # none, collision, offroad, both
        # Start with embedding persistence; keep native feature scale, no SimNorm.
        nn.init.zeros_(self.embedding.weight)
        nn.init.zeros_(self.embedding.bias)

    def forward(self, embedding, memory, action, ego, *, stopped=None, removed=None):
        command = action.float().clamp(-1, 1)
        next_ego = self.dynamics(ego.float(), command, stopped=stopped, removed=removed)
        delta = next_ego[..., 5:8]
        if stopped is not None:
            delta = torch.where(stopped[..., None], 0, delta)
        if removed is not None:
            delta = torch.where(removed[..., None], 0, delta)
        features = self.trunk(torch.cat((embedding, *memory, command, delta / self.delta_scale), -1))
        return embedding + self.embedding(features), self.events(features), next_ego


class WorldModelEnsemble(nn.Module):
    def __init__(self, embedding_size, memory_size, dt):
        super().__init__()
        self.members = nn.ModuleList([WorldModel(embedding_size, memory_size, dt) for _ in range(2)])


def build_world_model(learner, dt, *, learning_rate, weight_decay=0.0,
                      batch_size=256, horizon=3, rollout_decay=.5,
                      event_weight=1.0, max_grad_norm=1.0, context_length=32):
    memory = learner.shared_model.memory
    # CPU initialization uses a private temporary stream, restoring native RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(learner.args.seed)
        model = WorldModelEnsemble(memory.input_size, memory.hidden_size, dt).to(learner.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    spec = dict(architecture="native_embedding_ensemble_v1", ensemble_size=2, embedding_size=memory.input_size,
                memory_size=memory.hidden_size, dt=model.members[0].dynamics.dt, context_length=context_length,
                learning_rate=learning_rate, weight_decay=weight_decay,
                learning=dict(batch_size=batch_size, horizon=horizon, rollout_decay=rollout_decay,
                              event_weight=event_weight, max_grad_norm=max_grad_norm))
    return DecisionState(learner, model, optimizer, spec)
