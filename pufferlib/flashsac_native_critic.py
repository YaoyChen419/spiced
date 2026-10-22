"""Official fused critic with one additional per-Q observation input interface.

Source: Holiday-Robot/FlashSAC@87edc9061150ae9e962dd84e6544e27a1554b3ab,
flash_rl/agents/flashSAC/network.py. Copyright (c) 2026 Holiday Robotics.
MIT license: third_party/flashsac/LICENSE. See docs/flashsac_shared_components.md.
Only input concatenation/expansion changes; all layers and computations remain upstream.
"""
import torch
import torch.nn as nn
from flash_rl.agents.flashSAC.layer import (
    EnsembleCategoricalValue, EnsembleFlashSACBlock,
    EnsembleFlashSACEmbedder, EnsembleUnitRMSNorm,
)

class FlashSACDoubleCritic(nn.Module):
    """
    Double-Q for Clipped Double Q-learning.
    https://arxiv.org/pdf/1802.09477v3

    Fuses N parallel critic networks into single batched operations.
    All internal computation uses (N, batch, dim) tensor layout.
    """

    def __init__(
        self,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        num_bins: int,
        min_v: float,
        max_v: float,
        num_qs: int = 2,
    ):
        super().__init__()
        self.num_qs = num_qs

        self.embedder = EnsembleFlashSACEmbedder(num_qs, input_dim, hidden_dim)
        self.encoder = nn.ModuleList([EnsembleFlashSACBlock(num_qs, hidden_dim) for _ in range(num_blocks)])
        self.post_norm = EnsembleUnitRMSNorm(num_qs, hidden_dim)
        self.predictor = EnsembleCategoricalValue(
            num_ensemble=num_qs,
            hidden_dim=hidden_dim,
            num_bins=num_bins,
            min_v=min_v,
            max_v=max_v,
        )

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        training: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if observations.ndim == 3:
            if observations.shape[0] != self.num_qs:
                raise ValueError("Independent features must have one leading row per Q")
            action_rows = actions.unsqueeze(0).expand(self.num_qs, -1, -1)
            x = torch.cat((observations, action_rows), dim=-1)
        else:
            x = torch.cat((observations, actions), dim=-1)  # [B, in_dim]
            x = x.unsqueeze(0).expand(self.num_qs, -1, -1)  # [num_qs, B, in_dim]
        x = self.embedder(x, training)
        for block in self.encoder:
            x = block(x, training)
        x = self.post_norm(x)
        qs, infos = self.predictor(x, training)
        return qs, infos
