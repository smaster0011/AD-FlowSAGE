from __future__ import annotations

import torch
from torch import nn


class RawEdgePredictor(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        src = h[edges[:, 0]]
        dst = h[edges[:, 1]]
        z = torch.cat([src, dst, torch.abs(src - dst), src * dst], dim=1)
        return torch.sigmoid(self.net(z).squeeze(-1))
