from __future__ import annotations

import torch
from torch import nn


class FlowEnergyNet(nn.Module):
    def __init__(self, hidden_dim: int, b_flow: float = 0.0, tau_flow: float = 1.0):
        super().__init__()
        if tau_flow <= 0:
            raise ValueError("tau_flow must be positive")
        self.b_flow = float(b_flow)
        self.tau_flow = float(tau_flow)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h: torch.Tensor, edges: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src = h[edges[:, 0]]
        dst = h[edges[:, 1]]
        z = torch.cat([src, dst, src - dst, src * dst], dim=1)
        energy = self.net(z).squeeze(-1)
        s = (energy - self.b_flow) / self.tau_flow
        p = torch.sigmoid(s)
        return energy, s, p
