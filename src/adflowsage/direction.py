from __future__ import annotations

import torch
from torch import nn


class AntisymmetricDirectionHead(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.q = nn.Sequential(nn.Linear(hidden_dim * 2 + 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1, bias=False))

    def score(self, h: torch.Tensor, edges: torch.Tensor, energy: torch.Tensor, logit: torch.Tensor) -> torch.Tensor:
        src = edges[:, 0]
        dst = edges[:, 1]
        z = torch.cat([h[src], h[dst], energy.unsqueeze(1), logit.unsqueeze(1)], dim=1)
        return self.q(z).squeeze(-1)

    def forward(
        self,
        h: torch.Tensor,
        edges: torch.Tensor,
        energy: torch.Tensor,
        logit: torch.Tensor,
        reverse_energy: torch.Tensor,
        reverse_logit: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rev = edges[:, [1, 0]]
        qij = self.score(h, edges, energy, logit)
        qji = self.score(h, rev, reverse_energy, reverse_logit)
        logit = qij - qji
        return logit, torch.sigmoid(logit), qij, qji
