from __future__ import annotations

import torch
from torch import nn


class NodeEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, encoder_type: str = "linear"):
        super().__init__()
        if encoder_type == "linear":
            self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh())
        elif encoder_type == "mlp":
            mid = max(hidden_dim, min(128, input_dim))
            self.net = nn.Sequential(nn.Linear(input_dim, mid), nn.ReLU(), nn.Linear(mid, hidden_dim), nn.Tanh())
        else:
            raise ValueError(f"unsupported encoder_type: {encoder_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
