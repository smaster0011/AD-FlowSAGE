from __future__ import annotations

import torch
from torch import nn

from .flow_energy import FlowEnergyNet


class DirectionalFlowCore(nn.Module):
    def __init__(self, energy_net: FlowEnergyNet):
        super().__init__()
        self.energy_net = energy_net

    def forward(self, h: torch.Tensor, edges: torch.Tensor) -> dict[str, torch.Tensor]:
        energy, score_logit, prob = self.energy_net(h, edges)
        return {"E": energy, "s": score_logit, "p": prob}
