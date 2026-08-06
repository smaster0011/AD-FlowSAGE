from __future__ import annotations

import torch
from torch import nn


class SharedReceiverCenteredPropagation(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.compatibility = nn.Sequential(nn.Linear(hidden_dim * 2 + 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.message_projection = nn.Linear(hidden_dim + 2, hidden_dim, bias=False)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(0.0)
        self.single_shared_channel = True

    @staticmethod
    def _group_normalize(weights: torch.Tensor, group: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        alpha = torch.zeros_like(weights)
        for node in torch.unique(group).tolist():
            mask = group == int(node)
            denom = weights[mask].sum() + eps
            alpha[mask] = weights[mask] / denom
        return alpha

    def forward(
        self,
        h: torch.Tensor,
        edges: torch.Tensor,
        flow: dict[str, torch.Tensor],
        reverse_flow: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        del reverse_flow
        src, dst = edges[:, 0], edges[:, 1]
        receiver = torch.cat([src, dst])
        sender = torch.cat([dst, src])
        event_e = torch.cat([flow["E"], flow["E"]])
        event_s = torch.cat([flow["s"], flow["s"]])
        event_p = torch.cat([flow["p"], flow["p"]])
        context = torch.cat([h[receiver], h[sender], event_e[:, None], event_s[:, None]], dim=1)
        compatibility = torch.sigmoid(self.compatibility(context).squeeze(-1))
        u = event_p * compatibility
        alpha = self._group_normalize(u, receiver)
        message = self.message_projection(torch.cat([h[sender], event_e[:, None], event_s[:, None]], dim=1))
        contribution = alpha[:, None] * message
        aggregate = torch.zeros_like(h)
        aggregate.index_add_(0, receiver, contribution)
        h1 = self.layer_norm(h + self.dropout(aggregate))
        n = edges.shape[0]
        return {
            "H1": h1,
            "aggregate": aggregate,
            "receiver": receiver,
            "alpha": alpha,
            "u": u,
            "compatibility": compatibility,
            "contribution": contribution,
            "alpha_out": alpha[:n],
            "alpha_in": alpha[n:],
        }


FlowConstrainedBidirectionalAttention = SharedReceiverCenteredPropagation
