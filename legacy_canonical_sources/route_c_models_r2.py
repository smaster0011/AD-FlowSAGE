from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn

from adflowsage_v2_torch.model import ADFlowSAGEV2Torch


class RawOrderedEdgeMLP(nn.Module):
    """Pre-registered ordered raw scorer for NO_DIRECTIONAL_FLOW_CORE_ISOLATED."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, h: torch.Tensor, edges: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src = h[edges[:, 0]]
        dst = h[edges[:, 1]]
        ordered = torch.cat([src, dst, src - dst, src * dst], dim=1)
        logit = self.net(ordered).squeeze(-1)
        probability = torch.sigmoid(logit)
        context = torch.zeros_like(logit)
        return context, logit, probability


class RawOrderedEdgeCore(nn.Module):
    def __init__(self, scorer: RawOrderedEdgeMLP):
        super().__init__()
        self.scorer = scorer

    def forward(self, h: torch.Tensor, edges: torch.Tensor) -> dict[str, torch.Tensor]:
        context, score, probability = self.scorer(h, edges)
        return {"E": context, "s": score, "p": probability}


class NoDirectionalFlowCoreIsolated(ADFlowSAGEV2Torch):
    """Replace only the directional-flow core with a generic ordered MLP."""

    def __init__(self, config):
        super().__init__(config)
        scorer = RawOrderedEdgeMLP(config.hidden_dim)
        self.shared_flow_energy = scorer
        self.flow_core = RawOrderedEdgeCore(scorer)
        self.replacement_scorer_name = "RawOrderedEdgeMLP"
        self.ablation_name = "NO_DIRECTIONAL_FLOW_CORE_ISOLATED"


class IndependentOrderedDirectionHead(nn.Module):
    """Two independently evaluated ordered logits instead of q_ij-q_ji."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.q = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def score(
        self,
        h: torch.Tensor,
        edges: torch.Tensor,
        context: torch.Tensor,
        edge_logit: torch.Tensor,
    ) -> torch.Tensor:
        src = edges[:, 0]
        dst = edges[:, 1]
        ordered = torch.cat(
            [h[src], h[dst], context.unsqueeze(1), edge_logit.unsqueeze(1)], dim=1
        )
        return self.q(ordered).squeeze(-1)

    def forward(
        self,
        h: torch.Tensor,
        edges: torch.Tensor,
        context: torch.Tensor,
        edge_logit: torch.Tensor,
        reverse_context: torch.Tensor,
        reverse_edge_logit: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        reverse_edges = edges[:, [1, 0]]
        q_ij = self.score(h, edges, context, edge_logit)
        q_ji = self.score(h, reverse_edges, reverse_context, reverse_edge_logit)
        # ADFlowSAGEV2Torch expects a direction_logit and Pdir.  For this
        # ablation, direction_logit is the ordered i->j logit; final selection
        # compares q_ij with q_ji explicitly in the runner.
        return q_ij, torch.sigmoid(q_ij), q_ij, q_ji


class IndependentOrderedDirectionModel(ADFlowSAGEV2Torch):
    def __init__(self, config):
        super().__init__(config)
        self.direction_head = IndependentOrderedDirectionHead(config.hidden_dim)
        self.ablation_name = "INDEPENDENT_ORDERED_DIRECTION_HEAD"

    def forward(self, *args, **kwargs):
        output = super().forward(*args, **kwargs)
        output["Pdir_ij"] = torch.sigmoid(output["q_ij"])
        output["Pdir_ji"] = torch.sigmoid(output["q_ji"])
        choose_ij = output["Pdir_ij"] >= output["Pdir_ji"]
        output["selected_direction_is_ij"] = choose_ij
        output["Pdir_selected"] = torch.where(
            choose_ij, output["Pdir_ij"], output["Pdir_ji"]
        )
        output["W_selected"] = output["p1"] * output["Pdir_selected"]
        output["reciprocal_probability_sum"] = (
            output["Pdir_ij"] + output["Pdir_ji"]
        )
        return output


def independent_ordered_direction_loss(
    q_ij: torch.Tensor, q_ji: torch.Tensor, direction_label: torch.Tensor
) -> torch.Tensor:
    labels = direction_label.to(dtype=q_ij.dtype)
    forward = torch.nn.functional.binary_cross_entropy_with_logits(q_ij, labels)
    reverse = torch.nn.functional.binary_cross_entropy_with_logits(
        q_ji, 1.0 - labels
    )
    return 0.5 * (forward + reverse)


class ContextOnlyBidirectionalAttention(nn.Module):
    """Remove only the direct multiplicative p gate from both channels."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.compat_out = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.compat_in = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.W_out = nn.Linear(hidden_dim + 2, hidden_dim, bias=False)
        self.W_in = nn.Linear(hidden_dim + 2, hidden_dim, bias=False)
        self.fusion_gate = nn.Linear(hidden_dim * 3, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(0.0)
        self.flow_probability_direct_gate = False

    @staticmethod
    def _group_normalize(
        weights: torch.Tensor, group: torch.Tensor, eps: float = 1e-12
    ) -> torch.Tensor:
        alpha = torch.zeros_like(weights)
        for node in torch.unique(group).tolist():
            mask = group == int(node)
            alpha[mask] = weights[mask] / (weights[mask].sum() + eps)
        return alpha

    def forward(
        self,
        h: torch.Tensor,
        edges: torch.Tensor,
        flow: dict[str, torch.Tensor],
        reverse_flow: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        del reverse_flow  # Same directed edge p_ij supports source and target roles.
        src, dst = edges[:, 0], edges[:, 1]
        pair = torch.cat(
            [h[src], h[dst], flow["E"].unsqueeze(1), flow["s"].unsqueeze(1)],
            dim=1,
        )
        compat_out = torch.sigmoid(self.compat_out(pair).squeeze(-1))
        compat_in = torch.sigmoid(self.compat_in(pair).squeeze(-1))
        u_out = compat_out
        u_in = compat_in
        alpha_out = self._group_normalize(u_out, src)
        alpha_in = self._group_normalize(u_in, dst)
        m_out = self.W_out(
            torch.cat([h[dst], flow["E"].unsqueeze(1), flow["s"].unsqueeze(1)], dim=1)
        )
        m_in = self.W_in(
            torch.cat([h[src], flow["E"].unsqueeze(1), flow["s"].unsqueeze(1)], dim=1)
        )
        h_out, h_in = torch.zeros_like(h), torch.zeros_like(h)
        contribution_out = alpha_out.unsqueeze(1) * m_out
        contribution_in = alpha_in.unsqueeze(1) * m_in
        h_out.index_add_(0, src, contribution_out)
        h_in.index_add_(0, dst, contribution_in)
        gate = torch.sigmoid(self.fusion_gate(torch.cat([h_out, h_in, h], dim=1)))
        h1 = self.layer_norm(h + self.dropout(gate * h_out + (1.0 - gate) * h_in))
        return {
            "H1": h1,
            "h_out": h_out,
            "h_in": h_in,
            "fusion_gate": gate,
            "alpha_out": alpha_out,
            "alpha_in": alpha_in,
            "u_out": u_out,
            "u_in": u_in,
            "contribution_out": contribution_out,
            "contribution_in": contribution_in,
            "compat_out": compat_out,
            "compat_in": compat_in,
        }


class NoFlowConstrainedAttentionModel(ADFlowSAGEV2Torch):
    def __init__(self, config):
        super().__init__(config)
        self.attention = ContextOnlyBidirectionalAttention(config.hidden_dim)
        self.ablation_name = "NO_FLOW_CONSTRAINED_ATTENTION"


class SingleChannelFlowConstrainedAttention(nn.Module):
    """Merge incoming/outgoing roles into one shared incident-message channel.

    For each directed edge i->j, two incident message events are constructed:
    i receives the downstream-neighbor representation of j, and j receives the
    upstream-neighbor representation of i.  Both events share one compatibility
    network, one message projection, and one receiver-wise normalization.  The
    same p_ij directly gates both events.  Thus the directed topology and flow
    gate are retained while role-specific parameters and gated fusion are removed.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.compat = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.W_message = nn.Linear(hidden_dim + 2, hidden_dim, bias=False)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(0.0)
        self.single_channel = True
        self.flow_probability_direct_gate = True

    @staticmethod
    def _group_normalize(
        weights: torch.Tensor, receiver: torch.Tensor, eps: float = 1e-12
    ) -> torch.Tensor:
        alpha = torch.zeros_like(weights)
        for node in torch.unique(receiver).tolist():
            mask = receiver == int(node)
            alpha[mask] = weights[mask] / (weights[mask].sum() + eps)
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
        # Shared channel: one event for the source role and one for target role.
        receiver = torch.cat([src, dst], dim=0)
        sender = torch.cat([dst, src], dim=0)
        event_E = torch.cat([flow["E"], flow["E"]], dim=0)
        event_s = torch.cat([flow["s"], flow["s"]], dim=0)
        event_p = torch.cat([flow["p"], flow["p"]], dim=0)
        pair = torch.cat(
            [h[receiver], h[sender], event_E.unsqueeze(1), event_s.unsqueeze(1)],
            dim=1,
        )
        compat = torch.sigmoid(self.compat(pair).squeeze(-1))
        u = event_p * compat
        alpha = self._group_normalize(u, receiver)
        message = self.W_message(
            torch.cat([h[sender], event_E.unsqueeze(1), event_s.unsqueeze(1)], dim=1)
        )
        contribution = alpha.unsqueeze(1) * message
        h_single = torch.zeros_like(h)
        h_single.index_add_(0, receiver, contribution)
        h1 = self.layer_norm(h + self.dropout(h_single))
        n = len(edges)
        zeros_gate = torch.zeros_like(h)
        return {
            "H1": h1,
            "h_out": h_single,
            "h_in": torch.zeros_like(h),
            "fusion_gate": zeros_gate,
            "alpha_out": alpha[:n],
            "alpha_in": alpha[n:],
            "u_out": u[:n],
            "u_in": u[n:],
            "contribution_out": contribution[:n],
            "contribution_in": contribution[n:],
            "compat_out": compat[:n],
            "compat_in": compat[n:],
        }


class NoBidirectionalChannelsModel(ADFlowSAGEV2Torch):
    def __init__(self, config):
        super().__init__(config)
        self.attention = SingleChannelFlowConstrainedAttention(config.hidden_dim)
        self.ablation_name = "NO_BIDIRECTIONAL_CHANNELS"


def no_flow_refinement_config(config):
    return replace(config, use_refinement=False, refinement_count=0)


def static_graph_config(config):
    return replace(config, use_augmentation=False)
