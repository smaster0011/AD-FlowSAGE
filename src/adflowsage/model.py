from __future__ import annotations

import torch
from torch import nn

from .config import ADFlowSAGEV2TorchConfig
from .direction import AntisymmetricDirectionHead
from .ordered_flow import DirectionalFlowCore
from .propagation import SharedReceiverCenteredPropagation
from .flow_energy import FlowEnergyNet
from .leakage_guards import assert_augmentation_subset, assert_no_duplicate_edges, assert_no_heldout_pairs
from .node_encoder import NodeEncoder
from .persistent_graph import assert_train_edges_once, build_persistent_graph_with_audit
from .raw_edge_predictor import RawEdgePredictor


class ADFlowSAGEV2Torch(nn.Module):
    def __init__(self, config: ADFlowSAGEV2TorchConfig):
        super().__init__()
        self.config = config
        self.encoder = NodeEncoder(config.input_dim, config.hidden_dim, config.encoder_type)
        self.shared_flow_energy = FlowEnergyNet(config.hidden_dim, config.b_flow, config.tau_flow)
        self.flow_core = DirectionalFlowCore(self.shared_flow_energy)
        self.propagation = SharedReceiverCenteredPropagation(config.hidden_dim)
        self.direction = AntisymmetricDirectionHead(config.hidden_dim)
        self.raw_edge_predictor = RawEdgePredictor(config.hidden_dim)
        self.route_b_status = "NOT_IMPLEMENTED_HISTORICAL_DIAGNOSTIC"
        self.refinement_count = config.refinement_count
        self.flow_call_count = 0
        self.attention_call_count = 0
        self.refinement_call_count = 0
        self.optimizer_steps = 0
        self.models_trained = False

    def _flow(self, h: torch.Tensor, edges: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.config.use_flow:
            self.flow_call_count += 1
            return self.flow_core(h, edges)
        zeros = torch.zeros(edges.shape[0], dtype=h.dtype, device=h.device)
        return {"E": zeros, "s": zeros, "p": torch.full_like(zeros, 0.5)}

    def forward(
        self,
        x: torch.Tensor,
        candidate_edges: torch.Tensor,
        train_positive_edges: torch.Tensor,
        augmentation_candidates: torch.Tensor,
        heldout_pairs: set[tuple[int, int]] | None = None,
        regulator_sources: list[int] | None = None,
        persistent_graph_edges: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        heldout_pairs = heldout_pairs or set()
        self.flow_call_count = 0
        self.attention_call_count = 0
        self.refinement_call_count = 0
        h0 = self.encoder(x)
        if self.config.route == "RAW_EDGEPREDICTOR":
            edge_score = self.raw_edge_predictor(h0, candidate_edges)
            zeros = torch.zeros(candidate_edges.shape[0], dtype=x.dtype, device=x.device)
            pdir = torch.full_like(edge_score, 0.5)
            return {
                "H0": h0,
                "H1": h0,
                "E0": zeros,
                "s0": zeros,
                "p0": edge_score,
                "E1": zeros,
                "s1": zeros,
                "p1": edge_score,
                "direction_logit": zeros,
                "Pdir": pdir,
                "q_ij": zeros,
                "q_ji": zeros,
                "W": edge_score * pdir,
                "attention_alpha_forward": zeros,
                "attention_alpha_reverse": zeros,
                "alpha_out": zeros,
                "alpha_in": zeros,
                "aggregate": torch.zeros_like(h0),
                "persistent_graph_edges": train_positive_edges,
                "persistent_graph_audit": [],
                "edge_score": edge_score,
                "directed_score": edge_score * pdir,
            }
        if self.config.route == "ROUTE_B_HISTORICAL_DIAGNOSTIC":
            raise NotImplementedError("Route-B status = NOT_IMPLEMENTED_HISTORICAL_DIAGNOSTIC")
        initial = self._flow(h0, candidate_edges)
        graph_edges = train_positive_edges if persistent_graph_edges is None else persistent_graph_edges
        graph_audit = []
        if self.config.use_augmentation and persistent_graph_edges is None:
            aug_flow = self._flow(h0, augmentation_candidates)
            graph_edges, graph_audit = build_persistent_graph_with_audit(train_positive_edges, augmentation_candidates, aug_flow["s"], self.config.topk_per_source, heldout_pairs, regulator_sources)
        assert_train_edges_once(graph_edges, train_positive_edges)
        assert_no_duplicate_edges(graph_edges)
        assert_no_heldout_pairs(graph_edges, heldout_pairs)
        assert_augmentation_subset(graph_edges, augmentation_candidates, train_positive_edges)
        graph_flow = self._flow(h0, graph_edges)
        graph_reverse_flow = self._flow(h0, graph_edges[:, [1, 0]])
        h1 = h0
        attention = None
        for step in range(self.refinement_count):
            step_flow = graph_flow if step == 0 else self._flow(h1, graph_edges)
            step_reverse_flow = graph_reverse_flow if step == 0 else self._flow(h1, graph_edges[:, [1, 0]])
            self.attention_call_count += 1
            attention = self.propagation(h1, graph_edges, step_flow, step_reverse_flow)
            h1 = attention["H1"]
        if attention is None:
            z_edge = torch.zeros(graph_edges.shape[0], dtype=x.dtype, device=x.device)
            attention = {
                "aggregate": torch.zeros_like(h0),
                "alpha_out": z_edge,
                "alpha_in": z_edge,
                "u_out": z_edge,
                "u_in": z_edge,
                "receiver": torch.cat([graph_edges[:, 0], graph_edges[:, 1]]),
                "alpha": torch.cat([z_edge, z_edge]),
                "u": torch.cat([z_edge, z_edge]),
                "compatibility": torch.cat([z_edge, z_edge]),
                "contribution": torch.zeros((2 * graph_edges.shape[0], h0.shape[1]), dtype=x.dtype, device=x.device),
            }
        if self.config.use_refinement:
            self.refinement_call_count += 1
            refined = self._flow(h1, candidate_edges)
        else:
            refined = initial
        reverse_refined = self._flow(h1, candidate_edges[:, [1, 0]]) if self.config.use_refinement else self._flow(h0, candidate_edges[:, [1, 0]])
        direction_logit, pdir, qij, qji = self.direction(h1, candidate_edges, refined["E"], refined["s"], reverse_refined["E"], reverse_refined["s"])
        edge_score = refined["p"]
        w = edge_score * pdir
        return {
            "H0": h0,
            "H1": h1,
            "E0": initial["E"],
            "s0": initial["s"],
            "p0": initial["p"],
            "E1": refined["E"],
            "s1": refined["s"],
            "p1": refined["p"],
            "direction_logit": direction_logit,
            "Pdir": pdir,
            "q_ij": qij,
            "q_ji": qji,
            "W": w,
            "attention_alpha_forward": attention["alpha_out"],
            "attention_alpha_reverse": attention["alpha_in"],
            "alpha_out": attention["alpha_out"],
            "alpha_in": attention["alpha_in"],
            "aggregate": attention["aggregate"],
            "receiver": attention["receiver"],
            "alpha": attention["alpha"],
            "compatibility": attention["compatibility"],
            "graph_flow_E": graph_flow["E"],
            "graph_flow_s": graph_flow["s"],
            "graph_flow_p": graph_flow["p"],
            "graph_reverse_flow_E": graph_reverse_flow["E"],
            "graph_reverse_flow_s": graph_reverse_flow["s"],
            "graph_reverse_flow_p": graph_reverse_flow["p"],
            "reverse_E1": reverse_refined["E"],
            "reverse_s1": reverse_refined["s"],
            "reverse_p1": reverse_refined["p"],
            "persistent_graph_edges": graph_edges,
            "persistent_graph_audit": graph_audit,
            "edge_score": edge_score,
            "directed_score": w,
        }
