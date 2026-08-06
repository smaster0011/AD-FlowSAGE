from __future__ import annotations

import hashlib
import random
from collections import defaultdict

import numpy as np
import torch

from .persistent_graph import unordered


ACTIVE_PREFIXES = (
    "encoder.",
    "shared_flow_energy.",
    "propagation.compatibility.",
    "propagation.message_projection.",
    "propagation.layer_norm.",
    "direction.",
)


def set_deterministic(seed: int = 2024) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def classify_parameter(name: str) -> str:
    if name.startswith(ACTIVE_PREFIXES):
        return "ACTIVE_MAIN_ROUTE"
    if name.startswith("raw_edge_predictor."):
        return "INACTIVE_ABLATION_ONLY"
    return "EXPLICITLY_FROZEN"


def active_parameter_rows(model) -> list[dict]:
    return [{"parameter": name, "classification": classify_parameter(name), "requires_grad": bool(param.requires_grad)} for name, param in model.named_parameters()]


def audit_active_gradients(model) -> tuple[bool, list[dict]]:
    rows = []
    ok = True
    for name, param in model.named_parameters():
        cls = classify_parameter(name)
        if cls != "ACTIVE_MAIN_ROUTE":
            rows.append({"parameter": name, "classification": cls, "has_grad": param.grad is not None, "finite": "", "nonzero": "", "grad_norm": ""})
            continue
        has_grad = param.grad is not None
        finite = bool(has_grad and torch.isfinite(param.grad).all())
        grad_norm = float(param.grad.norm()) if has_grad else 0.0
        nonzero = grad_norm > 0.0
        ok = ok and has_grad and finite and nonzero
        rows.append({"parameter": name, "classification": cls, "has_grad": has_grad, "finite": finite, "nonzero": nonzero, "grad_norm": grad_norm})
    return ok, rows


def parameter_sha256(model) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def all_parameters_finite(model) -> bool:
    return all(bool(torch.isfinite(param.detach()).all()) for param in model.parameters())


def module_delta_norms(initial_state: dict, final_state: dict) -> list[dict]:
    by_module = defaultdict(float)
    for name, initial in initial_state.items():
        module = name.split(".")[0]
        delta = final_state[name].detach().cpu() - initial.detach().cpu()
        by_module[module] += float(torch.linalg.vector_norm(delta))
    return [{"module": module, "delta_norm": value} for module, value in sorted(by_module.items())]


def pregroup_by_source(edges: torch.Tensor) -> dict[int, torch.Tensor]:
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, (src, _) in enumerate(edges.detach().cpu().tolist()):
        groups[int(src)].append(idx)
    return {src: torch.tensor(indices, dtype=torch.long, device=edges.device) for src, indices in groups.items()}


def select_augmentation_topk_no_grad(
    model,
    x: torch.Tensor,
    augmentation_edges: torch.Tensor,
    regulator_sources: list[int],
    heldout_pairs: set[tuple[int, int]],
    topk_per_source: int = 2,
    chunk_size: int = 32768,
) -> tuple[torch.Tensor, list[dict], float]:
    import time

    start = time.perf_counter()
    device = x.device
    with torch.no_grad():
        h0 = model.encoder(x).detach()
        scores = torch.empty(augmentation_edges.shape[0], dtype=x.dtype, device=device)
        for start_idx in range(0, augmentation_edges.shape[0], chunk_size):
            end_idx = min(start_idx + chunk_size, augmentation_edges.shape[0])
            chunk = augmentation_edges[start_idx:end_idx]
            scores[start_idx:end_idx] = model.shared_flow_energy(h0, chunk)[1]
    by_source = pregroup_by_source(augmentation_edges)
    selected_rows = []
    audit = []
    for src in sorted(regulator_sources):
        idx = by_source.get(int(src), torch.empty(0, dtype=torch.long, device=device))
        candidates = []
        for row_idx in idx.detach().cpu().tolist():
            edge = tuple(map(int, augmentation_edges[row_idx].detach().cpu().tolist()))
            if edge[0] == edge[1] or unordered(edge) in heldout_pairs:
                continue
            candidates.append((float(scores[row_idx].detach().cpu()), edge[1], row_idx))
        ranked = sorted(candidates, key=lambda item: (-item[0], item[1]))[:topk_per_source]
        selected_scores = [item[0] for item in ranked]
        boundary_ties = 0
        if ranked:
            boundary = ranked[-1][0]
            boundary_ties = sum(1 for item in candidates if item[0] == boundary)
        selected_rows.extend(item[2] for item in ranked)
        audit.append({
            "source": int(src),
            "available_candidates": len(candidates),
            "selected_K": topk_per_source,
            "selected_count": len(ranked),
            "minimum_selected_s0": min(selected_scores) if selected_scores else "",
            "maximum_selected_s0": max(selected_scores) if selected_scores else "",
            "tie_count_at_boundary": boundary_ties,
        })
    selected = augmentation_edges[torch.tensor(selected_rows, dtype=torch.long, device=device)]
    return selected, audit, time.perf_counter() - start
