from __future__ import annotations

import torch


def unordered(edge: tuple[int, int]) -> tuple[int, int]:
    return tuple(sorted(edge))


def build_persistent_graph(
    train_positive_edges: torch.Tensor,
    augmentation_candidates: torch.Tensor,
    flow_scores: torch.Tensor,
    topk_per_source: int,
    heldout_pairs: set[tuple[int, int]],
    regulator_sources: list[int] | None = None,
) -> torch.Tensor:
    graph, _ = build_persistent_graph_with_audit(train_positive_edges, augmentation_candidates, flow_scores, topk_per_source, heldout_pairs, regulator_sources)
    return graph


def build_persistent_graph_with_audit(
    train_positive_edges: torch.Tensor,
    augmentation_candidates: torch.Tensor,
    flow_scores: torch.Tensor,
    topk_per_source: int,
    heldout_pairs: set[tuple[int, int]],
    regulator_sources: list[int] | None = None,
) -> tuple[torch.Tensor, list[dict]]:
    rows = [tuple(map(int, row)) for row in train_positive_edges.detach().cpu().tolist()]
    seen = set(rows)
    by_source: dict[int, list[tuple[float, int, int]]] = {}
    for (src, dst), score in zip(augmentation_candidates.detach().cpu().tolist(), flow_scores.detach().cpu().tolist()):
        edge = (int(src), int(dst))
        if edge[0] == edge[1] or unordered(edge) in heldout_pairs or edge in seen:
            continue
        by_source.setdefault(edge[0], []).append((float(score), edge[0], edge[1]))
    sources = sorted(set(regulator_sources if regulator_sources is not None else by_source.keys()))
    audit = []
    for src in sources:
        ranked_all = sorted(by_source.get(src, []), key=lambda x: (-x[0], x[2]))
        ranked = ranked_all[:topk_per_source]
        selected_scores = [score for score, _, _ in ranked]
        tie_count = 0
        if ranked and len(ranked_all) > len(ranked):
            boundary = ranked[-1][0]
            tie_count = sum(1 for score, _, _ in ranked_all if score == boundary)
        audit.append({
            "source": src,
            "available_candidates": len(ranked_all),
            "selected_K": topk_per_source,
            "selected_count": len(ranked),
            "minimum_selected_s0": min(selected_scores) if selected_scores else "",
            "maximum_selected_s0": max(selected_scores) if selected_scores else "",
            "tie_count_at_boundary": tie_count,
        })
        for _, s, d in ranked:
            if (s, d) not in seen:
                rows.append((s, d))
                seen.add((s, d))
    return torch.tensor(rows, dtype=torch.long, device=train_positive_edges.device), audit


def assert_train_edges_once(graph_edges: torch.Tensor, train_edges: torch.Tensor) -> None:
    graph_rows = [tuple(map(int, row)) for row in graph_edges.detach().cpu().tolist()]
    for row in [tuple(map(int, r)) for r in train_edges.detach().cpu().tolist()]:
        if graph_rows.count(row) != 1:
            raise ValueError(f"train edge not present exactly once: {row}")
