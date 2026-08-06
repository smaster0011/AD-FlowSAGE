from __future__ import annotations

import torch


def unordered_pair(src: int, dst: int) -> tuple[int, int]:
    return tuple(sorted((int(src), int(dst))))


def assert_no_heldout_pairs(edges: torch.Tensor, heldout_pairs: set[tuple[int, int]]) -> None:
    bad = [tuple(map(int, e)) for e in edges.detach().cpu().tolist() if unordered_pair(e[0], e[1]) in heldout_pairs]
    if bad:
        raise ValueError(f"held-out unordered pairs in graph: {bad[:5]}")


def assert_no_duplicate_edges(edges: torch.Tensor) -> None:
    rows = [tuple(map(int, e)) for e in edges.detach().cpu().tolist()]
    if len(rows) != len(set(rows)):
        raise ValueError("persistent graph contains duplicate directed edges")


def assert_augmentation_subset(selected_edges: torch.Tensor, augmentation_edges: torch.Tensor, train_edges: torch.Tensor) -> None:
    train = {tuple(map(int, e)) for e in train_edges.detach().cpu().tolist()}
    aug = {tuple(map(int, e)) for e in augmentation_edges.detach().cpu().tolist()}
    bad = [e for e in [tuple(map(int, r)) for r in selected_edges.detach().cpu().tolist()] if e not in train and e not in aug]
    if bad:
        raise ValueError(f"augmentation outside C_augmentation: {bad[:5]}")


def assert_no_prohibited_metric_access(name: str) -> None:
    banned = ["auroc", "aupr", "f1", "p@100", "diracc", "validation_metric", "test_metric"]
    if any(b in name.lower() for b in banned):
        raise ValueError(f"metric access is prohibited in this phase: {name}")
