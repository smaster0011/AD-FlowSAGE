from __future__ import annotations

import pandas as pd
import torch


def load_feature_matrix(path: str) -> tuple[list[str], torch.Tensor]:
    df = pd.read_csv(path)
    id_column = "node_id" if "node_id" in df.columns else "gene_id"
    if id_column not in df.columns:
        raise ValueError("feature matrix requires node_id or gene_id as its identifier column")
    nodes = df[id_column].astype(str).tolist()
    x = torch.tensor(df.drop(columns=[id_column]).to_numpy("float32"))
    return nodes, x


def edge_tensor(df: pd.DataFrame, node_to_idx: dict[str, int]) -> torch.Tensor:
    rows = [(node_to_idx[str(s)], node_to_idx[str(t)]) for s, t in df[["source", "target"]].itertuples(index=False) if str(s) in node_to_idx and str(t) in node_to_idx]
    return torch.tensor(rows, dtype=torch.long)


def heldout_unordered_pairs(df: pd.DataFrame, node_to_idx: dict[str, int]) -> set[tuple[int, int]]:
    pairs = set()
    for s, t in df[["source", "target"]].itertuples(index=False):
        if str(s) in node_to_idx and str(t) in node_to_idx:
            pairs.add(tuple(sorted((node_to_idx[str(s)], node_to_idx[str(t)]))))
    return pairs
