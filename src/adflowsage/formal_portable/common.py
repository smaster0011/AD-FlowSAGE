from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import pandas as pd
import torch

from adflowsage.data import edge_tensor, heldout_unordered_pairs, load_feature_matrix


FEATURE_FILES = {
    "Full435": "Full435_2633_genes.csv",
    "Base412": "Base412_2633_genes.csv",
    "Expr293": "Expr293_2633_genes.csv",
    "PermutedLowPH435": "Full435_2633_genes.csv",
}


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: str | Path, value: dict) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def protocol_root() -> Path:
    root = Path(str(files("adflowsage").joinpath("protocol_assets", "derived_protocol")))
    if not root.is_dir():
        raise FileNotFoundError("packaged protocol_assets/derived_protocol is missing")
    return root


def feature_path(data_root: str | Path, feature_mode: str) -> Path:
    try:
        name = FEATURE_FILES[feature_mode]
    except KeyError as exc:
        raise ValueError(f"unsupported feature mode: {feature_mode}") from exc
    path = Path(data_root) / "01_model_inputs" / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def split_path(data_root: str | Path, design: str, fold: int, kind: str) -> Path:
    suffix = {"train": "train_positives", "validation": "validation_positives", "test": "test_blind_pairs"}[kind]
    path = Path(data_root) / "03_gold_and_splits" / "split_manifests" / f"{design}_fold{fold}_{suffix}.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _pair_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if {"source", "target"}.issubset(frame.columns):
        return frame[["source", "target"]].astype(str)
    if {"endpoint_a", "endpoint_b"}.issubset(frame.columns):
        return frame[["endpoint_a", "endpoint_b"]].rename(columns={"endpoint_a": "source", "endpoint_b": "target"}).astype(str)
    raise ValueError(f"no edge columns in {path}")


def apply_frozen_permutation(x: torch.Tensor, seed: int) -> tuple[torch.Tensor, Path]:
    manifest = protocol_root().parent / "LOWPH_PERMUTATION_MANIFESTS" / f"LOWPH_PERMUTATION_seed{seed}.csv"
    sidecar = manifest.with_suffix(".sha256")
    if not manifest.is_file() or not sidecar.is_file():
        raise FileNotFoundError(f"frozen permutation missing for seed {seed}")
    expected = sidecar.read_text(encoding="utf-8").strip().split()[0].lower()
    if sha256(manifest) != expected:
        raise ValueError(f"permutation hash mismatch: {manifest}")
    frame = pd.read_csv(manifest)
    numeric = [c for c in frame.columns if pd.api.types.is_integer_dtype(frame[c])]
    if not numeric:
        raise ValueError("permutation manifest has no integer mapping column")
    mapping = frame[numeric[-1]].to_numpy(copy=True)
    if len(mapping) != x.shape[0] or sorted(mapping.tolist()) != list(range(x.shape[0])):
        raise ValueError("permutation mapping is missing, duplicated, or out of bounds")
    y = x.clone()
    y[:, -23:] = x[torch.as_tensor(mapping, dtype=torch.long), -23:]
    return y, manifest


@dataclass
class FoldInputs:
    nodes: list[str]
    x: torch.Tensor
    train_edges: torch.Tensor
    validation_edges: torch.Tensor
    test_edges: torch.Tensor
    augmentation_edges: torch.Tensor
    negative_edges: torch.Tensor
    heldout_pairs: set[tuple[int, int]]
    regulator_indices: list[int]
    paths: dict[str, Path]


def load_fold_inputs(data_root: str | Path, design: str, fold: int, seed: int, feature_mode: str) -> FoldInputs:
    data_root = Path(data_root).resolve(strict=True)
    feature = feature_path(data_root, feature_mode)
    nodes, x = load_feature_matrix(str(feature))
    permutation = None
    if feature_mode == "PermutedLowPH435":
        x, permutation = apply_frozen_permutation(x, seed)
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    train_file = split_path(data_root, design, fold, "train")
    valid_file = split_path(data_root, design, fold, "validation")
    test_file = split_path(data_root, design, fold, "test")
    train_frame = _pair_frame(train_file)
    valid_frame = _pair_frame(valid_file)
    test_frame = _pair_frame(test_file)
    heldout = heldout_unordered_pairs(pd.concat([valid_frame, test_frame]), node_to_idx)
    assets = protocol_root()
    augmentation_file = assets / "augmentation" / f"{design}_fold{fold}_clean_augmentation_candidates.csv"
    negative_file = assets / "negative_pools" / f"{design}_fold{fold}_train_seed{seed}_negative_edges.csv"
    for path in (augmentation_file, negative_file):
        if not path.is_file():
            raise FileNotFoundError(path)
    augmentation_frame = _pair_frame(augmentation_file)
    augmentation_frame = augmentation_frame[
        [tuple(sorted((node_to_idx.get(s, -1), node_to_idx.get(t, -1)))) not in heldout for s, t in augmentation_frame.itertuples(index=False, name=None)]
    ]
    regulator_file = data_root / "03_gold_and_splits" / "regulator_annotation_159.csv"
    regulators = pd.read_csv(regulator_file)["project_node_id"].astype(str).tolist()
    regulator_indices = [node_to_idx[node] for node in regulators if node in node_to_idx]
    paths = {
        "feature": feature,
        "train": train_file,
        "validation": valid_file,
        "test": test_file,
        "augmentation": augmentation_file,
        "negative": negative_file,
        "regulators": regulator_file,
    }
    if permutation is not None:
        paths["permutation"] = permutation
    return FoldInputs(
        nodes, x, edge_tensor(train_frame, node_to_idx), edge_tensor(valid_frame, node_to_idx),
        edge_tensor(test_frame, node_to_idx), edge_tensor(augmentation_frame, node_to_idx),
        edge_tensor(_pair_frame(negative_file), node_to_idx), heldout, regulator_indices, paths,
    )


def candidate_universe(data_root: str | Path) -> tuple[list[str], list[tuple[int, int]]]:
    feature = pd.read_csv(feature_path(data_root, "Full435"), usecols=[0])
    genes = feature.iloc[:, 0].astype(str).tolist()
    index = {gene: i for i, gene in enumerate(genes)}
    regulators = pd.read_csv(Path(data_root) / "03_gold_and_splits" / "regulator_annotation_159.csv")["project_node_id"].astype(str)
    pairs = [(index[source], target) for source in regulators if source in index for target in range(len(genes)) if target != index[source]]
    if len(pairs) != 418_488:
        raise ValueError(f"candidate universe is {len(pairs)}, expected 418488")
    return genes, pairs
