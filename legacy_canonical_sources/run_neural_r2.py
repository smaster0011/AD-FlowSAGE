from __future__ import annotations

import argparse
import copy
import csv
import ctypes
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
P20_ROOT = PACKAGE_ROOT.parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adflowsage_v2_torch.config import ADFlowSAGEV2TorchConfig
from adflowsage_v2_torch.losses import direction_loss, edge_existence_loss
from adflowsage_v2_torch.model import ADFlowSAGEV2Torch
from route_c_models_r2 import (
    IndependentOrderedDirectionModel,
    NoBidirectionalChannelsModel,
    NoDirectionalFlowCoreIsolated,
    NoFlowConstrainedAttentionModel,
    independent_ordered_direction_loss,
    no_flow_refinement_config,
    static_graph_config,
)

PROTOCOL_ID = "D2B_ROUTE_C_CLEAN_BIDIR_EXCLUSION_V1"
EXECUTION_ID = "ROUTE_C_CANONICAL_R2"
FORMAL_HARDENING_ID = "ROUTE_C_R2_4_FORMAL_HARDENING"
AUTHORIZED_SEEDS = (2024, 2025, 2026, 2027, 2028)
NEURAL_METHODS = (
    "FULL_CLEAN",
    "NO_DIRECTIONAL_FLOW_CORE_ISOLATED",
    "STATIC_GRAPH",
    "NO_FLOW_CONSTRAINED_ATTENTION",
    "NO_BIDIRECTIONAL_CHANNELS",
    "NO_FLOW_REFINEMENT",
    "INDEPENDENT_ORDERED_DIRECTION_HEAD",
    "NO_LOWPH",
    "P20_EXPR293",
    "P20_PERMUTED_LOWPH435",
    "P20_DEPTH0",
    "P20_DEPTH2",
    "P20_DEPTH3",
)
P20_METHODS = {
    "P20_EXPR293",
    "P20_PERMUTED_LOWPH435",
    "P20_DEPTH0",
    "P20_DEPTH2",
    "P20_DEPTH3",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_frame(frame: pd.DataFrame) -> str:
    return sha256_bytes(frame.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode("utf-8"))


def canonical_json_sha256(payload: object) -> str:
    return sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def formal_phase_name(methods: list[str], seed: int) -> str:
    if len(methods) == 1:
        return f"formal_neural_{methods[0]}_seed{seed}"
    joined = "__".join(sorted(methods))
    return f"formal_neural_MULTI_{sha256_bytes(joined.encode('utf-8'))[:12]}_seed{seed}"


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing empty CSV: {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False, float_format="%.17g")


def repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if parent.name == "P1_AD_FlowSAGE":
            return parent
    raise RuntimeError("P1_AD_FlowSAGE repository root not found")


def pair_key(source: str, target: str) -> tuple[str, str]:
    return tuple(sorted((str(source), str(target))))


def make_pair_id(source: str, target: str) -> str:
    return hashlib.sha256("|".join(pair_key(source, target)).encode("utf-8")).hexdigest()


def set_deterministic(seed: int) -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)


def random_state_snapshot() -> dict:
    return {
        "python_random": repr(random.getstate()),
        "numpy_random": repr(np.random.get_state()),
        "torch_random": torch.get_rng_state(),
    }


def current_rss_bytes() -> int:
    if os.name != "nt":
        return 0
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]
    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        return int(counters.PeakWorkingSetSize)
    return 0


def edge_tensor(frame: pd.DataFrame, mapping: dict[str, int], source: str = "source", target: str = "target") -> torch.Tensor:
    rows = [(mapping[str(s)], mapping[str(t)]) for s, t in frame[[source, target]].itertuples(index=False, name=None)]
    return torch.tensor(rows, dtype=torch.long)


def ensure_pair_id(frame: pd.DataFrame, source: str = "source", target: str = "target") -> pd.DataFrame:
    frame = frame.copy()
    if "pair_id" not in frame.columns:
        frame["pair_id"] = [make_pair_id(s, t) for s, t in frame[[source, target]].itertuples(index=False, name=None)]
    else:
        missing = frame["pair_id"].isna() | frame["pair_id"].astype(str).eq("")
        frame.loc[missing, "pair_id"] = [
            make_pair_id(s, t)
            for s, t in frame.loc[missing, [source, target]].itertuples(index=False, name=None)
        ]
    return frame


def choose_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    thresholds = np.unique(np.concatenate(([0.0], scores.astype(float), [1.0])))
    best_f1, best_threshold = -1.0, 0.0
    for threshold in thresholds:
        value = f1_score(labels, scores >= threshold, zero_division=0)
        if value > best_f1 + 1e-15 or (abs(value - best_f1) <= 1e-15 and threshold < best_threshold):
            best_f1, best_threshold = float(value), float(threshold)
    return best_threshold, best_f1


def edge_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    threshold, f1 = choose_threshold(labels, scores)
    predicted = scores >= threshold
    tp = int(((predicted == 1) & (labels == 1)).sum())
    fp = int(((predicted == 1) & (labels == 0)).sum())
    tn = int(((predicted == 0) & (labels == 0)).sum())
    fn = int(((predicted == 0) & (labels == 1)).sum())
    return {
        "edge_AUPR": float(average_precision_score(labels, scores)),
        "edge_AUROC": float(roc_auc_score(labels, scores)),
        "edge_F1": float(f1),
        "edge_threshold": float(threshold),
        "edge_TP": tp, "edge_FP": fp, "edge_TN": tn, "edge_FN": fn,
    }


def direction_metrics(labels: np.ndarray, predicted: np.ndarray, groups: list[str]) -> dict:
    unique = np.unique(labels)
    balanced = float(balanced_accuracy_score(labels, predicted)) if len(unique) == 2 else math.nan
    counts = Counter(groups)
    weights = np.asarray([1.0 / counts[g] for g in groups], dtype=float)
    regulator_balanced = float(balanced_accuracy_score(labels, predicted, sample_weight=weights)) if len(unique) == 2 else math.nan
    group_arr = np.asarray(groups)
    macro = float(np.mean([np.mean(predicted[group_arr == group] == labels[group_arr == group]) for group in sorted(counts)]))
    return {
        "direction_accuracy": float(np.mean(predicted == labels)),
        "direction_balanced_accuracy": balanced,
        "regulator_aware_direction_balanced_accuracy": regulator_balanced,
        "regulator_macro_direction_accuracy": macro,
        "direction_class_count": int(len(unique)),
    }


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def edge_hash(edges: torch.Tensor) -> str:
    rows = sorted(tuple(map(int, row)) for row in edges.detach().cpu().tolist())
    payload = "\n".join(f"{a}\t{b}" for a, b in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def set_jaccard(left: set[tuple[int, int]], right: set[tuple[int, int]]) -> float:
    union = left | right
    return 1.0 if not union else len(left & right) / len(union)


def normalized_entropy(counts: Iterable[int]) -> float:
    values = np.asarray(list(counts), dtype=float)
    values = values[values > 0]
    if len(values) <= 1:
        return 0.0
    probabilities = values / values.sum()
    return float(-(probabilities * np.log(probabilities)).sum() / np.log(len(probabilities)))


def grouped_attention_entropy(alpha: torch.Tensor, group: torch.Tensor) -> float:
    entropies = []
    alpha_np = alpha.detach().cpu().numpy().astype(float)
    group_np = group.detach().cpu().numpy()
    for node in np.unique(group_np):
        values = alpha_np[group_np == node]
        values = values[values > 0]
        if len(values) <= 1:
            entropies.append(0.0)
        else:
            values = values / values.sum()
            entropies.append(float(-(values * np.log(values)).sum() / np.log(len(values))))
    return float(np.mean(entropies)) if entropies else math.nan


def safe_corr(left: torch.Tensor, right: torch.Tensor) -> float:
    a = left.detach().cpu().numpy().astype(float)
    b = right.detach().cpu().numpy().astype(float)
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


class FoldData:
    pass


class Context:
    def __init__(self, seed: int):
        self.seed = int(seed)
        self.repo = repo_root()
        self.out = PACKAGE_ROOT
        self.derived = self.out / "derived_protocol"
        gate = json.loads((self.out / "03_GATE_R2_PREPARATION.json").read_text(encoding="utf-8"))
        if gate.get("gate") != "READY_FOR_R2_UNIT_TESTS":
            raise RuntimeError("R2 assets not prepared")
        self.registry = json.loads((self.out / "02_R2_PROTOCOL_REGISTRY.json").read_text(encoding="utf-8"))
        hardening_path = self.out / "13_R2_4_FORMAL_HARDENING_REGISTRY.json"
        if not hardening_path.is_file():
            raise RuntimeError("R2.4 formal hardening registry missing; apply the R2.4 hotfix first")
        self.hardening = json.loads(hardening_path.read_text(encoding="utf-8"))
        if self.hardening.get("gate") != "READY_FOR_R2_4_DRYRUN_REVALIDATION":
            raise RuntimeError(f"invalid R2.4 formal hardening registry: {self.hardening}")
        source_lock = pd.read_csv(self.out / "parent_route_snapshot/00_RC_R0_SOURCE_LOCK.csv", dtype=str)
        role_to_path = {row.role: self.repo / row.path for row in source_lock.itertuples(index=False)}
        self.feature_full = role_to_path["authoritative_integrated_input"]
        self.expression = role_to_path["publication293_expression"]
        self.regulator_universe = role_to_path["independent_regulator_universe"]
        self.feature_no_lowph = self.derived / "node_features_v11_NO_LOWPH.csv"
        self.bidirectional = {("cg0350", "cg0444"), ("cg1410", "cg1547"), ("cg2115", "cg2831")}
        self._feature_cache: dict[Path, pd.DataFrame] = {}
        provenance_path = self.out / "P20_PROVENANCE_REGISTRY.json"
        self.p20_provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.is_file() else None

    def config(self, method: str) -> ADFlowSAGEV2TorchConfig:
        input_dim = 293 if method == "P20_EXPR293" else (412 if method == "NO_LOWPH" else 435)
        depth = {
            "P20_DEPTH0": 0,
            "P20_DEPTH2": 2,
            "P20_DEPTH3": 3,
        }.get(method, 1)
        config = ADFlowSAGEV2TorchConfig(
            input_dim=input_dim,
            hidden_dim=32,
            encoder_type="linear",
            topk_per_source=25,
            route="AD_FLOWSAGE_V2_JOINT_FULL",
            default_prior="NO_PRIOR",
            use_flow=True,
            use_attention=True,
            use_augmentation=True,
            use_refinement=True,
            direction_loss_weight=0.5,
            b_flow=0.0,
            tau_flow=1.0,
            attention_dropout=0.0,
            refinement_count=depth,
            attention_heads=1,
            self_loops=False,
            pair_feature_contract="EMPTY",
        )
        if method == "NO_FLOW_REFINEMENT":
            return no_flow_refinement_config(config)
        if method == "STATIC_GRAPH":
            return static_graph_config(config)
        return config

    def model(self, method: str) -> ADFlowSAGEV2Torch:
        config = self.config(method)
        if method == "NO_DIRECTIONAL_FLOW_CORE_ISOLATED":
            return NoDirectionalFlowCoreIsolated(config)
        if method == "NO_FLOW_CONSTRAINED_ATTENTION":
            return NoFlowConstrainedAttentionModel(config)
        if method in {
            "NO_BIDIRECTIONAL_CHANNELS",
            "P20_EXPR293",
            "P20_PERMUTED_LOWPH435",
            "P20_DEPTH0",
            "P20_DEPTH2",
            "P20_DEPTH3",
        }:
            return NoBidirectionalChannelsModel(config)
        if method == "INDEPENDENT_ORDERED_DIRECTION_HEAD":
            return IndependentOrderedDirectionModel(config)
        return ADFlowSAGEV2Torch(config)

    def feature(self, method: str) -> pd.DataFrame:
        if method == "P20_EXPR293":
            path = self.expression
        else:
            path = self.feature_no_lowph if method == "NO_LOWPH" else self.feature_full
        if path not in self._feature_cache:
            frame = pd.read_csv(path)
            expected = 294 if method == "P20_EXPR293" else (413 if method == "NO_LOWPH" else 436)
            if frame.shape != (2633, expected):
                raise RuntimeError(f"unexpected feature shape {frame.shape} for {method}")
            self._feature_cache[path] = frame
        frame = self._feature_cache[path]
        if method != "P20_PERMUTED_LOWPH435":
            return frame
        lowph_manifest = pd.read_csv(self.derived / "NO_LOWPH_removed_columns.csv", dtype=str)
        lowph_columns = lowph_manifest["feature_name"].astype(str).tolist()
        if len(lowph_columns) != 23 or not set(lowph_columns).issubset(frame.columns):
            raise RuntimeError("authoritative 23-column Low-pH block is missing or inconsistent")
        manifest_dir = P20_ROOT / "05_variant_implementation" / "LOWPH_PERMUTATION_MANIFESTS"
        manifest_path = manifest_dir / f"LOWPH_PERMUTATION_seed{self.seed}.csv"
        sidecar_path = manifest_dir / f"LOWPH_PERMUTATION_seed{self.seed}.sha256"
        if not manifest_path.is_file() or not sidecar_path.is_file():
            raise RuntimeError(f"frozen Low-pH permutation missing for seed {self.seed}")
        expected_hash = sidecar_path.read_text(encoding="utf-8").strip()
        if expected_hash != sha256(manifest_path):
            raise RuntimeError(f"frozen Low-pH permutation hash mismatch for seed {self.seed}")
        mapping = pd.read_csv(manifest_path, dtype=str)
        required = {"seed", "new_row", "source_row", "gene", "source_gene"}
        if set(mapping.columns) != required or len(mapping) != len(frame):
            raise RuntimeError(f"invalid frozen Low-pH permutation schema/length for seed {self.seed}")
        if set(mapping["seed"].astype(int)) != {self.seed}:
            raise RuntimeError(f"frozen Low-pH permutation seed mismatch for seed {self.seed}")
        new_rows = mapping["new_row"].astype(int).to_numpy()
        permutation = mapping["source_row"].astype(int).to_numpy()
        if not np.array_equal(new_rows, np.arange(len(frame))):
            raise RuntimeError("frozen Low-pH permutation new_row is missing, duplicated, or unordered")
        if sorted(permutation.tolist()) != list(range(len(frame))):
            raise RuntimeError("frozen Low-pH permutation source_row is missing, duplicated, or out of range")
        genes = frame.iloc[:, 0].astype(str).to_numpy()
        if not np.array_equal(mapping["gene"].astype(str).to_numpy(), genes):
            raise RuntimeError("frozen Low-pH permutation gene order mismatch")
        if not np.array_equal(mapping["source_gene"].astype(str).to_numpy(), genes[permutation]):
            raise RuntimeError("frozen Low-pH permutation source_gene mismatch")
        permuted = frame.copy()
        permuted.loc[:, lowph_columns] = frame.loc[permutation, lowph_columns].to_numpy()
        return permuted

    def job_provenance(self, method: str, design: str, fold: int) -> dict:
        if method not in P20_METHODS:
            return {}
        if self.p20_provenance is None:
            raise RuntimeError("P20 provenance registry is missing")
        registry = self.p20_provenance
        runner_path = Path(__file__).resolve()
        model_path = runner_path.parent / "adflowsage_v2_torch" / "model.py"
        variant_path = P20_ROOT / "05_variant_implementation" / "VARIANT_SPECIFICATION.csv"
        feature_labels = {
            "P20_EXPR293": "Expr293",
            "P20_PERMUTED_LOWPH435": "PermutedLowPH435",
            "P20_DEPTH0": "Full435",
            "P20_DEPTH2": "Full435",
            "P20_DEPTH3": "Full435",
        }
        feature_manifest = P20_ROOT / "05_variant_implementation" / "FEATURE_COLUMN_MANIFESTS" / f"{feature_labels[method]}_columns.csv"
        permutation_sha = "NOT_APPLICABLE"
        if method == "P20_PERMUTED_LOWPH435":
            permutation_sha = sha256(P20_ROOT / "05_variant_implementation" / "LOWPH_PERMUTATION_MANIFESTS" / f"LOWPH_PERMUTATION_seed{self.seed}.csv")
        split_paths = {
            "train_positives": self.derived / "splits" / f"{design}_fold{fold}_train_positives.csv",
            "validation_positives": self.derived / "splits" / f"{design}_fold{fold}_validation_positives.csv",
            "train_direction_labels": self.derived / "direction_labels" / f"{design}_fold{fold}_train_direction_labels.csv",
            "validation_direction_labels": self.derived / "direction_labels" / f"{design}_fold{fold}_validation_direction_labels.csv",
        }
        negative_paths = {
            "train_negatives": self.derived / "negative_pools" / f"{design}_fold{fold}_train_seed{self.seed}_negative_edges.csv",
            "validation_negatives": self.derived / "negative_pools" / f"{design}_fold{fold}_validation_seed{self.seed}_negative_edges.csv",
        }
        payload = {
            "p20_run_neural_sha256": sha256(runner_path),
            "p20_model_sha256": sha256(model_path),
            "p20_variant_spec_sha256": sha256(variant_path),
            "p20_config_sha256": canonical_json_sha256(self.config(method).to_dict()),
            "actual_feature_table_sha256": sha256_frame(self.feature(method)),
            "feature_column_manifest_sha256": sha256(feature_manifest),
            "permutation_sha256": permutation_sha,
            "split_hashes": {name: sha256(path) for name, path in split_paths.items()},
            "negative_pool_hashes": {name: sha256(path) for name, path in negative_paths.items()},
        }
        expected = registry["methods"][method]
        for key in ("p20_run_neural_sha256", "p20_model_sha256", "p20_variant_spec_sha256"):
            if payload[key] != registry[key]:
                raise RuntimeError(f"P20 provenance registry mismatch: {key}")
        for key in ("p20_config_sha256", "feature_column_manifest_sha256"):
            if payload[key] != expected[key]:
                raise RuntimeError(f"P20 method provenance mismatch for {method}: {key}")
        return payload


def load_fold(ctx: Context, method: str, design: str, fold: int, dryrun: bool = False) -> FoldData:
    short = design
    feature = ctx.feature(method)
    nodes = feature.iloc[:, 0].astype(str).tolist()
    mapping = {node: index for index, node in enumerate(nodes)}
    data = FoldData()
    data.nodes = nodes
    data.mapping = mapping
    data.x = torch.tensor(feature.iloc[:, 1:].to_numpy(np.float32), dtype=torch.float32)
    train_pos = ensure_pair_id(pd.read_csv(ctx.derived / "splits" / f"{short}_fold{fold}_train_positives.csv", dtype=str))
    val_pos = ensure_pair_id(pd.read_csv(ctx.derived / "splits" / f"{short}_fold{fold}_validation_positives.csv", dtype=str))
    train_neg = ensure_pair_id(pd.read_csv(ctx.derived / "negative_pools" / f"{short}_fold{fold}_train_seed{ctx.seed}_negative_edges.csv", dtype=str))
    val_neg = ensure_pair_id(pd.read_csv(ctx.derived / "negative_pools" / f"{short}_fold{fold}_validation_seed{ctx.seed}_negative_edges.csv", dtype=str))
    train_dir = pd.read_csv(ctx.derived / "direction_labels" / f"{short}_fold{fold}_train_direction_labels.csv", dtype=str)
    val_dir = pd.read_csv(ctx.derived / "direction_labels" / f"{short}_fold{fold}_validation_direction_labels.csv", dtype=str)
    augmentation = pd.read_csv(ctx.derived / "augmentation" / f"{short}_fold{fold}_clean_augmentation_candidates.csv", dtype=str)
    blind = pd.read_csv(ctx.derived / "metric_membership" / f"{short}_fold{fold}_test_blind_membership.csv", dtype=str)
    if dryrun:
        train_pos, train_neg = train_pos.head(48), train_neg.head(48)
        val_pos, val_neg = val_pos.head(24), val_neg.head(24)
        train_dir = train_dir.head(min(12, len(train_dir)))
        val_dir = val_dir.head(min(8, len(val_dir)))
        augmentation = augmentation.head(160)
        blind = blind.head(12)
    train_supervision = pd.concat([train_pos.assign(label=1), train_neg.assign(label=0)], ignore_index=True)
    val_supervision = pd.concat([val_pos.assign(label=1), val_neg.assign(label=0)], ignore_index=True)
    data.train_positive_frame = train_pos
    data.train_positive_edges = edge_tensor(train_pos, mapping)
    data.train_edge_frame = train_supervision
    data.train_edge_edges = edge_tensor(train_supervision, mapping)
    data.train_edge_labels = torch.tensor(train_supervision["label"].to_numpy(np.float32))
    data.val_edge_frame = val_supervision
    data.val_edge_edges = edge_tensor(val_supervision, mapping)
    data.val_edge_labels = torch.tensor(val_supervision["label"].to_numpy(np.float32))
    data.train_dir_frame = train_dir
    data.train_dir_edges = edge_tensor(train_dir, mapping, "endpoint_a", "endpoint_b")
    data.train_dir_labels = torch.tensor(train_dir["direction_label"].astype(float).to_numpy(np.float32))
    data.val_dir_frame = val_dir
    data.val_dir_edges = edge_tensor(val_dir, mapping, "endpoint_a", "endpoint_b")
    data.val_dir_labels = torch.tensor(val_dir["direction_label"].astype(float).to_numpy(np.float32))
    data.val_dir_groups = val_dir["source_regulator_group"].astype(str).tolist()
    data.augmentation_frame = augmentation
    data.augmentation_edges = edge_tensor(augmentation, mapping)
    data.blind = blind
    data.heldout_pairs = {
        pair_key(a, b) for a, b in blind[["endpoint_a", "endpoint_b"]].itertuples(index=False, name=None)
    } | {
        pair_key(s, t) for s, t in val_pos[["source", "target"]].itertuples(index=False, name=None)
    }
    train_graph_pairs = {
        pair_key(data.nodes[int(a)], data.nodes[int(b)])
        for a, b in torch.cat([data.train_positive_edges, data.augmentation_edges]).tolist()
    }
    if train_graph_pairs & ctx.bidirectional:
        raise RuntimeError("bidirectional pair entered train graph inputs")
    return data


def select_graph(model: ADFlowSAGEV2Torch, data: FoldData, method: str, k: int = 25) -> tuple[torch.Tensor, dict]:
    train = data.train_positive_edges.detach().clone()
    if method == "STATIC_GRAPH":
        graph = train
        return graph, {
            "graph_edge_count": len(graph),
            "selected_augmentation_count": 0,
            "train_backbone_count": len(graph),
            "graph_mode": "STATIC_TRAINING_POSITIVE_BACKBONE_ONLY",
            "topk_boundary_tie_count": 0,
        }
    with torch.no_grad():
        h0 = model.encoder(data.x)
        edges = data.augmentation_edges
        scores = torch.empty(len(edges), dtype=data.x.dtype)
        for start in range(0, len(edges), 65536):
            stop = min(start + 65536, len(edges))
            scores[start:stop] = model.shared_flow_energy(h0, edges[start:stop])[1]
    src, dst, score = edges[:, 0].numpy(), edges[:, 1].numpy(), scores.numpy()
    chosen: list[int] = []
    tie_count = 0
    for source in np.unique(src):
        indexes = np.flatnonzero(src == source)
        order = np.lexsort((dst[indexes], -score[indexes]))
        take = min(k, len(order))
        chosen.extend(indexes[order[:take]].tolist())
        if len(order) > take and take > 0:
            boundary = score[indexes[order[take - 1]]]
            tie_count += int(np.sum(score[indexes] == boundary)) - 1
    selected = edges[torch.tensor(chosen, dtype=torch.long)]
    rows, seen = [], set()
    for edge in torch.cat([train, selected], dim=0).tolist():
        item = tuple(map(int, edge))
        if item not in seen:
            rows.append(item)
            seen.add(item)
    graph = torch.tensor(rows, dtype=torch.long)
    train_set = {tuple(map(int, row)) for row in train.tolist()}
    if not train_set.issubset(set(rows)):
        raise RuntimeError("training-positive backbone missing")
    return graph, {
        "graph_edge_count": len(graph),
        "selected_augmentation_count": len(selected),
        "train_backbone_count": len(train_set),
        "graph_mode": "FLOW_LOGIT_TOPK_PER_SOURCE",
        "topk_boundary_tie_count": max(0, tie_count),
    }


def combined_forward(model, data: FoldData, edge_edges: torch.Tensor, dir_edges: torch.Tensor, graph: torch.Tensor) -> dict:
    combined = torch.cat([edge_edges, dir_edges], dim=0)
    output = model(
        data.x,
        combined,
        data.train_positive_edges,
        data.augmentation_edges,
        persistent_graph_edges=graph,
    )
    n_edge = len(edge_edges)
    result = {
        "edge_s": output["s1"][:n_edge],
        "edge_p": output["p1"][:n_edge],
        "direction_logit": output["direction_logit"][n_edge:],
        "Pdir": output["Pdir"][n_edge:],
        "q_ij": output["q_ij"][n_edge:],
        "q_ji": output["q_ji"][n_edge:],
        "raw": output,
    }
    if "Pdir_ij" in output:
        result["Pdir_ij"] = output["Pdir_ij"][n_edge:]
        result["Pdir_ji"] = output["Pdir_ji"][n_edge:]
    return result


def evaluate(model, data: FoldData, method: str, graph: torch.Tensor) -> tuple[dict, dict]:
    model.eval()
    with torch.no_grad():
        output = combined_forward(model, data, data.val_edge_edges, data.val_dir_edges, graph)
    labels = data.val_edge_labels.numpy().astype(int)
    scores = output["edge_p"].numpy().astype(float)
    metrics = edge_metrics(labels, scores)
    direction_labels = data.val_dir_labels.numpy().astype(int)
    if method == "INDEPENDENT_ORDERED_DIRECTION_HEAD":
        predicted = (output["Pdir_ij"].numpy() >= output["Pdir_ji"].numpy()).astype(int)
    else:
        predicted = (output["Pdir"].numpy() >= 0.5).astype(int)
    metrics.update(direction_metrics(direction_labels, predicted, data.val_dir_groups))
    return output, metrics


def graph_diagnostics(graph: torch.Tensor, data: FoldData, raw: dict, previous: set[tuple[int, int]] | None) -> dict:
    graph_set = {tuple(map(int, row)) for row in graph.tolist()}
    train_set = {tuple(map(int, row)) for row in data.train_positive_edges.tolist()}
    augmentation = graph_set - train_set
    src_counts = Counter(a for a, _ in graph_set)
    dst_counts = Counter(b for _, b in graph_set)
    src = graph[:, 0]
    dst = graph[:, 1]
    result = {
        "graph_edge_set_hash": edge_hash(graph),
        "augmentation_edge_set_hash": hashlib.sha256(
            "\n".join(f"{a}\t{b}" for a, b in sorted(augmentation)).encode("utf-8")
        ).hexdigest(),
        "graph_jaccard_to_previous": math.nan if previous is None else set_jaccard(graph_set, previous),
        "graph_added_since_previous": 0 if previous is None else len(graph_set - previous),
        "graph_removed_since_previous": 0 if previous is None else len(previous - graph_set),
        "source_degree_max_share": max(src_counts.values()) / len(graph_set) if graph_set else math.nan,
        "target_degree_max_share": max(dst_counts.values()) / len(graph_set) if graph_set else math.nan,
        "source_degree_normalized_entropy": normalized_entropy(src_counts.values()),
        "target_degree_normalized_entropy": normalized_entropy(dst_counts.values()),
        "outgoing_attention_entropy": grouped_attention_entropy(raw["alpha_out"], src),
        "incoming_attention_entropy": grouped_attention_entropy(raw["alpha_in"], dst),
        "flow_outgoing_attention_correlation": safe_corr(raw["graph_flow_p"], raw["alpha_out"]),
        "flow_incoming_attention_correlation": safe_corr(raw["graph_flow_p"], raw["alpha_in"]),
        "flow_probability_min": float(raw["graph_flow_p"].min()),
        "flow_probability_max": float(raw["graph_flow_p"].max()),
        "flow_probability_mean": float(raw["graph_flow_p"].mean()),
        "exact_probability_tie_count": int(len(raw["graph_flow_p"]) - len(torch.unique(raw["graph_flow_p"]))),
    }
    return result


def validation_frames(data: FoldData, output: dict, metrics: dict, method: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    edge = data.val_edge_frame.copy()
    edge["score"] = output["edge_p"].detach().cpu().numpy()
    edge["predicted_label"] = (edge["score"].to_numpy(float) >= metrics["edge_threshold"]).astype(int)
    edge["split"] = "validation"
    edge["threshold_operator"] = ">="
    direction = data.val_dir_frame.copy()
    if method == "INDEPENDENT_ORDERED_DIRECTION_HEAD":
        p_ab = output["Pdir_ij"].detach().cpu().numpy()
        p_ba = output["Pdir_ji"].detach().cpu().numpy()
        predicted = (p_ab >= p_ba).astype(int)
        # Keep Pdir aliases for backward-compatible plotting, but make the
        # non-complementary ordered-probability contract explicit.
        direction["Pdir_ab"] = p_ab
        direction["Pdir_ba"] = p_ba
        direction["ordered_direction_probability_ab"] = p_ab
        direction["ordered_direction_probability_ba"] = p_ba
        direction["probability_contract"] = "INDEPENDENT_ORDERED_NOT_COMPLEMENTARY"
        direction["direction_logit"] = output["q_ij"].detach().cpu().numpy()
        direction["reverse_direction_logit"] = output["q_ji"].detach().cpu().numpy()
    else:
        p_ab = output["Pdir"].detach().cpu().numpy()
        direction["Pdir_ab"] = p_ab
        direction["Pdir_ba"] = 1.0 - p_ab
        direction["probability_contract"] = "ANTISYMMETRIC_COMPLEMENTARY"
        direction["direction_logit"] = output["direction_logit"].detach().cpu().numpy()
        predicted = (p_ab >= 0.5).astype(int)
    direction["direction_prediction"] = predicted
    direction["direction_correct"] = predicted == direction["direction_label"].astype(int).to_numpy()
    return edge, direction


def blind_scores(model, data: FoldData, method: str, graph: torch.Tensor) -> pd.DataFrame:
    pairs = data.blind.copy()
    ab = edge_tensor(pairs, data.mapping, "endpoint_a", "endpoint_b")
    ba = edge_tensor(pairs, data.mapping, "endpoint_b", "endpoint_a")
    edges = torch.cat([ab, ba], dim=0)
    model.eval()
    with torch.no_grad():
        output = model(
            data.x,
            edges,
            data.train_positive_edges,
            data.augmentation_edges,
            persistent_graph_edges=graph,
        )
    n = len(pairs)
    frame = pairs.copy()
    frame["edge_score_ab"] = output["p1"][:n].cpu().numpy()
    frame["edge_score_ba"] = output["p1"][n:].cpu().numpy()
    frame["Pdir_ab"] = output["Pdir"][:n].cpu().numpy()
    frame["Pdir_ba"] = output["Pdir"][n:].cpu().numpy()
    frame["directed_confidence_ab"] = frame["edge_score_ab"] * frame["Pdir_ab"]
    frame["directed_confidence_ba"] = frame["edge_score_ba"] * frame["Pdir_ba"]
    if method == "INDEPENDENT_ORDERED_DIRECTION_HEAD":
        frame["ordered_direction_probability_ab"] = output["Pdir_ij"][:n].cpu().numpy()
        frame["ordered_direction_probability_ba"] = output["Pdir_ij"][n:].cpu().numpy()
        frame["probability_contract"] = "INDEPENDENT_ORDERED_NOT_COMPLEMENTARY"
    else:
        frame["probability_contract"] = "ANTISYMMETRIC_COMPLEMENTARY"
    frame["label"] = "BLIND_NOT_ACCESSED"
    frame["ordered_test_orientation"] = "BLIND_NOT_ACCESSED"
    return frame


def valid_existing_job(ctx: Context, output_dir: Path, method: str, design: str, fold: int, seed: int) -> dict | None:
    result_path = output_dir / "job_result.json"
    if not result_path.is_file():
        return None
    result = json.loads(result_path.read_text(encoding="utf-8"))
    required = [
        "checkpoint.pt", "validation_scores.csv", "validation_direction_scores.csv",
        "blind_test_pair_scores.csv", "checkpoint_selection_trace.csv", "graph_history.csv",
    ]
    provenance_ok = True
    if method in P20_METHODS:
        expected_provenance = ctx.job_provenance(method, design, fold)
        provenance_ok = all(result.get(key) == value for key, value in expected_provenance.items())
        if provenance_ok:
            checkpoint = torch.load(output_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
            provenance_ok = all(checkpoint.get(key) == value for key, value in expected_provenance.items())
    ok = (
        result.get("status") == "PASS"
        and result.get("method") == method
        and result.get("design") == design
        and int(result.get("fold")) == fold
        and int(result.get("seed")) == seed
        and all((output_dir / name).is_file() for name in required)
        and result.get("checkpoint_sha256") == sha256(output_dir / "checkpoint.pt")
        and result.get("validation_score_sha256") == sha256(output_dir / "validation_scores.csv")
        and result.get("validation_direction_score_sha256") == sha256(output_dir / "validation_direction_scores.csv")
        and result.get("blind_score_sha256") == sha256(output_dir / "blind_test_pair_scores.csv")
        and result.get("graph_history_sha256") == sha256(output_dir / "graph_history.csv")
        and result.get("checkpoint_selection_trace_sha256") == sha256(output_dir / "checkpoint_selection_trace.csv")
        and result.get("r2_registry_hash") == json.loads((PACKAGE_ROOT / "02_R2_PROTOCOL_REGISTRY.json").read_text(encoding="utf-8"))["r2_registry_hash"]
        and result.get("formal_hardening_hash") == json.loads((PACKAGE_ROOT / "13_R2_4_FORMAL_HARDENING_REGISTRY.json").read_text(encoding="utf-8"))["formal_hardening_hash"]
        and float(result.get("checkpoint_reload_max_error", 1.0)) == 0.0
        and int(result.get("test_labels_accessed", 1)) == 0
        and int(result.get("ordered_test_orientation_accessed", 1)) == 0
        and provenance_ok
    )
    return result if ok else None


def train_job(ctx: Context, method: str, design: str, fold: int, output_dir: Path, dryrun: bool = False) -> dict:
    existing = valid_existing_job(ctx, output_dir, method, design, fold, ctx.seed)
    if existing is not None:
        print(f"SKIP_VALID method={method} design={design} fold={fold} seed={ctx.seed}", flush=True)
        return existing
    if output_dir.exists():
        raise RuntimeError(f"existing invalid/incomplete job directory: {output_dir}")
    output_dir.mkdir(parents=True)
    set_deterministic(ctx.seed)
    data = load_fold(ctx, method, design, fold, dryrun=dryrun)
    model = ctx.model(method)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
    maximum_epochs = 2 if dryrun else 100
    minimum_epochs = 2 if dryrun else 20
    patience = 2 if dryrun else 20
    trace: list[dict] = []
    states: dict[int, dict] = {}
    graph_history: list[dict] = []
    best_edge, stale = -math.inf, 0
    previous_graph: set[tuple[int, int]] | None = None
    peak_rss = current_rss_bytes()
    start = time.perf_counter()
    for epoch in range(1, maximum_epochs + 1):
        model.train()
        graph, graph_audit = select_graph(model, data, method, k=25)
        optimizer.zero_grad(set_to_none=True)
        output = combined_forward(model, data, data.train_edge_edges, data.train_dir_edges, graph)
        edge_loss = edge_existence_loss(output["edge_s"], data.train_edge_labels)
        if method == "INDEPENDENT_ORDERED_DIRECTION_HEAD":
            dir_loss = independent_ordered_direction_loss(output["q_ij"], output["q_ji"], data.train_dir_labels)
        else:
            dir_loss = direction_loss(
                output["direction_logit"],
                data.train_dir_labels,
                torch.ones_like(data.train_dir_labels),
                torch.zeros_like(data.train_dir_labels),
            )
        total = edge_loss + 0.5 * dir_loss
        if not torch.isfinite(total):
            raise RuntimeError("nonfinite loss")
        total.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()
        val_output, metrics = evaluate(model, data, method, graph)
        finite = all(np.isfinite(metrics[key]) for key in ("edge_AUPR", "edge_AUROC", "edge_F1"))
        diagnostics = graph_diagnostics(graph, data, output["raw"], previous_graph)
        graph_set = {tuple(map(int, row)) for row in graph.tolist()}
        row = {
            "epoch": epoch,
            "train_total_loss": float(total.detach()),
            "train_edge_loss": float(edge_loss.detach()),
            "train_direction_loss": float(dir_loss.detach()),
            "gradient_norm_before_clip": grad_norm,
            **metrics,
            **graph_audit,
            **diagnostics,
            "finite": finite,
            "eligible": finite,
        }
        trace.append(row)
        graph_history.append({"epoch": epoch, **graph_audit, **diagnostics})
        states[epoch] = {
            "model_state": copy.deepcopy(model.state_dict()),
            "graph": graph.detach().clone(),
            "optimizer_state": copy.deepcopy(optimizer.state_dict()),
        }
        previous_graph = graph_set
        if metrics["edge_AUPR"] > best_edge + 1e-12:
            best_edge, stale = metrics["edge_AUPR"], 0
        else:
            stale += 1
        peak_rss = max(peak_rss, current_rss_bytes())
        print(
            f"EPOCH method={method} design={design} fold={fold} seed={ctx.seed} "
            f"epoch={epoch} AUPR={metrics['edge_AUPR']:.6f} graph={len(graph)}",
            flush=True,
        )
        if epoch >= minimum_epochs and stale >= patience:
            break
    valid = [row for row in trace if row["eligible"]]
    best_aupr = max(row["edge_AUPR"] for row in valid)
    shortlist = [row for row in valid if row["edge_AUPR"] >= best_aupr - 0.005]
    selected = sorted(
        shortlist,
        key=lambda row: (
            -(row["direction_balanced_accuracy"] if np.isfinite(row["direction_balanced_accuracy"]) else -math.inf),
            row["epoch"],
        ),
    )[0]
    state = states[selected["epoch"]]
    model.load_state_dict(state["model_state"])
    optimizer.load_state_dict(state["optimizer_state"])
    graph = state["graph"]
    val_output, selected_metrics = evaluate(model, data, method, graph)
    edge_frame, direction_frame = validation_frames(data, val_output, selected_metrics, method)
    blind = blind_scores(model, data, method, graph)
    provenance = ctx.job_provenance(method, design, fold)
    checkpoint = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "graph": graph,
        "config": ctx.config(method).to_dict(),
        "method": method,
        "design": design,
        "fold": fold,
        "seed": ctx.seed,
        "protocol_id": PROTOCOL_ID,
        "parent_protocol_hash": ctx.registry["parent_protocol_hash"],
        "r2_registry_hash": ctx.registry["r2_registry_hash"],
        "execution_id": EXECUTION_ID,
        "formal_hardening_id": FORMAL_HARDENING_ID,
        "formal_hardening_hash": ctx.hardening["formal_hardening_hash"],
        "selected_epoch": selected["epoch"],
        "validation_threshold": selected_metrics["edge_threshold"],
        "random_state": random_state_snapshot(),
        "source_hashes": ctx.registry["implementation_hashes"],
        **provenance,
    }
    checkpoint_path = output_dir / "checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)
    clone = ctx.model(method)
    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    clone.load_state_dict(loaded["model_state"])
    clone_output, _ = evaluate(clone, data, method, loaded["graph"])
    reload_error = max(
        float((val_output["edge_p"] - clone_output["edge_p"]).abs().max()),
        float((val_output["Pdir"] - clone_output["Pdir"]).abs().max()),
    )
    graph_pairs = {pair_key(data.nodes[int(a)], data.nodes[int(b)]) for a, b in graph.tolist()}
    heldout_overlap = len(graph_pairs & data.heldout_pairs)
    bidirectional_overlap = len(graph_pairs & ctx.bidirectional)
    if heldout_overlap or bidirectional_overlap:
        raise RuntimeError(f"graph exclusion failure heldout={heldout_overlap} bidirectional={bidirectional_overlap}")
    write_frame(output_dir / "validation_scores.csv", edge_frame)
    write_frame(output_dir / "validation_direction_scores.csv", direction_frame)
    write_frame(output_dir / "blind_test_pair_scores.csv", blind)
    write_rows(output_dir / "checkpoint_selection_trace.csv", trace)
    write_rows(output_dir / "graph_history.csv", graph_history)
    result = {
        "method": method,
        "design": design,
        "fold": fold,
        "seed": ctx.seed,
        "status": "PASS",
        "dryrun": dryrun,
        "epochs_completed": len(trace),
        "selected_epoch": selected["epoch"],
        **selected_metrics,
        "validation_rows": len(edge_frame),
        "validation_direction_rows": len(direction_frame),
        "blind_pair_rows": len(blind),
        "blind_edge_metric_members": int(blind["edge_metric_member"].astype(str).str.lower().eq("true").sum()),
        "blind_direction_metric_members": int(blind["direction_metric_member"].astype(str).str.lower().eq("true").sum()),
        "blind_score_schema": ";".join(blind.columns),
        "checkpoint_reload_max_error": reload_error,
        "runtime_seconds": time.perf_counter() - start,
        "peak_rss_bytes": peak_rss,
        "parameter_count": count_parameters(model),
        "optimizer_steps": len(trace),
        "heldout_graph_overlap": heldout_overlap,
        "bidirectional_graph_overlap": bidirectional_overlap,
        "test_labels_accessed": 0,
        "ordered_test_orientation_accessed": 0,
        "checkpoint_sha256": sha256(checkpoint_path),
        "validation_score_sha256": sha256(output_dir / "validation_scores.csv"),
        "validation_direction_score_sha256": sha256(output_dir / "validation_direction_scores.csv"),
        "blind_score_sha256": sha256(output_dir / "blind_test_pair_scores.csv"),
        "graph_history_sha256": sha256(output_dir / "graph_history.csv"),
        "checkpoint_selection_trace_sha256": sha256(output_dir / "checkpoint_selection_trace.csv"),
        "r2_registry_hash": ctx.registry["r2_registry_hash"],
        "formal_hardening_id": FORMAL_HARDENING_ID,
        "formal_hardening_hash": ctx.hardening["formal_hardening_hash"],
        **provenance,
    }
    write_json(output_dir / "job_result.json", result)
    return result


def summarize(ctx: Context, results: list[dict], phase: str) -> None:
    summary_dir = ctx.out / "summaries"
    summary_dir.mkdir(exist_ok=True)
    job_rows = []
    metric_rows = []
    for result in results:
        job_rows.append({key: result.get(key) for key in (
            "method", "design", "fold", "seed", "status", "dryrun",
            "epochs_completed", "selected_epoch", "edge_AUPR", "edge_AUROC",
            "edge_F1", "direction_balanced_accuracy", "runtime_seconds",
            "peak_rss_bytes", "parameter_count", "checkpoint_reload_max_error",
            "test_labels_accessed", "ordered_test_orientation_accessed",
        )})
    write_rows(summary_dir / f"{phase}_JOB_REGISTRY.csv", job_rows)
    for method in sorted({row["method"] for row in results}):
        for design in ("SOURCE", "NODE"):
            current = [row for row in results if row["method"] == method and row["design"] == design]
            if not current:
                continue
            for metric in (
                "edge_AUPR", "edge_AUROC", "edge_F1", "edge_threshold",
                "direction_accuracy", "direction_balanced_accuracy",
                "regulator_aware_direction_balanced_accuracy",
                "regulator_macro_direction_accuracy",
            ):
                values = np.asarray([float(row[metric]) for row in current], dtype=float)
                metric_rows.append({
                    "method": method,
                    "design": design,
                    "seed": ctx.seed,
                    "metric": metric,
                    "mean_across_folds": float(np.nanmean(values)),
                    "sd_across_folds": float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0,
                    "N_folds": int(np.isfinite(values).sum()),
                    "evaluation_space": "validation_only",
                })
    write_rows(summary_dir / f"{phase}_VALIDATION_SUMMARY.csv", metric_rows)
    passed = all(
        row["status"] == "PASS"
        and row["test_labels_accessed"] == 0
        and row["ordered_test_orientation_accessed"] == 0
        and row["checkpoint_reload_max_error"] == 0.0
        for row in results
    )
    # Strict frozen NODE membership assertions for complete ten-fold method grids.
    if not any(row["dryrun"] for row in results):
        for method in sorted({row["method"] for row in results}):
            node = [row for row in results if row["method"] == method and row["design"] == "NODE"]
            if len(node) == 5:
                edge_members = sum(int(row["blind_edge_metric_members"]) for row in node)
                dir_members = sum(int(row["blind_direction_metric_members"]) for row in node)
                if edge_members != 709 or dir_members != 58:
                    raise RuntimeError(
                        f"NODE metric membership failure method={method}: edge={edge_members}, direction={dir_members}"
                    )
    write_json(summary_dir / f"{phase}_GATE.json", {
        "gate": "PASS" if passed else "FAIL",
        "phase": phase,
        "seed": ctx.seed,
        "jobs_complete": len(results),
        "methods": sorted({row["method"] for row in results}),
        "test_labels_accessed": 0,
        "ordered_test_orientation_accessed": 0,
        "r2_registry_hash": ctx.registry["r2_registry_hash"],
    })


def parse_methods(raw: str | None) -> list[str]:
    if raw is None:
        return list(NEURAL_METHODS)
    methods = [item.strip() for item in raw.split(",") if item.strip()]
    invalid = sorted(set(methods) - set(NEURAL_METHODS))
    if invalid:
        raise ValueError(f"unauthorized neural methods: {invalid}")
    return methods


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, choices=AUTHORIZED_SEEDS)
    parser.add_argument("--methods", default=None)
    parser.add_argument("--method", choices=NEURAL_METHODS, default=None)
    parser.add_argument("--design", choices=("SOURCE", "NODE"), default=None)
    parser.add_argument("--fold", type=int, choices=range(5), default=None)
    parser.add_argument("--dryrun", action="store_true")
    parser.add_argument("--recheck-tag", default=None)
    args = parser.parse_args()
    ctx = Context(args.seed)
    if args.method is not None:
        methods = [args.method]
    else:
        methods = parse_methods(args.methods)
    designs = [args.design] if args.design else ["SOURCE", "NODE"]
    folds = [args.fold] if args.fold is not None else list(range(5))
    if args.dryrun and (args.design is None or args.fold is None):
        raise ValueError("dryrun requires explicit --design and --fold")
    phase = (
        f"dryrun_{args.recheck_tag + '_' if args.recheck_tag else ''}seed{args.seed}_{designs[0]}_fold{folds[0]}"
        if args.dryrun
        else formal_phase_name(methods, args.seed)
    )
    root = ctx.out / "jobs" / phase
    results = []
    for method in methods:
        for design in designs:
            for fold in folds:
                output = root / method / f"{design}_fold{fold}_seed{args.seed}"
                print(f"START method={method} design={design} fold={fold} seed={args.seed}", flush=True)
                result = train_job(ctx, method, design, fold, output, dryrun=args.dryrun)
                results.append(result)
                print(
                    f"COMPLETE method={method} design={design} fold={fold} seed={args.seed} "
                    f"epochs={result['epochs_completed']} AUPR={result['edge_AUPR']:.6f}",
                    flush=True,
                )
    summarize(ctx, results, phase)
    print(f"R2_NEURAL_GATE_PASS phase={phase} jobs={len(results)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
