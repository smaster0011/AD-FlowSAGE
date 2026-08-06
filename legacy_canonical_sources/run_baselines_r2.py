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
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from formal_baselines.vendor.gclink_adapted.run_gclink_frozen_formal_benchmark import (
    build_model as build_gclink,
    score_edges as score_gclink,
    train_epoch as train_gclink_epoch,
)
from formal_baselines.vendor.granet_adapted.run_granet_frozen_adapted_benchmark import (
    build_model as build_granet,
    construct_feature_views,
    score_edges as score_granet,
    train_epoch as train_granet_epoch,
)

AUTHORIZED_SEEDS = (2024, 2025, 2026, 2027, 2028)
BASELINES = ("Pearson", "GENIE3", "GCLink adapted", "GRANet adapted")
EXECUTION_ID = "ROUTE_C_CANONICAL_R2_3_BASELINE_HOTFIX"
EXPECTED_FORMAL_REGULATOR_COUNT = 159
FORMAL_HARDENING_ID = "ROUTE_C_R2_4_FORMAL_HARDENING"
BASELINE_RUNTIME_HOTFIX_ID = "ROUTE_C_R2_4_1_BASELINE_RUNTIME_HOTFIX"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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


def set_deterministic(seed: int) -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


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
    return torch.tensor(
        [(mapping[str(s)], mapping[str(t)]) for s, t in frame[[source, target]].itertuples(index=False, name=None)],
        dtype=torch.long,
    )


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
    return {
        "edge_AUPR": float(average_precision_score(labels, scores)),
        "edge_AUROC": float(roc_auc_score(labels, scores)),
        "edge_F1": float(f1),
        "edge_threshold": float(threshold),
        "edge_TP": int(((predicted == 1) & (labels == 1)).sum()),
        "edge_FP": int(((predicted == 1) & (labels == 0)).sum()),
        "edge_TN": int(((predicted == 0) & (labels == 0)).sum()),
        "edge_FN": int(((predicted == 0) & (labels == 1)).sum()),
    }




def optional_int(value):
    if value is None or str(value).strip().lower() in {"none", "null", "not_applicable", "n/a", ""}:
        return None
    return int(value)


def parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}

def absolute_pearson(a: np.ndarray, b: np.ndarray) -> float:
    ac, bc = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(ac) * np.linalg.norm(bc)
    return 0.0 if denom == 0 else abs(float(np.dot(ac, bc) / denom))


def formal_regulator_contract(
    frame: pd.DataFrame,
    expression_nodes: set[str],
    expected_count: int = EXPECTED_FORMAL_REGULATOR_COUNT,
) -> tuple[list[str], pd.DataFrame, dict]:
    """Resolve the frozen independent regulator universe.

    The locked regulator annotation contains 159 independent formal regulators.
    This is distinct from the number of sources retaining at least one eligible
    augmentation candidate after fold-specific exclusion (for example 152 in
    SOURCE fold 0).  Baselines such as GENIE3 must use the independent regulator
    universe rather than a fold-specific active-augmentation subset.
    """
    required = {"project_node_id", "formal_source_eligible"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"independent regulator universe missing columns: {missing}")
    work = frame.copy()
    work["project_node_id"] = work["project_node_id"].fillna("").astype(str).str.strip()
    eligible_mask = work["formal_source_eligible"].astype(str).str.strip().str.lower().eq("true")
    eligible = work.loc[eligible_mask & work["project_node_id"].ne("")].copy()
    duplicate_ids = eligible.loc[eligible["project_node_id"].duplicated(keep=False), "project_node_id"].tolist()
    if duplicate_ids:
        raise RuntimeError(f"duplicate formal regulator IDs: {sorted(set(duplicate_ids))}")
    mapped_mask = eligible["project_node_id"].isin(expression_nodes)
    unmatched = eligible.loc[~mapped_mask, "project_node_id"].tolist()
    selected = eligible.loc[mapped_mask].copy().reset_index(drop=True)
    values = selected["project_node_id"].tolist()
    audit = {
        "locked_annotation_rows": int(len(frame)),
        "formal_source_eligible_rows": int(len(eligible)),
        "unique_formal_regulator_ids": int(eligible["project_node_id"].nunique()),
        "expression_mapped_formal_regulators": int(len(selected)),
        "unmatched_formal_regulators": unmatched,
        "expected_formal_regulator_count": int(expected_count),
        "augmentation_active_source_count_is_fold_specific": True,
        "status": "PASS",
    }
    if len(values) != expected_count:
        audit["status"] = "FAIL"
        raise RuntimeError(
            "formal independent regulator contract failed: "
            f"expected={expected_count}, eligible={len(eligible)}, expression_mapped={len(values)}, "
            f"unmatched={unmatched}"
        )
    return values, selected, audit


def genie_predictors(regulators: list[str], target: str) -> list[str]:
    """Return candidate regulators for one GENIE3 target, excluding self."""
    return [regulator for regulator in regulators if regulator != str(target)]


class Context:
    def __init__(self, seed: int):
        self.seed = int(seed)
        self.repo = repo_root()
        self.out = PACKAGE_ROOT
        self.derived = self.out / "derived_protocol"
        self.registry = json.loads((self.out / "02_R2_PROTOCOL_REGISTRY.json").read_text(encoding="utf-8"))
        hardening_path = self.out / "13_R2_4_FORMAL_HARDENING_REGISTRY.json"
        if not hardening_path.is_file():
            raise RuntimeError("R2.4 formal hardening registry missing; apply the R2.4 hotfix first")
        self.hardening = json.loads(hardening_path.read_text(encoding="utf-8"))
        if self.hardening.get("gate") != "READY_FOR_R2_4_DRYRUN_REVALIDATION":
            raise RuntimeError(f"invalid R2.4 formal hardening registry: {self.hardening}")
        runtime_hotfix_path = self.out / "15_R2_4_1_BASELINE_RUNTIME_HOTFIX_REGISTRY.json"
        if not runtime_hotfix_path.is_file():
            raise RuntimeError("R2.4.1 baseline runtime hotfix registry missing")
        self.runtime_hotfix = json.loads(runtime_hotfix_path.read_text(encoding="utf-8"))
        if self.runtime_hotfix.get("gate") != "READY_FOR_R2_4_1_BASELINE_DRYRUN_REVALIDATION":
            raise RuntimeError(f"invalid R2.4.1 baseline runtime hotfix registry: {self.runtime_hotfix}")
        hotfix_path = self.out / "11_R2_3_BASELINE_HOTFIX_REGISTRY.json"
        if not hotfix_path.is_file():
            raise RuntimeError("R2.3 baseline hotfix registry missing; run apply_r2_3_baseline_hotfix.cmd")
        self.hotfix = json.loads(hotfix_path.read_text(encoding="utf-8"))
        if self.hotfix.get("gate") != "READY_FOR_R2_3_BASELINE_DRYRUN":
            raise RuntimeError(f"invalid R2.3 baseline hotfix registry: {self.hotfix}")
        source_lock = pd.read_csv(self.out / "parent_route_snapshot/00_RC_R0_SOURCE_LOCK.csv", dtype=str)
        role_to_path = {row.role: self.repo / row.path for row in source_lock.itertuples(index=False)}
        self.expression_path = role_to_path["publication293_expression"]
        self.regulator_path = role_to_path["independent_regulator_universe"]
        self._expression: pd.DataFrame | None = None
        self._regulators: list[str] | None = None
        self.config_dir = self.out / "baseline_config_snapshot"
        self.cache_dir = self.out / "baseline_cache"
        self.cache_dir.mkdir(exist_ok=True)

    def expression(self) -> pd.DataFrame:
        if self._expression is None:
            frame = pd.read_csv(self.expression_path)
            if frame.shape != (2633, 294):
                raise RuntimeError(f"unexpected expression shape: {frame.shape}")
            self._expression = frame.set_index(frame.columns[0])
        return self._expression

    def regulators(self) -> list[str]:
        if self._regulators is None:
            frame = pd.read_csv(self.regulator_path, dtype=str)
            expression_nodes = set(self.expression().index.astype(str))
            expected = int(self.hotfix.get("formal_regulator_count", EXPECTED_FORMAL_REGULATOR_COUNT))
            values, selected, audit = formal_regulator_contract(frame, expression_nodes, expected)
            audit.update({
                "regulator_source_path": str(self.regulator_path),
                "regulator_source_sha256": sha256(self.regulator_path),
                "baseline_hotfix_hash": self.hotfix["hotfix_hash"],
            })
            write_frame(self.cache_dir / "FORMAL_REGULATOR_UNIVERSE_R2_3.csv", selected)
            write_json(self.cache_dir / "FORMAL_REGULATOR_UNIVERSE_R2_3_AUDIT.json", audit)
            self._regulators = values
        return self._regulators

    def run_config(self, method: str) -> dict:
        if method == "Pearson":
            filename = "BASELINE_PEARSON_EXPRESSION_ONLY_DETERMINISTIC.json"
        elif method == "GENIE3":
            filename = f"BASELINE_GENIE3_EXPRESSION_ONLY_seed{self.seed}.json"
        elif method == "GCLink adapted":
            filename = f"BASELINE_GCLINK_ADAPTED_EXPRESSION_ONLY_seed{self.seed}.json"
        elif method == "GRANet adapted":
            filename = f"BASELINE_GRANET_ADAPTED_EXPRESSION_ONLY_seed{self.seed}.json"
        else:
            raise ValueError(method)
        path = self.config_dir / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload.get("effective_method_config", payload)


def load_fold(ctx: Context, design: str, fold: int, dryrun: bool = False) -> dict:
    expression = ctx.expression()
    nodes = expression.index.astype(str).tolist()
    mapping = {node: index for index, node in enumerate(nodes)}
    train_pos = ensure_pair_id(pd.read_csv(ctx.derived / "splits" / f"{design}_fold{fold}_train_positives.csv", dtype=str))
    val_pos = ensure_pair_id(pd.read_csv(ctx.derived / "splits" / f"{design}_fold{fold}_validation_positives.csv", dtype=str))
    train_neg = ensure_pair_id(pd.read_csv(ctx.derived / "negative_pools" / f"{design}_fold{fold}_train_seed{ctx.seed}_negative_edges.csv", dtype=str))
    val_neg = ensure_pair_id(pd.read_csv(ctx.derived / "negative_pools" / f"{design}_fold{fold}_validation_seed{ctx.seed}_negative_edges.csv", dtype=str))
    blind = pd.read_csv(ctx.derived / "metric_membership" / f"{design}_fold{fold}_test_blind_membership.csv", dtype=str)
    if dryrun:
        train_pos, train_neg = train_pos.head(48), train_neg.head(48)
        val_pos, val_neg = val_pos.head(24), val_neg.head(24)
        blind = blind.head(12)
    train = pd.concat([train_pos.assign(label=1), train_neg.assign(label=0)], ignore_index=True)
    validation = pd.concat([val_pos.assign(label=1), val_neg.assign(label=0)], ignore_index=True)
    return {
        "nodes": nodes,
        "mapping": mapping,
        "x": torch.tensor(expression.to_numpy(np.float32), dtype=torch.float32),
        "train_pos": train_pos,
        "train": train,
        "validation": validation,
        "blind": blind,
        "train_edges": edge_tensor(train, mapping),
        "train_labels": torch.tensor(train["label"].to_numpy(np.float32)),
        "validation_edges": edge_tensor(validation, mapping),
        "blind_ab": edge_tensor(blind, mapping, "endpoint_a", "endpoint_b"),
        "blind_ba": edge_tensor(blind, mapping, "endpoint_b", "endpoint_a"),
    }


def train_adjacency(train_pos: pd.DataFrame, mapping: dict[str, int]) -> torch.Tensor:
    n = len(mapping)
    adjacency = torch.zeros((n, n), dtype=torch.float32)
    for source, target in train_pos[["source", "target"]].itertuples(index=False, name=None):
        i, j = mapping[str(source)], mapping[str(target)]
        adjacency[i, j] = 1.0
        adjacency[j, i] = 1.0
    adjacency.fill_diagonal_(1.0)
    return adjacency


def score_pearson(ctx: Context, frame: pd.DataFrame, source: str, target: str) -> np.ndarray:
    expression = ctx.expression()
    return np.asarray([
        absolute_pearson(expression.loc[str(s)].to_numpy(float), expression.loc[str(t)].to_numpy(float))
        for s, t in frame[[source, target]].itertuples(index=False, name=None)
    ])


def genie_registry_path(ctx: Context) -> Path:
    return ctx.cache_dir / f"GENIE3_seed{ctx.seed}_R2_3_{ctx.hotfix['hotfix_hash'][:12]}_registry.joblib"


def fit_genie_registry(ctx: Context, dryrun: bool = False) -> tuple[dict, Path]:
    path = genie_registry_path(ctx)
    if path.is_file() and not dryrun:
        payload = joblib.load(path)
        valid = (
            payload.get("baseline_hotfix_hash") == ctx.hotfix["hotfix_hash"]
            and int(payload.get("formal_regulator_count", -1)) == int(ctx.hotfix["formal_regulator_count"])
            and payload.get("target_self_predictor_excluded") is True
        )
        if not valid:
            raise RuntimeError(f"stale or incompatible GENIE3 registry cache: {path}")
        return payload, path
    config = ctx.run_config("GENIE3")
    expression = ctx.expression()
    regulators = ctx.regulators()
    targets = expression.index.astype(str).tolist()
    if dryrun:
        targets = targets[:8]
    full_x = expression.loc[regulators].to_numpy(float).T
    regulator_index = {regulator: index for index, regulator in enumerate(regulators)}
    n_trees = 16 if dryrun else int(config.get("n_trees", config.get("n_estimators", 1000)))
    max_features = config.get("max_features", "sqrt")
    registry: dict[str, dict[str, float]] = {}
    for index, target in enumerate(targets, start=1):
        predictors = genie_predictors(regulators, target)
        if target in regulator_index:
            keep = np.ones(len(regulators), dtype=bool)
            keep[regulator_index[target]] = False
            x = full_x[:, keep]
        else:
            x = full_x
        y = expression.loc[target].to_numpy(float)
        model = ExtraTreesRegressor(
            n_estimators=n_trees,
            criterion=config.get("criterion", "squared_error"),
            max_features=max_features,
            bootstrap=parse_bool(config.get("bootstrap", False)),
            max_depth=optional_int(config.get("max_depth", None)),
            min_samples_split=int(config.get("min_samples_split", 2)),
            min_samples_leaf=int(config.get("min_samples_leaf", 1)),
            random_state=ctx.seed,
            n_jobs=int(config.get("thread_count", 1)),
        )
        model.fit(x, y)
        if len(predictors) != len(model.feature_importances_):
            raise RuntimeError(f"GENIE3 predictor/importance mismatch for target={target}")
        registry[target] = {
            regulator: float(value)
            for regulator, value in zip(predictors, model.feature_importances_)
        }
        if index % 50 == 0 or index == len(targets):
            print(f"GENIE3 seed={ctx.seed} targets={index}/{len(targets)}", flush=True)
    payload = {
        "seed": ctx.seed,
        "regulators": regulators,
        "target_count": len(targets),
        "n_trees": n_trees,
        "registry": registry,
        "expression_sha256": sha256(ctx.expression_path),
        "regulator_sha256": sha256(ctx.regulator_path),
        "formal_regulator_count": len(regulators),
        "target_self_predictor_excluded": True,
        "predictor_count_nonregulator_target": len(regulators),
        "predictor_count_regulator_target": len(regulators) - 1,
        "baseline_hotfix_hash": ctx.hotfix["hotfix_hash"],
    }
    if not dryrun:
        joblib.dump(payload, path, compress=3)
    return payload, path


def score_genie(payload: dict, frame: pd.DataFrame, source: str, target: str) -> np.ndarray:
    registry = payload["registry"]
    return np.asarray([
        float(registry.get(str(t), {}).get(str(s), 0.0))
        for s, t in frame[[source, target]].itertuples(index=False, name=None)
    ])


def valid_existing(output_dir: Path, method: str, design: str, fold: int, seed: int, hotfix_hash: str) -> dict | None:
    path = output_dir / "job_result.json"
    if not path.is_file():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    required = ["validation_scores.csv", "blind_test_pair_scores.csv"]
    if method in {"GCLink adapted", "GRANet adapted"}:
        required += ["checkpoint.pt", "training_trace.csv"]
    protocol = json.loads((PACKAGE_ROOT / "02_R2_PROTOCOL_REGISTRY.json").read_text(encoding="utf-8"))
    hardening = json.loads((PACKAGE_ROOT / "13_R2_4_FORMAL_HARDENING_REGISTRY.json").read_text(encoding="utf-8"))
    runtime_hotfix = json.loads((PACKAGE_ROOT / "15_R2_4_1_BASELINE_RUNTIME_HOTFIX_REGISTRY.json").read_text(encoding="utf-8"))
    checkpoint_ok = True
    if method in {"GCLink adapted", "GRANet adapted"}:
        checkpoint_ok = (
            result.get("checkpoint_sha256") == sha256(output_dir / "checkpoint.pt")
            and result.get("training_trace_sha256") == sha256(output_dir / "training_trace.csv")
            and float(result.get("checkpoint_reload_max_error", 1.0)) == 0.0
        )
    genie_ok = True
    if method == "GENIE3" and not bool(result.get("dryrun", False)):
        registry_path = PACKAGE_ROOT / "baseline_cache" / f"GENIE3_seed{seed}_R2_3_{hotfix_hash[:12]}_registry.joblib"
        genie_ok = registry_path.is_file() and result.get("genie_registry_sha256") == sha256(registry_path)
    ok = (
        result.get("status") == "PASS"
        and result.get("method") == method
        and result.get("design") == design
        and int(result.get("fold")) == fold
        and int(result.get("seed")) == seed
        and all((output_dir / name).is_file() for name in required)
        and result.get("validation_score_sha256") == sha256(output_dir / "validation_scores.csv")
        and result.get("blind_score_sha256") == sha256(output_dir / "blind_test_pair_scores.csv")
        and result.get("r2_registry_hash") == protocol["r2_registry_hash"]
        and result.get("formal_hardening_hash") == hardening["formal_hardening_hash"]
        and result.get("baseline_runtime_hotfix_hash") == runtime_hotfix["baseline_runtime_hotfix_hash"]
        and int(result.get("test_labels_accessed", 1)) == 0
        and int(result.get("ordered_test_orientation_accessed", 1)) == 0
        and result.get("baseline_hotfix_hash") == hotfix_hash
        and int(result.get("formal_regulator_count", -1)) == EXPECTED_FORMAL_REGULATOR_COUNT
        and checkpoint_ok
        and genie_ok
    )
    return result if ok else None


def run_job(ctx: Context, method: str, design: str, fold: int, output_dir: Path, dryrun: bool = False) -> dict:
    existing = valid_existing(output_dir, method, design, fold, ctx.seed, ctx.hotfix["hotfix_hash"])
    if existing is not None:
        print(f"SKIP_VALID method={method} design={design} fold={fold} seed={ctx.seed}", flush=True)
        return existing
    if output_dir.exists():
        raise RuntimeError(f"existing invalid/incomplete output: {output_dir}")
    output_dir.mkdir(parents=True)
    set_deterministic(ctx.seed)
    data = load_fold(ctx, design, fold, dryrun=dryrun)
    config = ctx.run_config(method)
    start = time.perf_counter()
    train_graph_pairs = {
        pair_key(source, target)
        for source, target in data["train_pos"][["source", "target"]].itertuples(index=False, name=None)
    }
    heldout_pairs = {
        pair_key(source, target)
        for source, target in data["blind"][["endpoint_a", "endpoint_b"]].itertuples(index=False, name=None)
    }
    bidirectional_pairs = {
        pair_key("cg0350", "cg0444"), pair_key("cg1410", "cg1547"), pair_key("cg2115", "cg2831")
    }
    graph_audit_applicable = method in {"GCLink adapted", "GRANet adapted"}
    heldout_graph_overlap = len(train_graph_pairs & heldout_pairs) if graph_audit_applicable else 0
    bidirectional_graph_overlap = len(train_graph_pairs & bidirectional_pairs) if graph_audit_applicable else 0
    if heldout_graph_overlap or bidirectional_graph_overlap:
        raise RuntimeError(
            f"baseline graph exclusion failure method={method} heldout={heldout_graph_overlap} "
            f"bidirectional={bidirectional_graph_overlap}"
        )
    checkpoint_sha = "N/A"
    reload_error = 0.0
    model_parameters = "N/A"
    epochs = 0
    registry_sha = "N/A"
    training_trace_sha = "N/A"

    if method == "Pearson":
        val_scores = score_pearson(ctx, data["validation"], "source", "target")
        blind_ab = score_pearson(ctx, data["blind"], "endpoint_a", "endpoint_b")
        blind_ba = blind_ab.copy()  # absolute Pearson is symmetric
    elif method == "GENIE3":
        payload, registry_path = fit_genie_registry(ctx, dryrun=dryrun)
        val_scores = score_genie(payload, data["validation"], "source", "target")
        blind_ab = score_genie(payload, data["blind"], "endpoint_a", "endpoint_b")
        blind_ba = score_genie(payload, data["blind"], "endpoint_b", "endpoint_a")
        registry_sha = sha256(registry_path) if registry_path.is_file() else "DRYRUN_NOT_SAVED"
    else:
        adjacency = train_adjacency(data["train_pos"], data["mapping"])
        train_edges = data["train_edges"]
        train_labels = data["train_labels"]
        epochs = 2 if dryrun else int(config.get("epochs", 30))
        if method == "GCLink adapted":
            model = build_gclink(data["x"].shape[1])
            optimizer = torch.optim.Adam(model.parameters(), lr=float(config.get("learning_rate", 0.003)))
            losses = []
            for epoch in range(1, epochs + 1):
                loss = train_gclink_epoch(model, data["x"], adjacency, train_edges, train_labels, optimizer)
                losses.append({"epoch": epoch, "train_loss": loss})
                print(f"EPOCH method={method} design={design} fold={fold} seed={ctx.seed} epoch={epoch} loss={loss:.6f}", flush=True)
            val_scores_tensor = score_gclink(model, data["x"], adjacency, data["validation_edges"])
            blind_ab_tensor = score_gclink(model, data["x"], adjacency, data["blind_ab"])
            blind_ba_tensor = score_gclink(model, data["x"], adjacency, data["blind_ba"])
        else:
            model = build_granet(data["x"].shape[1])
            optimizer = torch.optim.Adam(model.parameters(), lr=float(config.get("learning_rate", 0.0004)))
            views = construct_feature_views(data["x"])
            losses = []
            for epoch in range(1, epochs + 1):
                loss = train_granet_epoch(model, views, adjacency, train_edges, train_labels, optimizer)
                losses.append({"epoch": epoch, "train_loss": loss})
                print(f"EPOCH method={method} design={design} fold={fold} seed={ctx.seed} epoch={epoch} loss={loss:.6f}", flush=True)
            val_scores_tensor = score_granet(model, views, adjacency, data["validation_edges"])
            blind_ab_tensor = score_granet(model, views, adjacency, data["blind_ab"])
            blind_ba_tensor = score_granet(model, views, adjacency, data["blind_ba"])
        val_scores = val_scores_tensor.detach().cpu().numpy().astype(float)
        blind_ab = blind_ab_tensor.detach().cpu().numpy().astype(float)
        blind_ba = blind_ba_tensor.detach().cpu().numpy().astype(float)
        checkpoint = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "method": method,
            "design": design,
            "fold": fold,
            "seed": ctx.seed,
            "config": config,
            "adjacency": adjacency,
            "execution_id": EXECUTION_ID,
            "r2_registry_hash": ctx.registry["r2_registry_hash"],
            "formal_hardening_id": FORMAL_HARDENING_ID,
            "formal_hardening_hash": ctx.hardening["formal_hardening_hash"],
            "baseline_runtime_hotfix_id": BASELINE_RUNTIME_HOTFIX_ID,
            "baseline_runtime_hotfix_hash": ctx.runtime_hotfix["baseline_runtime_hotfix_hash"],
            "baseline_hotfix_hash": ctx.hotfix["hotfix_hash"],
        }
        checkpoint_path = output_dir / "checkpoint.pt"
        torch.save(checkpoint, checkpoint_path)
        if method == "GCLink adapted":
            clone = build_gclink(data["x"].shape[1])
        else:
            clone = build_granet(data["x"].shape[1])
        loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        clone.load_state_dict(loaded["model_state"])
        if method == "GCLink adapted":
            clone_score = score_gclink(clone, data["x"], loaded["adjacency"], data["validation_edges"])
        else:
            clone_score = score_granet(clone, construct_feature_views(data["x"]), loaded["adjacency"], data["validation_edges"])
        reload_error = float((val_scores_tensor - clone_score).abs().max())
        checkpoint_sha = sha256(checkpoint_path)
        model_parameters = sum(parameter.numel() for parameter in model.parameters())
        write_rows(output_dir / "training_trace.csv", losses)
        training_trace_sha = sha256(output_dir / "training_trace.csv")

    if not np.isfinite(val_scores).all() or not np.isfinite(blind_ab).all() or not np.isfinite(blind_ba).all():
        raise RuntimeError(f"nonfinite {method} scores")
    labels = data["validation"]["label"].to_numpy(int)
    metrics = edge_metrics(labels, val_scores)
    validation = data["validation"].copy()
    validation["score"] = val_scores
    validation["predicted_label"] = (val_scores >= metrics["edge_threshold"]).astype(int)
    validation["split"] = "validation"
    validation["threshold_operator"] = ">="
    blind = data["blind"].copy()
    blind["edge_score_ab"] = blind_ab
    blind["edge_score_ba"] = blind_ba
    blind["label"] = "BLIND_NOT_ACCESSED"
    blind["ordered_test_orientation"] = "BLIND_NOT_ACCESSED"
    write_frame(output_dir / "validation_scores.csv", validation)
    write_frame(output_dir / "blind_test_pair_scores.csv", blind)
    result = {
        "method": method,
        "design": design,
        "fold": fold,
        "seed": ctx.seed,
        "status": "PASS",
        "dryrun": dryrun,
        "epochs_completed": epochs,
        "selected_epoch": epochs if epochs else "N/A",
        **metrics,
        "direction_accuracy": "N/A",
        "direction_balanced_accuracy": "N/A",
        "regulator_aware_direction_balanced_accuracy": "N/A",
        "regulator_macro_direction_accuracy": "N/A",
        "validation_rows": len(validation),
        "blind_pair_rows": len(blind),
        "blind_edge_metric_members": int(blind["edge_metric_member"].astype(str).str.lower().eq("true").sum()),
        "blind_direction_metric_members": int(blind["direction_metric_member"].astype(str).str.lower().eq("true").sum()),
        "blind_score_schema": ";".join(blind.columns),
        "checkpoint_reload_max_error": reload_error,
        "runtime_seconds": time.perf_counter() - start,
        "peak_rss_bytes": current_rss_bytes(),
        "parameter_count": model_parameters,
        "optimizer_steps": epochs,
        "graph_audit_applicable": graph_audit_applicable,
        "heldout_graph_overlap": heldout_graph_overlap,
        "bidirectional_graph_overlap": bidirectional_graph_overlap,
        "test_labels_accessed": 0,
        "ordered_test_orientation_accessed": 0,
        "checkpoint_sha256": checkpoint_sha,
        "genie_registry_sha256": registry_sha,
        "training_trace_sha256": training_trace_sha,
        "validation_score_sha256": sha256(output_dir / "validation_scores.csv"),
        "blind_score_sha256": sha256(output_dir / "blind_test_pair_scores.csv"),
        "r2_registry_hash": ctx.registry["r2_registry_hash"],
        "baseline_hotfix_hash": ctx.hotfix["hotfix_hash"],
        "formal_regulator_count": int(ctx.hotfix["formal_regulator_count"]),
        "formal_hardening_id": FORMAL_HARDENING_ID,
        "formal_hardening_hash": ctx.hardening["formal_hardening_hash"],
        "baseline_runtime_hotfix_id": BASELINE_RUNTIME_HOTFIX_ID,
        "baseline_runtime_hotfix_hash": ctx.runtime_hotfix["baseline_runtime_hotfix_hash"],
        "checkpoint_policy": config.get("checkpoint_policy", "N/A"),
    }
    write_json(output_dir / "job_result.json", result)
    return result


def summarize(ctx: Context, results: list[dict], phase: str) -> None:
    summary_dir = ctx.out / "summaries"
    summary_dir.mkdir(exist_ok=True)
    write_rows(summary_dir / f"{phase}_JOB_REGISTRY.csv", results)
    metric_rows = []
    for method in sorted({row["method"] for row in results}):
        for design in ("SOURCE", "NODE"):
            current = [row for row in results if row["method"] == method and row["design"] == design]
            if not current:
                continue
            for metric in ("edge_AUPR", "edge_AUROC", "edge_F1", "edge_threshold"):
                values = np.asarray([float(row[metric]) for row in current], dtype=float)
                metric_rows.append({
                    "method": method,
                    "design": design,
                    "seed": ctx.seed,
                    "metric": metric,
                    "mean_across_folds": float(np.mean(values)),
                    "sd_across_folds": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "N_folds": len(values),
                    "evaluation_space": "validation_only",
                })
    write_rows(summary_dir / f"{phase}_VALIDATION_SUMMARY.csv", metric_rows)
    if not any(row["dryrun"] for row in results):
        for method in sorted({row["method"] for row in results}):
            node = [row for row in results if row["method"] == method and row["design"] == "NODE"]
            if len(node) == 5 and sum(int(row["blind_edge_metric_members"]) for row in node) != 709:
                raise RuntimeError(f"NODE baseline membership failure: {method}")
    passed = all(row["status"] == "PASS" and row["test_labels_accessed"] == 0 for row in results)
    write_json(summary_dir / f"{phase}_GATE.json", {
        "gate": "PASS" if passed else "FAIL",
        "phase": phase,
        "seed": ctx.seed,
        "jobs_complete": len(results),
        "methods": sorted({row["method"] for row in results}),
        "test_labels_accessed": 0,
        "ordered_test_orientation_accessed": 0,
    })


def parse_methods(raw: str | None) -> list[str]:
    if raw is None:
        return list(BASELINES)
    methods = [item.strip() for item in raw.split(",") if item.strip()]
    invalid = sorted(set(methods) - set(BASELINES))
    if invalid:
        raise ValueError(f"unauthorized baselines: {invalid}")
    return methods


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, choices=AUTHORIZED_SEEDS)
    parser.add_argument("--methods", default=None)
    parser.add_argument("--method", choices=BASELINES, default=None)
    parser.add_argument("--design", choices=("SOURCE", "NODE"), default=None)
    parser.add_argument("--fold", type=int, choices=range(5), default=None)
    parser.add_argument("--dryrun", action="store_true")
    parser.add_argument("--fit-genie-only", action="store_true")
    args = parser.parse_args()
    ctx = Context(args.seed)
    if args.fit_genie_only:
        fit_genie_registry(ctx, dryrun=args.dryrun)
        print(f"R2_GENIE_REGISTRY_PASS seed={args.seed}")
        return 0
    methods = [args.method] if args.method else parse_methods(args.methods)
    designs = [args.design] if args.design else ["SOURCE", "NODE"]
    folds = [args.fold] if args.fold is not None else list(range(5))
    if args.dryrun and (args.design is None or args.fold is None):
        raise ValueError("dryrun requires explicit --design and --fold")
    phase = (
        f"dryrun_baselines_seed{args.seed}_{designs[0]}_fold{folds[0]}"
        if args.dryrun else f"formal_baselines_seed{args.seed}"
    )
    root = ctx.out / "jobs" / phase
    results = []
    for method in methods:
        for design in designs:
            for fold in folds:
                output = root / method.replace(" ", "_") / f"{design}_fold{fold}_seed{args.seed}"
                print(f"START method={method} design={design} fold={fold} seed={args.seed}", flush=True)
                result = run_job(ctx, method, design, fold, output, dryrun=args.dryrun)
                results.append(result)
                print(f"COMPLETE method={method} design={design} fold={fold} seed={args.seed} AUPR={result['edge_AUPR']:.6f}", flush=True)
    summarize(ctx, results, phase)
    print(f"R2_BASELINE_GATE_PASS phase={phase} jobs={len(results)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
