from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import itertools
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    import networkx as nx
    import pyarrow as pa
    import pyarrow.parquet as pq
except Exception as exc:
    raise RuntimeError(
        "networkx and pyarrow are required. Use the same Anaconda environment "
        "used for P20 and the successful P21 pilot."
    ) from exc


PROJECT = Path(r"E:\codex_work\P1_AD_FlowSAGE")
P20 = PROJECT / r"PLOS_submission_workspace\20_teacher_two_round_major_revision_20260731"
P21 = PROJECT / r"PLOS_submission_workspace\21_stable_grn_assembly_and_lowph_network_contribution_20260801"
LOCAL_DIR = P21 / "01_source_inventory"
BASE_SCRIPT = LOCAL_DIR / "P21_G1_G2_DEEP_AUDIT_AND_PERMUTED_PILOT.py"
EXPECTED_BASE_SCRIPT_SHA256 = "bdc43fc0515547fc77d37a722987d6b7d895902fa51f6c7f28be2ccd8f7302ee"

OLD_ALL = (
    PROJECT
    / r"PLOS_submission_workspace\00_method_route_governance\current"
    / "current_all_candidate_inference_20260725"
)
CANDIDATE_UNIVERSE = OLD_ALL / "01_CURRENT_CANDIDATE_UNIVERSE.csv"
FULL_SEED_ENSEMBLE = OLD_ALL / "05_MAIN_SEED_DESIGN_ENSEMBLE.parquet"
BASE_SEED_ENSEMBLE = OLD_ALL / "05_NO_LOWPH_SEED_DESIGN_ENSEMBLE.parquet"

G1_GATE = P21 / r"02_provenance\P21_G1_DEEP_AUDIT\P21_G1_GATE.json"
RAW_ROOT = P21 / r"03_permuted_all_candidate\raw"
G2_DIR = P21 / "03_permuted_all_candidate"
GROUP_DIR = P21 / r"04_matched_k_recurrence\seed_design_groups"
CROSS_DIR = P21 / r"04_matched_k_recurrence\five_seed_design"
CONSENSUS_DIR = P21 / r"04_matched_k_recurrence\method_consensus"
SCALE_DIR = P21 / "05_network_scale_selection"
HANDOFF = P21 / "11_handoff"
MASTER_LOG = HANDOFF / "P21_G2_FULL_GRID_MASTER.log"
WEB_ZIP = HANDOFF / "P21_G2_G3_PERMUTED_FULL_GRID_AND_MATCHED_K_FOR_WEB.zip"

METHOD = "P20_PERMUTED_LOWPH435"
METHODS = {
    "FULL435": {
        "public": "AD-FlowSAGE Full435",
        "canonical": "AD_FLOWSAGE_FULL",
        "seed_file": FULL_SEED_ENSEMBLE,
    },
    "BASE412": {
        "public": "AD-FlowSAGE Base412",
        "canonical": "AD_FLOWSAGE_NO_LOWPH",
        "seed_file": BASE_SEED_ENSEMBLE,
    },
    "PERMUTED435": {
        "public": "AD-FlowSAGE PermutedLowPH435",
        "canonical": "AD_FLOWSAGE_PERMUTED_LOWPH435",
        "seed_file": P21 / r"03_permuted_all_candidate\P21_PERMUTED_SEED_DESIGN_ENSEMBLE.parquet",
    },
}
SEEDS = (2024, 2025, 2026, 2027, 2028)
DESIGNS = ("SOURCE", "NODE")
FOLDS = tuple(range(5))
KS = (2000, 5000, 10000, 15000, 20000)
# Top-1000 recurrence is retained only to reconstruct the frozen Core37.
# It is not part of the new matched-K scale-selection grid.
RECURRENCE_KS = (1000,) + KS
CANDIDATE_ROWS = 418_488
CHUNK_SIZE = 8192
# Validation exports and model outputs are float32. A one-ULP difference
# near probability 1.0 equals np.finfo(np.float32).eps.
FLOAT32_REPRO_ATOL = float(2 * np.finfo(np.float32).eps)
EXPECTED_CANDIDATE_SHA256 = "83d178407ca861e23fa7a31e5ecc72f7e1e5761b687d82a7696ed6ad0a14eca2"
EXPECTED_FULL_SEED_SHA256 = "e549fe7195f012d0d287402f16bd94391e94cdf8532d05355aa99adf6d97c284"
EXPECTED_BASE_SEED_SHA256 = "9c61a924e8030d59f21e0e83d7df4b86dd77cf19cb8fb3b59f623ef11fc262c0"

EXPECTED_STRICT_GOLD_SHA256 = "1250295c1258079997f815a394d64175367c3a599ae47c8cf43ce3b48e0eca13"
STRICT_GOLD_CANDIDATES = (
    PROJECT
    / r"PLOS_submission_workspace\00_method_route_governance\sealed_test"
    / "30_STRICT_FORMAL_GOLD_V5.csv",
    PROJECT
    / r"PLOS_submission_workspace\12r1g_publication_aligned_expression_and_regulator_final_freeze"
    / "30_STRICT_FORMAL_GOLD_V5.csv",
    PROJECT
    / r"PLOS_submission_workspace\12r1h_zenodo_expression_304set_and_canonical_data_final_freeze"
    / "strict_formal_gold_v6_LOCKED.csv",
)
P20_SPLITS = (
    P20
    / r"02_source_snapshot\canonical_runtime\derived_protocol\splits"
)


def sha256(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temp, path)


def write_csv(path: Path, rows: list[dict] | pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    temp = path.with_suffix(path.suffix + ".partial")
    frame.to_csv(temp, index=False, float_format="%.10g")
    os.replace(temp, path)


def ranked(score: np.ndarray, candidate_id: np.ndarray) -> np.ndarray:
    order = np.lexsort(
        (candidate_id, -np.nan_to_num(score, nan=-np.inf))
    )
    ranks = np.empty(len(score), dtype=np.int32)
    ranks[order] = np.arange(1, len(score) + 1, dtype=np.int32)
    return ranks


def safe_cv(sd: np.ndarray, mean: np.ndarray) -> np.ndarray:
    output = np.full_like(sd, np.nan, dtype=np.float64)
    np.divide(sd, np.abs(mean), out=output, where=np.abs(mean) > 1e-12)
    return output


def load_base():
    if not BASE_SCRIPT.is_file():
        raise FileNotFoundError(
            f"Required synchronized pilot script not found: {BASE_SCRIPT}"
        )
    observed = sha256(BASE_SCRIPT)
    if observed != EXPECTED_BASE_SCRIPT_SHA256:
        raise RuntimeError(
            "P21 pilot-script hash mismatch.\n"
            f"expected={EXPECTED_BASE_SCRIPT_SHA256}\n"
            f"observed={observed}\n"
            "Replace it with the approved v1.2 file; do not edit hashes."
        )
    spec = importlib.util.spec_from_file_location("p21_g1g2_base", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import: {BASE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def job_dir(seed: int, design: str, fold: int) -> Path:
    return RAW_ROOT / f"seed{seed}" / f"{design}_fold{fold}"


def job_paths(seed: int, design: str, fold: int) -> dict[str, Path]:
    directory = job_dir(seed, design, fold)
    return {
        "directory": directory,
        "scores": directory / "all_candidate_scores.parquet",
        "top20000": directory / "top20000_scores.csv.gz",
        "chunks": directory / "chunk_hashes.csv",
        "receipt": directory / "job_receipt.json",
    }


def validate_existing_job(
    seed: int, design: str, fold: int, *, deep_ids: bool = False
) -> bool:
    paths = job_paths(seed, design, fold)
    present = [path.exists() for key, path in paths.items() if key != "directory"]
    if not any(present):
        return False
    if not all(present):
        raise RuntimeError(
            "Existing inference job is incomplete. Do not delete it. "
            f"Quarantine and report: {paths['directory']}"
        )
    receipt = json.loads(paths["receipt"].read_text(encoding="utf-8"))
    required = {
        "status": "PASS",
        "method": METHOD,
        "seed": seed,
        "design": design,
        "fold": fold,
        "candidate_rows": CANDIDATE_ROWS,
        "candidate_universe_sha256": EXPECTED_CANDIDATE_SHA256,
        "training_performed": False,
        "optimizer_steps": 0,
        "test_labels_accessed": 0,
        "ordered_test_orientation_accessed": 0,
    }
    for key, expected in required.items():
        if receipt.get(key) != expected:
            raise RuntimeError(
                f"Invalid existing receipt {paths['receipt']}: "
                f"{key}={receipt.get(key)!r}, expected={expected!r}"
            )
    if receipt.get("score_sha256") != sha256(paths["scores"]):
        raise RuntimeError(f"Score hash mismatch: {paths['scores']}")
    if receipt.get("top20000_sha256") != sha256(paths["top20000"]):
        raise RuntimeError(f"Top-20000 hash mismatch: {paths['top20000']}")
    if receipt.get("chunk_registry_sha256") != sha256(paths["chunks"]):
        raise RuntimeError(f"Chunk-registry hash mismatch: {paths['chunks']}")
    metadata = pq.read_metadata(paths["scores"])
    if metadata.num_rows != CANDIDATE_ROWS:
        raise RuntimeError(f"Row-count mismatch: {paths['scores']}")
    if deep_ids:
        expected_ids = pd.read_csv(
            CANDIDATE_UNIVERSE,
            usecols=["candidate_id"],
            dtype=str,
        )["candidate_id"].to_numpy()
        observed_ids = (
            pq.read_table(paths["scores"], columns=["candidate_id"])
            .column(0)
            .to_numpy()
        )
        if not np.array_equal(expected_ids, observed_ids):
            raise RuntimeError(f"Candidate-order mismatch: {paths['scores']}")
    return True


def run_job(seed: int, design: str, fold: int) -> None:
    if validate_existing_job(seed, design, fold):
        print(
            f"SKIP_VALID seed={seed} design={design} fold={fold}",
            flush=True,
        )
        return

    base = load_base()
    paths = job_paths(seed, design, fold)
    paths["directory"].mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    runner = base.load_runner()
    ctx = runner.Context(seed)
    data = runner.load_fold(ctx, METHOD, design, fold, dryrun=False)
    checkpoint_path = base.checkpoint_path(seed, design, fold)
    result_path = base.checkpoint_dir(seed, design, fold) / "job_result.json"
    validation_path = (
        base.checkpoint_dir(seed, design, fold) / "validation_scores.csv"
    )
    direction_path = (
        base.checkpoint_dir(seed, design, fold)
        / "validation_direction_scores.csv"
    )

    checkpoint_hash_before = base.sha256(checkpoint_path)
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    formal_result = json.loads(result_path.read_text(encoding="utf-8"))
    if checkpoint_hash_before != formal_result["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint differs from formal job result")

    model = ctx.model(METHOD)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    model_state_before = base.model_state_hash(model.state_dict())
    graph = checkpoint["graph"].detach().cpu().clone()

    with torch.inference_mode():
        validation_output = model(
            data.x,
            data.val_edge_edges,
            data.train_positive_edges,
            data.augmentation_edges,
            persistent_graph_edges=graph,
        )
        direction_output = model(
            data.x,
            data.val_dir_edges,
            data.train_positive_edges,
            data.augmentation_edges,
            persistent_graph_edges=graph,
        )

    validation = pd.read_csv(validation_path)
    direction = pd.read_csv(direction_path)
    validation_error = float(
        np.max(
            np.abs(
                validation["score"].to_numpy(float)
                - validation_output["p1"].cpu().numpy().astype(float)
            )
        )
    )
    direction_error = float(
        np.max(
            np.abs(
                direction["Pdir_ab"].to_numpy(float)
                - direction_output["Pdir"].cpu().numpy().astype(float)
            )
        )
    )
    if (
        validation_error > FLOAT32_REPRO_ATOL
        or direction_error > FLOAT32_REPRO_ATOL
    ):
        raise RuntimeError(
            "Formal validation reproduction failed: "
            f"edge={validation_error}, direction={direction_error}"
        )

    candidates = pd.read_csv(
        CANDIDATE_UNIVERSE,
        usecols=["candidate_id", "source", "target"],
        dtype=str,
    )
    mapping = {node: index for index, node in enumerate(data.nodes)}
    source_index = candidates["source"].map(mapping)
    target_index = candidates["target"].map(mapping)
    if source_index.isna().any() or target_index.isna().any():
        raise RuntimeError("Candidate node missing from feature mapping")
    source_index = source_index.to_numpy(np.int64)
    target_index = target_index.to_numpy(np.int64)

    feature = ctx.feature(METHOD)
    feature_hash = base.sha256_frame(feature)
    permutation_hash = formal_result["permutation_sha256"]
    h0, h1 = base.prepare_h1(model, data.x, graph)

    partial = paths["scores"].with_suffix(".parquet.partial")
    writer = None
    chunk_rows: list[dict] = []
    try:
        for chunk_id, start_row in enumerate(
            range(0, len(candidates), CHUNK_SIZE)
        ):
            stop_row = min(start_row + CHUNK_SIZE, len(candidates))
            edge_array = np.column_stack(
                [
                    source_index[start_row:stop_row],
                    target_index[start_row:stop_row],
                ]
            )
            edges = torch.from_numpy(edge_array)
            numeric = base.score_chunk(model, h0, h1, edges)
            if not all(np.isfinite(values).all() for values in numeric.values()):
                raise RuntimeError(f"Non-finite score in chunk {chunk_id}")

            batch = pd.DataFrame(
                {
                    "method_public": "AD-FlowSAGE Permuted-LowPH435",
                    "method_canonical": "AD_FLOWSAGE_PERMUTED_LOWPH435",
                    "method_legacy": METHOD,
                    "design": design,
                    "fold": fold,
                    "seed": seed,
                    "candidate_id": candidates["candidate_id"]
                    .iloc[start_row:stop_row]
                    .to_numpy(),
                    "source": candidates["source"]
                    .iloc[start_row:stop_row]
                    .to_numpy(),
                    "target": candidates["target"]
                    .iloc[start_row:stop_row]
                    .to_numpy(),
                    **numeric,
                    "candidate_universe_hash": EXPECTED_CANDIDATE_SHA256,
                    "checkpoint_sha256": checkpoint_hash_before,
                    "input_sha256": feature_hash,
                    "permutation_sha256": permutation_hash,
                    "protocol_hash": formal_result["r2_registry_hash"],
                    "persistent_graph_hash": base.graph_hash(graph),
                }
            )
            table = pa.Table.from_pandas(batch, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(
                    partial,
                    table.schema,
                    compression="zstd",
                    use_dictionary=True,
                )
            writer.write_table(table, row_group_size=len(batch))

            digest = hashlib.sha256()
            for candidate in batch["candidate_id"]:
                digest.update(candidate.encode("ascii"))
            for key in numeric:
                digest.update(numeric[key].tobytes())
            chunk_rows.append(
                {
                    "chunk_id": chunk_id,
                    "start_row": start_row,
                    "stop_row_exclusive": stop_row,
                    "row_count": stop_row - start_row,
                    "chunk_sha256": digest.hexdigest(),
                }
            )
    finally:
        if writer is not None:
            writer.close()

    os.replace(partial, paths["scores"])
    write_csv(paths["chunks"], chunk_rows)

    metadata = pq.read_metadata(paths["scores"])
    if metadata.num_rows != CANDIDATE_ROWS:
        raise RuntimeError("All-candidate row count mismatch")

    scored = pd.read_parquet(
        paths["scores"],
        columns=[
            "candidate_id",
            "source",
            "target",
            "p1",
            "Pdir_source_target",
            "W_source_target",
        ],
    )
    top = scored.sort_values(
        ["W_source_target", "candidate_id"],
        ascending=[False, True],
        kind="mergesort",
    ).head(20_000)
    top.insert(0, "rank", np.arange(1, len(top) + 1))
    top.to_csv(
        paths["top20000"],
        index=False,
        compression="gzip",
        float_format="%.9g",
    )

    identity_error = float(
        np.max(
            np.abs(
                scored["W_source_target"].to_numpy(float)
                - scored["p1"].to_numpy(float)
                * scored["Pdir_source_target"].to_numpy(float)
            )
        )
    )
    checkpoint_hash_after = base.sha256(checkpoint_path)
    model_state_after = base.model_state_hash(model.state_dict())
    passed = (
        metadata.num_rows == CANDIDATE_ROWS
        and checkpoint_hash_before == checkpoint_hash_after
        and model_state_before == model_state_after
        and identity_error <= FLOAT32_REPRO_ATOL
        and validation_error <= FLOAT32_REPRO_ATOL
        and direction_error <= FLOAT32_REPRO_ATOL
        and model.optimizer_steps == 0
        and model.models_trained is False
    )
    receipt = {
        "gate": "P21_G2_PERMUTED_ALL_CANDIDATE_JOB",
        "method": METHOD,
        "design": design,
        "fold": fold,
        "seed": seed,
        "status": "PASS" if passed else "FAIL",
        "candidate_rows": metadata.num_rows,
        "candidate_universe_sha256": base.sha256(CANDIDATE_UNIVERSE),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256_before": checkpoint_hash_before,
        "checkpoint_sha256_after": checkpoint_hash_after,
        "checkpoint_state_modified": checkpoint_hash_before
        != checkpoint_hash_after,
        "model_state_sha256_before": model_state_before,
        "model_state_sha256_after": model_state_after,
        "model_state_modified": model_state_before != model_state_after,
        "actual_feature_table_sha256": feature_hash,
        "permutation_sha256": permutation_hash,
        "persistent_graph_sha256": base.graph_hash(graph),
        "validation_edge_max_abs_error": validation_error,
        "validation_direction_max_abs_error": direction_error,
        "directed_score_identity_max_abs_error": identity_error,
        "float32_reproduction_atol": FLOAT32_REPRO_ATOL,
        "score_path": str(paths["scores"]),
        "score_sha256": base.sha256(paths["scores"]),
        "top20000_sha256": base.sha256(paths["top20000"]),
        "chunk_registry_sha256": base.sha256(paths["chunks"]),
        "training_performed": False,
        "optimizer_created": False,
        "optimizer_steps": model.optimizer_steps,
        "test_labels_accessed": 0,
        "ordered_test_orientation_accessed": 0,
        "runtime_seconds": time.perf_counter() - started,
    }
    base.write_json(paths["receipt"], receipt)
    if not passed:
        raise RuntimeError(f"Job receipt gate failed: {receipt}")
    print(
        f"PASS seed={seed} design={design} fold={fold} "
        f"runtime={receipt['runtime_seconds']:.2f}s",
        flush=True,
    )


def collect_job_registry() -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        for design in DESIGNS:
            for fold in FOLDS:
                paths = job_paths(seed, design, fold)
                row = {
                    "method": METHOD,
                    "seed": seed,
                    "design": design,
                    "fold": fold,
                    "score_path": str(paths["scores"]),
                    "receipt_path": str(paths["receipt"]),
                    "status": "MISSING",
                }
                try:
                    valid = validate_existing_job(
                        seed, design, fold, deep_ids=False
                    )
                    if valid:
                        receipt = json.loads(
                            paths["receipt"].read_text(encoding="utf-8")
                        )
                        row.update(
                            {
                                "status": "PASS",
                                "score_sha256": receipt["score_sha256"],
                                "checkpoint_sha256": receipt[
                                    "checkpoint_sha256_before"
                                ],
                                "permutation_sha256": receipt[
                                    "permutation_sha256"
                                ],
                                "runtime_seconds": receipt["runtime_seconds"],
                                "candidate_rows": receipt["candidate_rows"],
                                "validation_edge_max_abs_error": receipt[
                                    "validation_edge_max_abs_error"
                                ],
                                "validation_direction_max_abs_error": receipt[
                                    "validation_direction_max_abs_error"
                                ],
                                "directed_score_identity_max_abs_error": receipt[
                                    "directed_score_identity_max_abs_error"
                                ],
                            }
                        )
                except Exception as exc:
                    row["status"] = "INVALID"
                    row["reason"] = str(exc)
                rows.append(row)
    frame = pd.DataFrame(rows)
    write_csv(G2_DIR / "P21_G2_PERMUTED_JOB_REGISTRY.csv", frame)
    return frame


def run_all() -> None:
    if not G1_GATE.is_file():
        raise RuntimeError("P21-G1 gate is missing")
    g1 = json.loads(G1_GATE.read_text(encoding="utf-8"))
    if g1.get("status") != "PASS":
        raise RuntimeError("P21-G1 is not PASS")
    load_base()

    HANDOFF.mkdir(parents=True, exist_ok=True)
    with MASTER_LOG.open("a", encoding="utf-8") as log:
        for seed in SEEDS:
            for design in DESIGNS:
                for fold in FOLDS:
                    if validate_existing_job(seed, design, fold):
                        message = (
                            f"SKIP_VALID seed={seed} design={design} fold={fold}"
                        )
                        print(message, flush=True)
                        log.write(message + "\n")
                        log.flush()
                        continue
                    command = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "job",
                        "--seed",
                        str(seed),
                        "--design",
                        design,
                        "--fold",
                        str(fold),
                    ]
                    start_message = (
                        f"START seed={seed} design={design} fold={fold}"
                    )
                    print(start_message, flush=True)
                    log.write("\n" + start_message + "\n")
                    log.write("COMMAND=" + " ".join(command) + "\n")
                    log.flush()
                    completed = subprocess.run(
                        command,
                        cwd=PROJECT,
                        text=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                    print(completed.stdout, end="", flush=True)
                    log.write(completed.stdout)
                    log.flush()
                    if completed.returncode != 0:
                        collect_job_registry()
                        raise RuntimeError(
                            f"Permuted inference failed: "
                            f"seed={seed}, design={design}, fold={fold}"
                        )

    registry = collect_job_registry()
    if len(registry) != 50 or not registry["status"].eq("PASS").all():
        raise RuntimeError("Permuted all-candidate grid is incomplete")
    if registry["score_sha256"].nunique() != 50:
        raise RuntimeError("Permuted score hashes are not 50/50 unique")
    if registry["checkpoint_sha256"].nunique() != 50:
        raise RuntimeError("Checkpoint hashes are not 50/50 unique")

    gate = {
        "gate": "P21_G2_PERMUTED_ALL_CANDIDATE_GRID",
        "status": "PASS",
        "jobs": 50,
        "unique_job_identities": 50,
        "candidate_rows_per_job": CANDIDATE_ROWS,
        "unique_score_sha256": int(registry["score_sha256"].nunique()),
        "unique_checkpoint_sha256": int(
            registry["checkpoint_sha256"].nunique()
        ),
        "permutation_seed_hashes": int(
            registry.groupby("seed")["permutation_sha256"].nunique().eq(1).sum()
        ),
        "max_validation_edge_error": float(
            registry["validation_edge_max_abs_error"].max()
        ),
        "max_validation_direction_error": float(
            registry["validation_direction_max_abs_error"].max()
        ),
        "float32_reproduction_atol": FLOAT32_REPRO_ATOL,
        "max_directed_score_identity_error": float(
            registry["directed_score_identity_max_abs_error"].max()
        ),
        "training_performed": False,
        "test_labels_accessed": 0,
        "ordered_test_orientation_accessed": 0,
    }
    write_json(G2_DIR / "P21_G2_GATE.json", gate)
    print(json.dumps(gate, indent=2))


def validate_raw_grid() -> None:
    registry = collect_job_registry()
    if len(registry) != 50 or not registry["status"].eq("PASS").all():
        raise RuntimeError("P21-G2 registry is not 50/50 PASS")
    expected_ids = pd.read_csv(
        CANDIDATE_UNIVERSE,
        usecols=["candidate_id"],
        dtype=str,
    )["candidate_id"].to_numpy()
    for seed in SEEDS:
        for design in DESIGNS:
            for fold in FOLDS:
                paths = job_paths(seed, design, fold)
                metadata = pq.read_metadata(paths["scores"])
                if metadata.num_rows != CANDIDATE_ROWS:
                    raise RuntimeError(f"Raw row-count failure: {paths['scores']}")
                observed_ids = (
                    pq.read_table(paths["scores"], columns=["candidate_id"])
                    .column(0)
                    .to_numpy()
                )
                if not np.array_equal(observed_ids, expected_ids):
                    raise RuntimeError(
                        f"Raw candidate-order failure: {paths['scores']}"
                    )


def permuted_group_path(seed: int, design: str) -> Path:
    return GROUP_DIR / f"PERMUTED435_{design}_seed{seed}.parquet"


def aggregate_permuted_folds(seed: int, design: str) -> Path:
    output = permuted_group_path(seed, design)
    if output.is_file() and pq.read_metadata(output).num_rows == CANDIDATE_ROWS:
        return output

    candidate = pd.read_csv(
        CANDIDATE_UNIVERSE,
        usecols=["candidate_id", "source", "target"],
        dtype=str,
    )
    ids = candidate["candidate_id"].to_numpy()
    p1_values = []
    pdir_values = []
    w_values = []
    fold_ranks = []
    checkpoint_hashes = []
    graph_hashes = []
    for fold in FOLDS:
        table = pq.read_table(
            job_paths(seed, design, fold)["scores"],
            columns=[
                "p1",
                "Pdir_source_target",
                "W_source_target",
                "checkpoint_sha256",
                "persistent_graph_hash",
            ],
        ).to_pandas()
        p1_values.append(table["p1"].to_numpy(np.float64))
        pdir_values.append(
            table["Pdir_source_target"].to_numpy(np.float64)
        )
        w_fold = table["W_source_target"].to_numpy(np.float64)
        w_values.append(w_fold)
        fold_ranks.append(ranked(w_fold, ids))
        checkpoint_hashes.append(str(table["checkpoint_sha256"].iloc[0]))
        graph_hashes.append(str(table["persistent_graph_hash"].iloc[0]))

    p1 = np.stack(p1_values)
    pdir = np.stack(pdir_values)
    w = np.stack(w_values)
    fold_rank = np.stack(fold_ranks)

    result = candidate.copy()
    result.insert(0, "method_canonical", METHODS["PERMUTED435"]["canonical"])
    result.insert(1, "method_public", METHODS["PERMUTED435"]["public"])
    result.insert(2, "design", design)
    result.insert(3, "seed", seed)
    result["mean_p1"] = p1.mean(axis=0)
    result["sd_p1"] = p1.std(axis=0, ddof=1)
    result["mean_Pdir"] = pdir.mean(axis=0)
    result["sd_Pdir"] = pdir.std(axis=0, ddof=1)
    result["mean_W"] = w.mean(axis=0)
    result["sd_W"] = w.std(axis=0, ddof=1)
    result["CV_W"] = safe_cv(
        result["sd_W"].to_numpy(), result["mean_W"].to_numpy()
    )
    result["seed_rank"] = ranked(result["mean_W"].to_numpy(), ids)
    result["direction_source_support_fold_frequency"] = (
        (pdir > 0.5).sum(axis=0).astype(np.int8)
    )
    result["fold_checkpoint_sha256s"] = "|".join(checkpoint_hashes)
    result["fold_persistent_graph_hashes"] = "|".join(graph_hashes)
    result["candidate_universe_hash"] = EXPECTED_CANDIDATE_SHA256
    result["training_performed"] = False
    result["annotation_joined"] = False

    GROUP_DIR.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".parquet.partial")
    pq.write_table(
        pa.Table.from_pandas(result, preserve_index=False),
        temp,
        compression="zstd",
        compression_level=7,
    )
    os.replace(temp, output)
    return output


def combine_permuted_seed_ensemble() -> None:
    output = METHODS["PERMUTED435"]["seed_file"]
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file() and pq.read_metadata(output).num_rows == 10 * CANDIDATE_ROWS:
        return
    temp = output.with_suffix(".parquet.partial")
    writer = None
    try:
        for design in DESIGNS:
            for seed in SEEDS:
                table = pq.read_table(
                    aggregate_permuted_folds(seed, design)
                )
                if writer is None:
                    writer = pq.ParquetWriter(
                        temp,
                        table.schema,
                        compression="zstd",
                        compression_level=7,
                    )
                writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    if pq.read_metadata(temp).num_rows != 10 * CANDIDATE_ROWS:
        raise RuntimeError("Permuted seed-ensemble row count failure")
    os.replace(temp, output)


def load_seed_group(
    method: str, design: str, seed: int
) -> pd.DataFrame:
    columns = [
        "candidate_id",
        "source",
        "target",
        "mean_p1",
        "mean_Pdir",
        "mean_W",
        "seed_rank",
    ]
    if method == "PERMUTED435":
        return pq.read_table(
            permuted_group_path(seed, design),
            columns=columns,
        ).to_pandas()
    table = pq.read_table(
        METHODS[method]["seed_file"],
        columns=columns + ["design", "seed"],
        filters=[("design", "=", design), ("seed", "=", seed)],
    ).to_pandas()
    if len(table) != CANDIDATE_ROWS:
        raise RuntimeError(
            f"Existing seed group filter failed: {method}, {design}, {seed}, "
            f"rows={len(table)}"
        )
    return table[columns]


def five_seed_path(method: str, design: str) -> Path:
    return CROSS_DIR / f"{method}_{design}_five_seed.parquet"


def aggregate_five_seed(
    method: str, design: str
) -> tuple[pd.DataFrame, np.ndarray]:
    output = five_seed_path(method, design)
    groups = [
        load_seed_group(method, design, seed) for seed in SEEDS
    ]
    candidate = groups[0][["candidate_id", "source", "target"]].copy()
    ids = candidate["candidate_id"].to_numpy()
    for group in groups[1:]:
        if not np.array_equal(group["candidate_id"].to_numpy(), ids):
            raise RuntimeError(f"Seed candidate-order mismatch: {method}/{design}")

    p1 = np.stack(
        [group["mean_p1"].to_numpy(np.float64) for group in groups]
    )
    pdir = np.stack(
        [group["mean_Pdir"].to_numpy(np.float64) for group in groups]
    )
    w = np.stack(
        [group["mean_W"].to_numpy(np.float64) for group in groups]
    )
    seed_ranks = np.stack(
        [group["seed_rank"].to_numpy(np.int32) for group in groups]
    )

    result = candidate.copy()
    result.insert(0, "method", method)
    result.insert(1, "method_canonical", METHODS[method]["canonical"])
    result.insert(2, "design", design)
    result["ensemble_p1"] = p1.mean(axis=0)
    result["ensemble_p1_SD"] = p1.std(axis=0, ddof=1)
    result["ensemble_Pdir"] = pdir.mean(axis=0)
    result["ensemble_Pdir_SD"] = pdir.std(axis=0, ddof=1)
    result["ensemble_W"] = w.mean(axis=0)
    result["ensemble_W_SD"] = w.std(axis=0, ddof=1)
    result["ensemble_W_CV"] = safe_cv(
        result["ensemble_W_SD"].to_numpy(),
        result["ensemble_W"].to_numpy(),
    )
    result["mean_seed_rank"] = seed_ranks.mean(axis=0)
    result["median_seed_rank"] = np.median(seed_ranks, axis=0)
    result["rank_SD"] = seed_ranks.std(axis=0, ddof=1)
    result["ensemble_rank"] = ranked(result["ensemble_W"].to_numpy(), ids)
    result["direction_source_support_seed_frequency"] = (
        (pdir > 0.5).sum(axis=0).astype(np.int8)
    )
    for k in RECURRENCE_KS:
        result[f"seed_top{k}_frequency"] = (
            (seed_ranks <= k).sum(axis=0).astype(np.int8)
        )
    result["NSeeds"] = 5
    result["NFoldsPerSeed"] = 5
    result["annotation_joined"] = False

    CROSS_DIR.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".parquet.partial")
    pq.write_table(
        pa.Table.from_pandas(result, preserve_index=False),
        temp,
        compression="zstd",
        compression_level=7,
    )
    os.replace(temp, output)
    return result, seed_ranks


def pairwise_seed_jaccard(
    method: str,
    design: str,
    ids: np.ndarray,
    seed_ranks: np.ndarray,
) -> list[dict]:
    rows = []
    for k in KS:
        sets = [
            set(ids[seed_ranks[index] <= k]) for index in range(5)
        ]
        values = []
        for left, right in itertools.combinations(range(5), 2):
            union = sets[left] | sets[right]
            jaccard = len(sets[left] & sets[right]) / len(union)
            values.append(jaccard)
            rows.append(
                {
                    "method": method,
                    "design": design,
                    "K": k,
                    "seed_a": SEEDS[left],
                    "seed_b": SEEDS[right],
                    "jaccard": jaccard,
                }
            )
        rows.append(
            {
                "method": method,
                "design": design,
                "K": k,
                "seed_a": "SUMMARY",
                "seed_b": "SUMMARY",
                "jaccard": float(np.mean(values)),
                "jaccard_min": float(np.min(values)),
                "jaccard_max": float(np.max(values)),
                "jaccard_sample_SD": float(np.std(values, ddof=1)),
            }
        )
    return rows


def consensus_path(method: str) -> Path:
    return CONSENSUS_DIR / f"{method}_CONSENSUS.parquet"


def combine_designs(
    method: str,
    source: pd.DataFrame,
    node: pd.DataFrame,
) -> pd.DataFrame:
    merged = source.merge(
        node,
        on=["candidate_id", "source", "target"],
        suffixes=("_SOURCE", "_NODE"),
        validate="one_to_one",
    )
    n = len(merged)
    merged["SOURCE_percentile_rank"] = (
        merged["ensemble_rank_SOURCE"] - 1
    ) / (n - 1)
    merged["NODE_percentile_rank"] = (
        merged["ensemble_rank_NODE"] - 1
    ) / (n - 1)
    merged["consensus_score"] = (
        merged["SOURCE_percentile_rank"]
        + merged["NODE_percentile_rank"]
    ) / 2
    merged["mean_design_W"] = (
        merged["ensemble_W_SOURCE"] + merged["ensemble_W_NODE"]
    ) / 2
    order = np.lexsort(
        (
            merged["candidate_id"].to_numpy(),
            -merged["mean_design_W"].to_numpy(),
            merged["consensus_score"].to_numpy(),
        )
    )
    consensus_rank = np.empty(n, dtype=np.int32)
    consensus_rank[order] = np.arange(1, n + 1, dtype=np.int32)
    merged["consensus_rank"] = consensus_rank
    merged["cross_design_orientation_same_side"] = (
        (merged["ensemble_Pdir_SOURCE"] > 0.5)
        == (merged["ensemble_Pdir_NODE"] > 0.5)
    )
    merged["cross_design_both_support_source"] = (
        (merged["ensemble_Pdir_SOURCE"] > 0.5)
        & (merged["ensemble_Pdir_NODE"] > 0.5)
    )
    for k in KS:
        merged[f"matched_recurrence_min_K{k}"] = np.minimum(
            merged[f"seed_top{k}_frequency_SOURCE"],
            merged[f"seed_top{k}_frequency_NODE"],
        )
    if method == "FULL435":
        required_core_columns = {
            "seed_top1000_frequency_SOURCE",
            "seed_top1000_frequency_NODE",
        }
        missing_core_columns = sorted(required_core_columns - set(merged.columns))
        if missing_core_columns:
            raise RuntimeError(
                "Core37 reconstruction columns are missing after five-seed "
                f"aggregation: {missing_core_columns}"
            )
        merged["class_A_core37"] = (
            (merged["consensus_rank"] <= 200)
            & (merged["seed_top1000_frequency_SOURCE"] >= 4)
            & (merged["seed_top1000_frequency_NODE"] >= 4)
        )
        core_count = int(merged["class_A_core37"].sum())
        if core_count != 37:
            raise RuntimeError(
                f"Frozen core37 reconstruction failed: {core_count}"
            )
    else:
        merged["class_A_core37"] = False

    CONSENSUS_DIR.mkdir(parents=True, exist_ok=True)
    output = consensus_path(method)
    temp = output.with_suffix(".parquet.partial")
    pq.write_table(
        pa.Table.from_pandas(merged, preserve_index=False),
        temp,
        compression="zstd",
        compression_level=7,
    )
    os.replace(temp, output)
    return merged


def derive_strict_gold() -> tuple[set[tuple[str, str]], dict]:
    available = []
    invalid = []
    for path in STRICT_GOLD_CANDIDATES:
        if path.is_file():
            observed_hash = sha256(path)
            if observed_hash == EXPECTED_STRICT_GOLD_SHA256:
                available.append(path)
            else:
                invalid.append(
                    {
                        "path": str(path),
                        "observed_sha256": observed_hash,
                        "expected_sha256": EXPECTED_STRICT_GOLD_SHA256,
                    }
                )

    if invalid:
        raise RuntimeError(
            "A canonical strict-gold path exists with a noncanonical hash: "
            + json.dumps(invalid, ensure_ascii=False)
        )
    if not available:
        raise RuntimeError(
            "No canonical strict-gold file with the frozen SHA256 was found. "
            "Expected one of:\n"
            + "\n".join(str(path) for path in STRICT_GOLD_CANDIDATES)
        )

    canonical_path = available[0]
    canonical_frame = pd.read_csv(
        canonical_path,
        usecols=["source", "target"],
        dtype=str,
    )
    canonical_pairs = list(
        canonical_frame[["source", "target"]].itertuples(
            index=False, name=None
        )
    )
    gold = set(canonical_pairs)

    candidate_frame = pd.read_csv(
        CANDIDATE_UNIVERSE,
        usecols=["source", "target"],
        dtype=str,
    )
    candidate_pairs = set(
        candidate_frame[["source", "target"]].itertuples(
            index=False, name=None
        )
    )
    regulator_universe = set(candidate_frame["source"])

    reciprocal_directed = {
        pair for pair in gold if (pair[1], pair[0]) in gold
    }
    reciprocal_unordered = {
        tuple(sorted(pair)) for pair in reciprocal_directed
    }

    canonical_checks = {
        "rows": len(canonical_frame),
        "unique_directed_edges": len(gold),
        "duplicate_directed_edges": len(canonical_frame) - len(gold),
        "self_loops": int(
            (canonical_frame["source"] == canonical_frame["target"]).sum()
        ),
        "reciprocal_directed_records": len(reciprocal_directed),
        "reciprocal_unordered_pairs": len(reciprocal_unordered),
        "unique_source_regulators": int(
            canonical_frame["source"].nunique()
        ),
        "all_sources_in_regulator_universe": set(
            canonical_frame["source"]
        ).issubset(regulator_universe),
        "all_edges_in_candidate_universe": gold.issubset(candidate_pairs),
    }
    canonical_pass = (
        canonical_checks["rows"] == 1104
        and canonical_checks["unique_directed_edges"] == 1104
        and canonical_checks["duplicate_directed_edges"] == 0
        and canonical_checks["self_loops"] == 0
        and canonical_checks["reciprocal_directed_records"] == 6
        and canonical_checks["reciprocal_unordered_pairs"] == 3
        and canonical_checks["unique_source_regulators"] == 80
        and canonical_checks["all_sources_in_regulator_universe"]
        and canonical_checks["all_edges_in_candidate_universe"]
    )
    if not canonical_pass:
        raise RuntimeError(
            "Canonical strict-gold audit failed: "
            + json.dumps(canonical_checks, ensure_ascii=False)
        )

    # Audit the actual frozen split-positive universe separately. It is not
    # used as the canonical strict gold for post-freeze network annotation.
    split_union: set[tuple[str, str]] = set()
    split_rows = []
    for design in DESIGNS:
        for fold in FOLDS:
            fold_union: set[tuple[str, str]] = set()
            for partition in ("train", "validation"):
                path = (
                    P20_SPLITS
                    / f"{design}_fold{fold}_{partition}_positives.csv"
                )
                if not path.is_file():
                    raise FileNotFoundError(path)
                frame = pd.read_csv(
                    path,
                    usecols=["source", "target"],
                    dtype=str,
                )
                pairs = set(
                    frame[["source", "target"]].itertuples(
                        index=False, name=None
                    )
                )
                fold_union |= pairs
                split_rows.append(
                    {
                        "design": design,
                        "fold": fold,
                        "partition": partition,
                        "path": str(path),
                        "rows": len(frame),
                        "unique_directed_edges": len(pairs),
                        "sha256": sha256(path),
                    }
                )
            split_union |= fold_union

    missing_from_splits = gold - split_union
    extra_in_splits = split_union - gold
    missing_is_exactly_reciprocal = (
        missing_from_splits == reciprocal_directed
    )
    split_protocol_pass = (
        len(split_union) == 1098
        and len(missing_from_splits) == 6
        and len(extra_in_splits) == 0
        and missing_is_exactly_reciprocal
    )
    if not split_protocol_pass:
        raise RuntimeError(
            "Frozen split-positive protocol differs from the registered "
            "1104-vs-1098 reconciliation: "
            + json.dumps(
                {
                    "split_union": len(split_union),
                    "missing": sorted(missing_from_splits),
                    "extra": sorted(extra_in_splits),
                    "reciprocal_directed": sorted(reciprocal_directed),
                },
                ensure_ascii=False,
            )
        )

    audit = {
        "canonical_source_path": str(canonical_path),
        "canonical_source_sha256": sha256(canonical_path),
        "canonical_equivalent_paths_found": [str(path) for path in available],
        "canonical_checks": canonical_checks,
        "canonical_pass": True,
        "postfreeze_annotation_gold_edges": len(gold),
        "frozen_split_positive_union_edges": len(split_union),
        "split_union_missing_from_canonical_count": len(
            missing_from_splits
        ),
        "split_union_extra_vs_canonical_count": len(extra_in_splits),
        "missing_directed_edges": [
            {"source": source, "target": target}
            for source, target in sorted(missing_from_splits)
        ],
        "missing_edges_are_exactly_three_reciprocal_pairs": (
            missing_is_exactly_reciprocal
        ),
        "reciprocal_unordered_pairs": [
            {"gene_a": left, "gene_b": right}
            for left, right in sorted(reciprocal_unordered)
        ],
        "split_protocol_pass": True,
        "split_file_count": len(split_rows),
        "split_files": split_rows,
        "interpretation": (
            "Post-freeze knowledge-consistency annotation uses the canonical "
            "1104-edge strict formal gold. The frozen P20 train/validation "
            "positive split universe contains 1098 uniquely directed records "
            "and excludes the six directed records belonging to three "
            "reciprocal pairs. This distinction must be reported and must not "
            "be described as 1104 edges used in formal split training."
        ),
        "validation_labels_accessed_for_postfreeze_annotation": False,
        "test_labels_accessed": 0,
        "independent_validation": False,
    }
    return gold, audit


def topology_metrics(
    edges: pd.DataFrame,
    regulator_universe: set[str],
    strict_gold: set[tuple[str, str]],
) -> dict:
    graph = nx.DiGraph()
    for source, target, weight in edges[
        ["source", "target", "mean_design_W"]
    ].itertuples(index=False, name=None):
        graph.add_edge(source, target, weight=float(weight))

    nodes = set(graph.nodes)
    sources = set(edges["source"])
    targets = set(edges["target"])
    components = list(nx.weakly_connected_components(graph))
    largest_wcc = max((len(component) for component in components), default=0)
    sccs = list(nx.strongly_connected_components(graph))
    largest_scc = max((len(component) for component in sccs), default=0)

    intermediate = {
        node
        for node in regulator_universe
        if node in graph
        and graph.in_degree(node) > 0
        and graph.out_degree(node) > 0
    }
    two_hop = 0
    for middle in intermediate:
        predecessors = set(graph.predecessors(middle))
        successors = set(graph.successors(middle))
        two_hop += sum(
            1
            for upstream in predecessors
            for downstream in successors
            if upstream != downstream
        )

    three_hop = 0
    regulator_edges = [
        (left, right)
        for left, right in graph.edges
        if left in regulator_universe and right in regulator_universe
    ]
    for left, right in regulator_edges:
        for upstream in graph.predecessors(left):
            for downstream in graph.successors(right):
                if len({upstream, left, right, downstream}) == 4:
                    three_hop += 1

    feed_forward = 0
    for source, middle in regulator_edges:
        feed_forward += len(
            set(graph.successors(source)) & set(graph.successors(middle))
        )

    out_degree = pd.Series(dict(graph.out_degree()), dtype=float)
    out_strength = pd.Series(
        {
            node: sum(
                graph[node][target]["weight"]
                for target in graph.successors(node)
            )
            for node in graph.nodes
        },
        dtype=float,
    )
    top10_degree_share = (
        float(out_degree.nlargest(10).sum() / out_degree.sum())
        if out_degree.sum() > 0
        else np.nan
    )
    top10_strength_share = (
        float(out_strength.nlargest(10).sum() / out_strength.sum())
        if out_strength.sum() > 0
        else np.nan
    )

    exact_gold = sum(
        (source, target) in strict_gold
        for source, target in edges[["source", "target"]].itertuples(
            index=False, name=None
        )
    )
    baseline_prevalence = len(strict_gold) / CANDIDATE_ROWS
    observed_fraction = exact_gold / len(edges)
    enrichment = (
        observed_fraction / baseline_prevalence
        if baseline_prevalence > 0
        else np.nan
    )
    known_gold_sources = {source for source, _ in strict_gold}

    return {
        "edge_count": len(edges),
        "node_count": len(nodes),
        "regulator_count": len(sources),
        "target_count": len(targets),
        "regulator_coverage": len(sources) / len(regulator_universe),
        "target_coverage": len(targets) / 2633,
        "weak_component_count": len(components),
        "largest_wcc_nodes": largest_wcc,
        "largest_wcc_node_fraction": (
            largest_wcc / len(nodes) if nodes else np.nan
        ),
        "small_component_count_le_2_nodes": sum(
            len(component) <= 2 for component in components
        ),
        "density": nx.density(graph),
        "strong_component_count": len(sccs),
        "largest_scc_nodes": largest_scc,
        "feedback_scc_count_gt1": sum(
            len(component) > 1 for component in sccs
        ),
        "intermediate_regulator_count": len(intermediate),
        "two_hop_regulatory_chain_count": two_hop,
        "three_hop_regulatory_chain_count": three_hop,
        "feed_forward_motif_count": feed_forward,
        "top10_outdegree_edge_share": top10_degree_share,
        "top10_outstrength_weight_share": top10_strength_share,
        "strict_gold_exact_count": exact_gold,
        "strict_gold_fraction": observed_fraction,
        "strict_gold_enrichment_vs_candidate_space": enrichment,
        "known_gold_source_coverage": (
            len(sources & known_gold_sources) / len(known_gold_sources)
        ),
    }


def hub_seed_jaccard(
    method: str, design: str, k: int
) -> float:
    hub_sets = []
    for seed in SEEDS:
        group = load_seed_group(method, design, seed)
        top = group.loc[group["seed_rank"] <= k]
        degree = (
            top.groupby("source")
            .size()
            .sort_values(ascending=False, kind="mergesort")
        )
        cutoff = degree.head(10)
        hub_sets.append(set(cutoff.index))
    values = []
    for left, right in itertools.combinations(range(5), 2):
        union = hub_sets[left] | hub_sets[right]
        values.append(
            len(hub_sets[left] & hub_sets[right]) / len(union)
            if union
            else np.nan
        )
    return float(np.nanmean(values))


def build_web_top20000(
    consensus: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    full = consensus["FULL435"].loc[
        consensus["FULL435"]["consensus_rank"] <= 20_000
    ].copy()
    keep_full = [
        "candidate_id",
        "source",
        "target",
        "consensus_rank",
        "consensus_score",
        "mean_design_W",
        "ensemble_p1_SOURCE",
        "ensemble_Pdir_SOURCE",
        "ensemble_W_SOURCE",
        "ensemble_rank_SOURCE",
        "ensemble_p1_NODE",
        "ensemble_Pdir_NODE",
        "ensemble_W_NODE",
        "ensemble_rank_NODE",
        "seed_top1000_frequency_SOURCE",
        "seed_top1000_frequency_NODE",
        "class_A_core37",
        "cross_design_orientation_same_side",
        "cross_design_both_support_source",
    ]
    for k in KS:
        keep_full += [
            f"seed_top{k}_frequency_SOURCE",
            f"seed_top{k}_frequency_NODE",
            f"matched_recurrence_min_K{k}",
        ]
    output = full[keep_full].copy()
    output = output.rename(
        columns={
            column: f"FULL_{column}"
            for column in output.columns
            if column not in {"candidate_id", "source", "target"}
        }
    )

    for method, prefix in (
        ("BASE412", "BASE"),
        ("PERMUTED435", "PERMUTED"),
    ):
        frame = consensus[method][
            [
                "candidate_id",
                "consensus_rank",
                "mean_design_W",
                "ensemble_rank_SOURCE",
                "ensemble_rank_NODE",
                "ensemble_W_SOURCE",
                "ensemble_W_NODE",
            ]
            + [
                item
                for k in KS
                for item in (
                    f"seed_top{k}_frequency_SOURCE",
                    f"seed_top{k}_frequency_NODE",
                    f"matched_recurrence_min_K{k}",
                )
            ]
        ].copy()
        frame = frame.rename(
            columns={
                column: f"{prefix}_{column}"
                for column in frame.columns
                if column != "candidate_id"
            }
        )
        output = output.merge(
            frame, on="candidate_id", how="left", validate="one_to_one"
        )

    output["FULL_minus_BASE_consensus_rank_gain"] = (
        output["BASE_consensus_rank"]
        - output["FULL_consensus_rank"]
    )
    output["FULL_minus_PERMUTED_consensus_rank_gain"] = (
        output["PERMUTED_consensus_rank"]
        - output["FULL_consensus_rank"]
    )
    output["FULL_minus_BASE_mean_design_W"] = (
        output["FULL_mean_design_W"]
        - output["BASE_mean_design_W"]
    )
    output["FULL_minus_PERMUTED_mean_design_W"] = (
        output["FULL_mean_design_W"]
        - output["PERMUTED_mean_design_W"]
    )
    return output.sort_values("FULL_consensus_rank")


def aggregate() -> None:
    started = time.perf_counter()
    g2_gate = G2_DIR / "P21_G2_GATE.json"
    if not g2_gate.is_file():
        raise RuntimeError("P21-G2 gate is missing; run the 50-job grid first")
    if json.loads(g2_gate.read_text(encoding="utf-8")).get("status") != "PASS":
        raise RuntimeError("P21-G2 is not PASS")

    if sha256(CANDIDATE_UNIVERSE) != EXPECTED_CANDIDATE_SHA256:
        raise RuntimeError("Candidate-universe hash mismatch")
    if sha256(FULL_SEED_ENSEMBLE) != EXPECTED_FULL_SEED_SHA256:
        raise RuntimeError("Full435 seed-ensemble hash mismatch")
    if sha256(BASE_SEED_ENSEMBLE) != EXPECTED_BASE_SEED_SHA256:
        raise RuntimeError("Base412 seed-ensemble hash mismatch")

    validate_raw_grid()
    combine_permuted_seed_ensemble()

    five_seed: dict[tuple[str, str], pd.DataFrame] = {}
    seed_rank_arrays: dict[tuple[str, str], np.ndarray] = {}
    jaccard_rows = []
    for method in METHODS:
        for design in DESIGNS:
            frame, ranks = aggregate_five_seed(method, design)
            five_seed[(method, design)] = frame
            seed_rank_arrays[(method, design)] = ranks
            jaccard_rows.extend(
                pairwise_seed_jaccard(
                    method,
                    design,
                    frame["candidate_id"].to_numpy(),
                    ranks,
                )
            )

    consensus = {
        method: combine_designs(
            method,
            five_seed[(method, "SOURCE")],
            five_seed[(method, "NODE")],
        )
        for method in METHODS
    }

    strict_gold, gold_audit = derive_strict_gold()
    regulator_universe = set(
        pd.read_csv(
            CANDIDATE_UNIVERSE, usecols=["source"], dtype=str
        )["source"]
    )

    jaccard_frame = pd.DataFrame(jaccard_rows)
    write_csv(SCALE_DIR / "P21_SEED_PAIR_JACCARD.csv", jaccard_frame)

    scale_rows = []
    agreement_rows = []
    for method, frame in consensus.items():
        source = five_seed[(method, "SOURCE")]
        node = five_seed[(method, "NODE")]
        spearman = pd.Series(
            source["ensemble_rank"].to_numpy()
        ).corr(
            pd.Series(node["ensemble_rank"].to_numpy()),
            method="spearman",
        )
        agreement_rows.append(
            {
                "method": method,
                "metric": "SOURCE_NODE_SPEARMAN_ALL_CANDIDATES",
                "K": np.nan,
                "value": spearman,
            }
        )

        for k in KS:
            source_set = set(
                source.loc[source["ensemble_rank"] <= k, "candidate_id"]
            )
            node_set = set(
                node.loc[node["ensemble_rank"] <= k, "candidate_id"]
            )
            overlap = len(source_set & node_set)
            design_jaccard = overlap / len(source_set | node_set)
            agreement_rows.extend(
                [
                    {
                        "method": method,
                        "metric": "SOURCE_NODE_TOPK_OVERLAP",
                        "K": k,
                        "value": overlap,
                    },
                    {
                        "method": method,
                        "metric": "SOURCE_NODE_TOPK_JACCARD",
                        "K": k,
                        "value": design_jaccard,
                    },
                ]
            )

            network = frame.loc[frame["consensus_rank"] <= k].copy()
            min_recurrence = network[
                f"matched_recurrence_min_K{k}"
            ].to_numpy()
            class_a = (
                int(network["class_A_core37"].sum())
                if method == "FULL435"
                else 0
            )
            class_b = int((min_recurrence >= 3).sum()) - class_a
            if class_b < 0:
                raise RuntimeError("Class B count became negative")
            class_c = len(network) - class_a - class_b

            metrics = topology_metrics(
                network, regulator_universe, strict_gold
            )
            jaccard_summary = jaccard_frame[
                (jaccard_frame["method"] == method)
                & (jaccard_frame["K"] == k)
                & (jaccard_frame["seed_a"] == "SUMMARY")
            ]
            source_seed_j = float(
                jaccard_summary.loc[
                    jaccard_summary["design"] == "SOURCE", "jaccard"
                ].iloc[0]
            )
            node_seed_j = float(
                jaccard_summary.loc[
                    jaccard_summary["design"] == "NODE", "jaccard"
                ].iloc[0]
            )
            row = {
                "method": method,
                "K": k,
                "class_A_count": class_a,
                "class_B_count": class_b,
                "class_C_count": class_c,
                "class_B_or_A_fraction": (class_a + class_b) / k,
                "class_C_fraction": class_c / k,
                "matched_recurrence_min_mean": float(
                    min_recurrence.mean()
                ),
                "matched_recurrence_min_ge3_fraction": float(
                    (min_recurrence >= 3).mean()
                ),
                "cross_design_orientation_same_side_fraction": float(
                    network["cross_design_orientation_same_side"].mean()
                ),
                "cross_design_both_support_source_fraction": float(
                    network["cross_design_both_support_source"].mean()
                ),
                "SOURCE_NODE_topK_overlap": overlap,
                "SOURCE_NODE_topK_jaccard": design_jaccard,
                "SOURCE_seed_pair_jaccard_mean": source_seed_j,
                "NODE_seed_pair_jaccard_mean": node_seed_j,
                "SOURCE_hub_top10_seed_jaccard": hub_seed_jaccard(
                    method, "SOURCE", k
                ),
                "NODE_hub_top10_seed_jaccard": hub_seed_jaccard(
                    method, "NODE", k
                ),
                **metrics,
            }
            for recurrence in range(6):
                row[f"matched_recurrence_min_eq{recurrence}_count"] = int(
                    (min_recurrence == recurrence).sum()
                )
            scale_rows.append(row)

    scale = pd.DataFrame(scale_rows).sort_values(["method", "K"])
    full_mask = scale["method"].eq("FULL435")
    full = scale.loc[full_mask].copy().sort_values("K")
    for column in (
        "node_count",
        "regulator_count",
        "target_count",
        "class_B_count",
        "strict_gold_exact_count",
        "class_C_count",
    ):
        scale.loc[full.index, f"marginal_{column}"] = full[column].diff()
    for column in (
        "SOURCE_seed_pair_jaccard_mean",
        "NODE_seed_pair_jaccard_mean",
        "SOURCE_NODE_topK_jaccard",
        "class_C_fraction",
    ):
        scale.loc[full.index, f"marginal_{column}"] = full[column].diff()

    SCALE_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(SCALE_DIR / "P21_NETWORK_SCALE_SUMMARY.csv", scale)
    write_csv(
        SCALE_DIR / "P21_SOURCE_NODE_AGREEMENT.csv",
        pd.DataFrame(agreement_rows),
    )
    write_json(
        SCALE_DIR / "P21_STRICT_GOLD_POSTFREEZE_AUDIT.json",
        gold_audit,
    )

    top20000 = build_web_top20000(consensus)
    top_path = SCALE_DIR / "P21_FULL_TOP20000_THREE_METHOD_COMPARISON.csv.gz"
    top20000.to_csv(
        top_path,
        index=False,
        compression="gzip",
        float_format="%.10g",
    )
    core37 = top20000.loc[top20000["FULL_class_A_core37"]].copy()
    if len(core37) != 37:
        raise RuntimeError("Core37 web table does not contain 37 rows")
    write_csv(SCALE_DIR / "P21_CORE37_RECONSTRUCTION_AUDIT.csv", core37)

    g3_gate = {
        "gate": "P21_G3_MATCHED_K_RECURRENCE_AND_SCALE_INPUTS",
        "status": "PASS",
        "methods": list(METHODS),
        "K_grid": list(KS),
        "core37_reconstruction_recurrence_K": 1000,
        "candidate_rows": CANDIDATE_ROWS,
        "permuted_raw_jobs": 50,
        "permuted_seed_design_rows": 10 * CANDIDATE_ROWS,
        "method_consensus_rows_each": CANDIDATE_ROWS,
        "core37_reconstructed": len(core37),
        "strict_gold_edges_for_postfreeze_annotation": len(strict_gold),
        "K_star_selected": False,
        "training_performed": False,
        "new_model_inference": "PermutedLowPH435 frozen checkpoints only",
        "test_labels_accessed": 0,
        "runtime_seconds": time.perf_counter() - started,
    }
    write_json(SCALE_DIR / "P21_G3_GATE.json", g3_gate)
    create_web_package()
    print(json.dumps(g3_gate, indent=2))


def create_web_package() -> None:
    include = [
        G2_DIR / "P21_G2_GATE.json",
        G2_DIR / "P21_G2_PERMUTED_JOB_REGISTRY.csv",
        SCALE_DIR / "P21_G3_GATE.json",
        SCALE_DIR / "P21_NETWORK_SCALE_SUMMARY.csv",
        SCALE_DIR / "P21_SEED_PAIR_JACCARD.csv",
        SCALE_DIR / "P21_SOURCE_NODE_AGREEMENT.csv",
        SCALE_DIR / "P21_STRICT_GOLD_POSTFREEZE_AUDIT.json",
        SCALE_DIR / "P21_FULL_TOP20000_THREE_METHOD_COMPARISON.csv.gz",
        SCALE_DIR / "P21_CORE37_RECONSTRUCTION_AUDIT.csv",
    ]
    missing = [str(path) for path in include if not path.is_file()]
    if missing:
        raise RuntimeError(
            "Cannot create web package; missing:\n" + "\n".join(missing)
        )
    HANDOFF.mkdir(parents=True, exist_ok=True)
    manifest = []
    for path in include:
        manifest.append(
            {
                "file_name": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    manifest_path = SCALE_DIR / "P21_G2_G3_WEB_MANIFEST_SHA256.csv"
    write_csv(manifest_path, manifest)
    include.append(manifest_path)

    if WEB_ZIP.is_file():
        WEB_ZIP.unlink()
    with zipfile.ZipFile(
        WEB_ZIP, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in include:
            archive.write(path, path.name)
    print(f"Created: {WEB_ZIP}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=("job", "run-all", "aggregate", "package")
    )
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--design", choices=DESIGNS)
    parser.add_argument("--fold", type=int, choices=FOLDS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "job":
        if args.seed is None or args.design is None or args.fold is None:
            raise SystemExit("job requires --seed, --design, and --fold")
        run_job(args.seed, args.design, args.fold)
    elif args.command == "run-all":
        run_all()
    elif args.command == "aggregate":
        aggregate()
    else:
        create_web_package()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
