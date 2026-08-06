from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import write_json

K_STAR = 15_000
SEEDS = (2024, 2025, 2026, 2027, 2028)
DESIGNS = ("SOURCE", "NODE")
INSENSITIVE_RANK_BAND = int(0.05 * K_STAR)


def candidate_id(source: str, target: str) -> str:
    return hashlib.sha256(f"{source}\t{target}".encode()).hexdigest()


def aggregate_fold_seed_design(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"source", "target", "design", "seed", "fold", "W"}
    if not required.issubset(frame.columns):
        raise ValueError(f"missing aggregation columns: {sorted(required - set(frame.columns))}")
    work = frame.copy()
    if "candidate_id" not in work:
        work["candidate_id"] = [candidate_id(s, t) for s, t in work[["source", "target"]].astype(str).itertuples(index=False, name=None)]
    fold = work.groupby(["candidate_id", "source", "target", "design", "seed"], as_index=False)["W"].mean()
    fold["seed_rank"] = fold.groupby(["design", "seed"])["W"].rank(method="first", ascending=False)
    seed = fold.groupby(["candidate_id", "source", "target", "design"], as_index=False).agg(
        ensemble_W=("W", "mean"), mean_seed_rank=("seed_rank", "mean"),
        seed_top15000_frequency=("seed_rank", lambda x: int((x <= K_STAR).sum())), NSeeds=("seed", "nunique"),
    )
    seed["ensemble_rank"] = seed.groupby("design")["ensemble_W"].rank(method="first", ascending=False)
    seed["percentile_rank"] = (seed["ensemble_rank"] - 1) / (seed.groupby("design")["candidate_id"].transform("count") - 1).clip(lower=1)
    wide = seed.pivot(index=["candidate_id", "source", "target"], columns="design")
    result = wide.reset_index()
    result.columns = ["_".join(str(part) for part in col if str(part)) if isinstance(col, tuple) else col for col in result.columns]
    result["consensus_score"] = result[["percentile_rank_SOURCE", "percentile_rank_NODE"]].mean(axis=1)
    result["consensus_rank"] = result["consensus_score"].rank(method="first", ascending=True).astype(int)
    result["matched_recurrence_min_K15000"] = result[["seed_top15000_frequency_SOURCE", "seed_top15000_frequency_NODE"]].min(axis=1)
    return result.sort_values(["consensus_rank", "candidate_id"])


def assign_reliability(edges: pd.DataFrame) -> pd.DataFrame:
    result = edges.copy()
    class_a = result["FULL_class_A_core37"].astype(bool)
    recurrent = result["FULL_matched_recurrence_min_K15000"].to_numpy() >= 3
    result["reliability_class"] = np.where(class_a, "A_core37", np.where(recurrent, "B_recurrent_stable", "C_network_expansion"))
    return result


def assign_lowph_category(edges: pd.DataFrame) -> pd.DataFrame:
    result = edges.copy()
    reliable = result["reliability_class"].isin(["A_core37", "B_recurrent_stable"])
    better = (result["BASE_consensus_rank"] > result["FULL_consensus_rank"]) & (result["PERMUTED_consensus_rank"] > result["FULL_consensus_rank"])
    worse = (result["BASE_consensus_rank"] < result["FULL_consensus_rank"]) & (result["PERMUTED_consensus_rank"] < result["FULL_consensus_rank"])
    positive_columns = [f"FULL_vs_{control}_{design}_positive_seed_count" for control in ("BASE", "PERMUTED") for design in DESIGNS]
    negative_columns = [f"FULL_vs_{control}_{design}_negative_seed_count" for control in ("BASE", "PERMUTED") for design in DESIGNS]
    median_columns = [f"FULL_vs_{control}_{design}_median_seed_rank_gain" for control in ("BASE", "PERMUTED") for design in DESIGNS]
    positive_majority = (result[positive_columns] >= 3).all(axis=1)
    negative_majority = (result[negative_columns] >= 3).all(axis=1)
    positive_medians = (result[median_columns] > 0).all(axis=1)
    negative_medians = (result[median_columns] < 0).all(axis=1)
    rank_positive = np.logical_and.reduce([result[f"{control}_ensemble_rank_{design}"] > result[f"FULL_ensemble_rank_{design}"] for control in ("BASE", "PERMUTED") for design in DESIGNS])
    rank_negative = np.logical_and.reduce([result[f"{control}_ensemble_rank_{design}"] < result[f"FULL_ensemble_rank_{design}"] for control in ("BASE", "PERMUTED") for design in DESIGNS])
    supported = reliable & better & rank_positive & positive_majority & positive_medians
    deprioritized = reliable & worse & rank_negative & negative_majority & negative_medians
    background = reliable & (result["BASE_consensus_rank"] <= K_STAR) & (result["PERMUTED_consensus_rank"] <= K_STAR) & (result["BASE_matched_recurrence_min_K15000"] >= 3) & (result["PERMUTED_matched_recurrence_min_K15000"] >= 3) & ~supported & ~deprioritized
    insensitive = reliable & ((result["BASE_consensus_rank"] - result["FULL_consensus_rank"]).abs() <= INSENSITIVE_RANK_BAND) & ((result["PERMUTED_consensus_rank"] - result["FULL_consensus_rank"]).abs() <= INSENSITIVE_RANK_BAND)
    for control in ("BASE", "PERMUTED"):
        for design in DESIGNS:
            insensitive &= (result[f"{control}_ensemble_rank_{design}"] - result[f"FULL_ensemble_rank_{design}"]).abs() <= INSENSITIVE_RANK_BAND
    insensitive &= ~supported & ~deprioritized & ~background
    category = np.full(len(result), "low-pH-unstable", dtype=object)
    category[insensitive.to_numpy()] = "low-pH-insensitive"
    category[background.to_numpy()] = "background-stable"
    category[deprioritized.to_numpy()] = "low-pH-deprioritized"
    category[supported.to_numpy()] = "low-pH-supported"
    result["lowph_primary_category"] = category
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate portable fold, seed, and design predictions")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args(argv)
    result = aggregate_fold_seed_design(pd.read_csv(args.input_csv))
    output = Path(args.output_root)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "candidate_consensus.csv"
    result.to_csv(target, index=False)
    receipt = write_json(output / "aggregation_receipt.json", {"status": "PASS", "rows": len(result), "rules": ["fold", "seed", "design_percentile", "recurrence", "consensus"]})
    print(json.dumps({"receipt": str(receipt.resolve()), "rows": len(result)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
