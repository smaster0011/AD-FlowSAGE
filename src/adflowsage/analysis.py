from __future__ import annotations

from collections import defaultdict


def pair_key(source, target):
    return tuple(sorted((str(source), str(target))))


def assert_grouped_split(train, validation, mode):
    train_pairs = {pair_key(row["source"], row["target"]) for row in train}
    validation_pairs = {pair_key(row["source"], row["target"]) for row in validation}
    if train_pairs & validation_pairs:
        raise ValueError("exact or reverse pair leakage")
    if mode == "SOURCE" and ({row["source"] for row in train} & {row["source"] for row in validation}):
        raise ValueError("SOURCE-group leakage")
    if mode == "NODE":
        train_nodes = {value for row in train for value in (row["source"], row["target"])}
        valid_nodes = {value for row in validation for value in (row["source"], row["target"])}
        if train_nodes & valid_nodes:
            raise ValueError("NODE-group leakage")


def choose_checkpoint(records, tolerance=0.005):
    best_aupr = max(float(row["validation_aupr"]) for row in records)
    near = [row for row in records if float(row["validation_aupr"]) >= best_aupr - tolerance]
    return max(near, key=lambda row: (float(row["direction_balanced_accuracy"]), -int(row["epoch"])))


def choose_f1_threshold(labels, scores):
    best = (-1.0, 0.0)
    for threshold in sorted({0.0, 1.0, *map(float, scores)}):
        tp = sum(y == 1 and s >= threshold for y, s in zip(labels, scores)); fp = sum(y == 0 and s >= threshold for y, s in zip(labels, scores)); fn = sum(y == 1 and s < threshold for y, s in zip(labels, scores))
        f1 = 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
        if f1 > best[0]: best = (f1, threshold)
    return best[1], best[0]


def consensus_rows(rows):
    grouped = defaultdict(list)
    for row in rows: grouped[row["candidate_id"]].append(float(row["directed_confidence"]))
    return [{"candidate_id": key, "mean_directed_confidence": sum(values) / len(values), "n_predictions": len(values)} for key, values in sorted(grouped.items())]


def classify_lowph(row):
    """Scalar transcription of the frozen P21 assign_lowph_category rule."""
    reliable=row["reliability_class"] in {"A_core37","B_recurrent_stable"}
    controls=("BASE","PERMUTED"); designs=("SOURCE","NODE")
    better=all(row[f"{c}_consensus_rank"]>row["FULL_consensus_rank"] for c in controls)
    worse=all(row[f"{c}_consensus_rank"]<row["FULL_consensus_rank"] for c in controls)
    design_positive=all(row[f"{c}_ensemble_rank_{d}"]>row[f"FULL_ensemble_rank_{d}"] for c in controls for d in designs)
    design_negative=all(row[f"{c}_ensemble_rank_{d}"]<row[f"FULL_ensemble_rank_{d}"] for c in controls for d in designs)
    positive=all(row[f"FULL_vs_{c}_{d}_positive_seed_count"]>=3 and row[f"FULL_vs_{c}_{d}_median_seed_rank_gain"]>0 for c in controls for d in designs)
    negative=all(row[f"FULL_vs_{c}_{d}_negative_seed_count"]>=3 and row[f"FULL_vs_{c}_{d}_median_seed_rank_gain"]<0 for c in controls for d in designs)
    if reliable and better and design_positive and positive: return "low-pH-supported"
    if reliable and worse and design_negative and negative: return "low-pH-deprioritized"
    background=reliable and all(row[f"{c}_consensus_rank"]<=15000 and row[f"{c}_matched_recurrence_min_K15000"]>=3 for c in controls)
    if background: return "background-stable"
    within=all(abs(row[f"{c}_consensus_rank"]-row["FULL_consensus_rank"])<=750 for c in controls) and all(abs(row[f"{c}_ensemble_rank_{d}"]-row[f"FULL_ensemble_rank_{d}"])<=750 for c in controls for d in designs)
    return "low-pH-insensitive" if reliable and within else "low-pH-unstable"


WORKFLOW_REGISTRY = {
    "baselines": ("Pearson", "GENIE3", "GCLink-adapted", "GRANet-adapted"),
    "matched_input_adapters": ("Expr293",),
    "feature_controls": ("Expr293", "Base412", "Full435", "PermutedLowPH435"),
    "depth_variants": (0, 1, 2, 3),
    "centered_ablations": ("flow_core", "dynamic_graph", "flow_weighting", "refinement", "independent_direction", "lowph"),
    "aggregation": "fold_then_seed_then_SOURCE_NODE_percentile_consensus",
    "network_scale": 15000,
    "core37": 37,
}
