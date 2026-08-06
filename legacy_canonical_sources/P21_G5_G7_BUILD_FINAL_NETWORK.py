from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import networkx as nx


PROJECT = Path(r"E:\codex_work\P1_AD_FlowSAGE")
P20 = PROJECT / r"PLOS_submission_workspace\20_teacher_two_round_major_revision_20260731"
P21 = PROJECT / r"PLOS_submission_workspace\21_stable_grn_assembly_and_lowph_network_contribution_20260801"

OLD_ALL = (
    PROJECT
    / r"PLOS_submission_workspace\00_method_route_governance\current"
    / "current_all_candidate_inference_20260725"
)
CANDIDATE_UNIVERSE = OLD_ALL / "01_CURRENT_CANDIDATE_UNIVERSE.csv"
FULL_SEED = OLD_ALL / "05_MAIN_SEED_DESIGN_ENSEMBLE.parquet"
BASE_SEED = OLD_ALL / "05_NO_LOWPH_SEED_DESIGN_ENSEMBLE.parquet"
PERM_SEED = P21 / r"03_permuted_all_candidate\P21_PERMUTED_SEED_DESIGN_ENSEMBLE.parquet"

CONSENSUS_DIR = P21 / r"04_matched_k_recurrence\method_consensus"
FULL_CONSENSUS = CONSENSUS_DIR / "FULL435_CONSENSUS.parquet"
BASE_CONSENSUS = CONSENSUS_DIR / "BASE412_CONSENSUS.parquet"
PERM_CONSENSUS = CONSENSUS_DIR / "PERMUTED435_CONSENSUS.parquet"

G2_GATE = P21 / r"03_permuted_all_candidate\P21_G2_GATE.json"
G3_GATE = P21 / r"05_network_scale_selection\P21_G3_GATE.json"
SCALE_SUMMARY = P21 / r"05_network_scale_selection\P21_NETWORK_SCALE_SUMMARY.csv"
G4_GATE_LOCAL = P21 / r"05_network_scale_selection\P21_G4_GATE.json"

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

OUT_G5 = P21 / "06_lowph_network_contribution"
OUT_G6 = P21 / "07_three_tier_topology"
OUT_G7 = P21 / "08_network_exports"
HANDOFF = P21 / "11_handoff"
WEB_ZIP = HANDOFF / "P21_G4_G7_FINAL_NETWORK_FOR_WEB.zip"

K_STAR = 15000
SEEDS = (2024, 2025, 2026, 2027, 2028)
DESIGNS = ("SOURCE", "NODE")
CANDIDATE_ROWS = 418488
INSENSITIVE_RANK_BAND = int(0.05 * K_STAR)

EXPECTED = {
    "candidate_sha256": "83d178407ca861e23fa7a31e5ecc72f7e1e5761b687d82a7696ed6ad0a14eca2",
    "full_seed_sha256": "e549fe7195f012d0d287402f16bd94391e94cdf8532d05355aa99adf6d97c284",
    "base_seed_sha256": "9c61a924e8030d59f21e0e83d7df4b86dd77cf19cb8fb3b59f623ef11fc262c0",
    "strict_gold_sha256": "1250295c1258079997f815a394d64175367c3a599ae47c8cf43ce3b48e0eca13",
    "edge_count": 15000,
    "node_count": 719,
    "regulator_count": 141,
    "target_count": 630,
    "class_A": 37,
    "class_B": 8433,
    "class_C": 6530,
    "intermediate_regulators": 52,
    "two_hop": 17789,
    "three_hop": 7894,
    "feed_forward": 17767,
    "strict_gold_exact": 592,
}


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


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    frame.to_csv(temp, index=False, float_format="%.10g")
    os.replace(temp, path)


def require_gate(path: Path, expected_name: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("gate") != expected_name or payload.get("status") != "PASS":
        raise RuntimeError(f"Gate is not PASS: {path}: {payload}")
    return payload


def require_parquet(path: Path, expected_rows: int) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = pq.read_metadata(path).num_rows
    if rows != expected_rows:
        raise RuntimeError(f"Parquet rows {rows} != {expected_rows}: {path}")


def canonical_gold() -> tuple[set[tuple[str, str]], Path]:
    valid = [
        path
        for path in STRICT_GOLD_CANDIDATES
        if path.is_file() and sha256(path) == EXPECTED["strict_gold_sha256"]
    ]
    if not valid:
        raise RuntimeError("Canonical strict gold with frozen hash not found")
    frame = pd.read_csv(valid[0], usecols=["source", "target"], dtype=str)
    gold = set(
        frame[["source", "target"]].itertuples(index=False, name=None)
    )
    if len(frame) != 1104 or len(gold) != 1104:
        raise RuntimeError("Canonical strict gold is not 1104 unique edges")
    return gold, valid[0]


def load_consensus(path: Path, prefix: str) -> pd.DataFrame:
    require_parquet(path, CANDIDATE_ROWS)
    frame = pq.read_table(path).to_pandas()
    key = ["candidate_id", "source", "target"]
    rename = {
        column: f"{prefix}_{column}"
        for column in frame.columns
        if column not in key
    }
    return frame.rename(columns=rename)


def seed_slice(
    path: Path,
    design: str,
    seed: int,
    top_ids: np.ndarray,
) -> pd.DataFrame:
    table = pq.read_table(
        path,
        columns=[
            "candidate_id",
            "design",
            "seed",
            "seed_rank",
            "mean_W",
            "mean_p1",
            "mean_Pdir",
        ],
        filters=[("design", "=", design), ("seed", "=", seed)],
    ).to_pandas()
    if len(table) != CANDIDATE_ROWS:
        raise RuntimeError(
            f"Seed group rows {len(table)} != {CANDIDATE_ROWS}: "
            f"{path}, {design}, {seed}"
        )
    table = table.set_index("candidate_id").reindex(top_ids)
    if table.index.has_duplicates or table["seed_rank"].isna().any():
        raise RuntimeError(f"Seed reindex failure: {path}, {design}, {seed}")
    return table


def add_seed_rank_evidence(edges: pd.DataFrame) -> pd.DataFrame:
    top_ids = edges["candidate_id"].to_numpy()
    method_paths = {
        "FULL": FULL_SEED,
        "BASE": BASE_SEED,
        "PERMUTED": PERM_SEED,
    }
    for design in DESIGNS:
        gains = {
            "BASE": [],
            "PERMUTED": [],
        }
        w_deltas = {
            "BASE": [],
            "PERMUTED": [],
        }
        for seed in SEEDS:
            groups = {
                method: seed_slice(path, design, seed, top_ids)
                for method, path in method_paths.items()
            }
            for control in ("BASE", "PERMUTED"):
                gain = (
                    groups[control]["seed_rank"].to_numpy(np.float64)
                    - groups["FULL"]["seed_rank"].to_numpy(np.float64)
                )
                delta_w = (
                    groups["FULL"]["mean_W"].to_numpy(np.float64)
                    - groups[control]["mean_W"].to_numpy(np.float64)
                )
                gains[control].append(gain)
                w_deltas[control].append(delta_w)

        for control in ("BASE", "PERMUTED"):
            gain_array = np.stack(gains[control])
            w_array = np.stack(w_deltas[control])
            stem = f"FULL_vs_{control}_{design}"
            edges[f"{stem}_positive_seed_count"] = (gain_array > 0).sum(axis=0)
            edges[f"{stem}_negative_seed_count"] = (gain_array < 0).sum(axis=0)
            edges[f"{stem}_median_seed_rank_gain"] = np.median(
                gain_array, axis=0
            )
            edges[f"{stem}_mean_seed_rank_gain"] = gain_array.mean(axis=0)
            edges[f"{stem}_min_seed_rank_gain"] = gain_array.min(axis=0)
            edges[f"{stem}_max_seed_rank_gain"] = gain_array.max(axis=0)
            edges[f"{stem}_positive_W_seed_count"] = (w_array > 0).sum(axis=0)
            edges[f"{stem}_median_seed_W_gain"] = np.median(w_array, axis=0)
    return edges


def assign_reliability(edges: pd.DataFrame) -> pd.DataFrame:
    class_a = edges["FULL_class_A_core37"].astype(bool)
    recurrent = (
        edges["FULL_matched_recurrence_min_K15000"].to_numpy() >= 3
    )
    edges["reliability_class"] = np.where(
        class_a,
        "A_core37",
        np.where(recurrent, "B_recurrent_stable", "C_network_expansion"),
    )
    return edges


def assign_lowph_category(edges: pd.DataFrame) -> pd.DataFrame:
    reliable = edges["reliability_class"].isin(
        ["A_core37", "B_recurrent_stable"]
    )
    full_better_consensus = (
        (edges["BASE_consensus_rank"] > edges["FULL_consensus_rank"])
        & (
            edges["PERMUTED_consensus_rank"]
            > edges["FULL_consensus_rank"]
        )
    )
    full_worse_consensus = (
        (edges["BASE_consensus_rank"] < edges["FULL_consensus_rank"])
        & (
            edges["PERMUTED_consensus_rank"]
            < edges["FULL_consensus_rank"]
        )
    )

    positive_columns = [
        f"FULL_vs_{control}_{design}_positive_seed_count"
        for control in ("BASE", "PERMUTED")
        for design in DESIGNS
    ]
    negative_columns = [
        f"FULL_vs_{control}_{design}_negative_seed_count"
        for control in ("BASE", "PERMUTED")
        for design in DESIGNS
    ]
    median_columns = [
        f"FULL_vs_{control}_{design}_median_seed_rank_gain"
        for control in ("BASE", "PERMUTED")
        for design in DESIGNS
    ]

    positive_majority = (edges[positive_columns] >= 3).all(axis=1)
    negative_majority = (edges[negative_columns] >= 3).all(axis=1)
    positive_medians = (edges[median_columns] > 0).all(axis=1)
    negative_medians = (edges[median_columns] < 0).all(axis=1)

    design_rank_positive = (
        (edges["BASE_ensemble_rank_SOURCE"] > edges["FULL_ensemble_rank_SOURCE"])
        & (edges["BASE_ensemble_rank_NODE"] > edges["FULL_ensemble_rank_NODE"])
        & (
            edges["PERMUTED_ensemble_rank_SOURCE"]
            > edges["FULL_ensemble_rank_SOURCE"]
        )
        & (
            edges["PERMUTED_ensemble_rank_NODE"]
            > edges["FULL_ensemble_rank_NODE"]
        )
    )
    design_rank_negative = (
        (edges["BASE_ensemble_rank_SOURCE"] < edges["FULL_ensemble_rank_SOURCE"])
        & (edges["BASE_ensemble_rank_NODE"] < edges["FULL_ensemble_rank_NODE"])
        & (
            edges["PERMUTED_ensemble_rank_SOURCE"]
            < edges["FULL_ensemble_rank_SOURCE"]
        )
        & (
            edges["PERMUTED_ensemble_rank_NODE"]
            < edges["FULL_ensemble_rank_NODE"]
        )
    )

    supported = (
        reliable
        & full_better_consensus
        & design_rank_positive
        & positive_majority
        & positive_medians
    )
    deprioritized = (
        reliable
        & full_worse_consensus
        & design_rank_negative
        & negative_majority
        & negative_medians
    )
    background = (
        reliable
        & (edges["BASE_consensus_rank"] <= K_STAR)
        & (edges["PERMUTED_consensus_rank"] <= K_STAR)
        & (edges["BASE_matched_recurrence_min_K15000"] >= 3)
        & (edges["PERMUTED_matched_recurrence_min_K15000"] >= 3)
        & ~supported
        & ~deprioritized
    )

    design_gain_columns = [
        ("BASE_ensemble_rank_SOURCE", "FULL_ensemble_rank_SOURCE"),
        ("BASE_ensemble_rank_NODE", "FULL_ensemble_rank_NODE"),
        ("PERMUTED_ensemble_rank_SOURCE", "FULL_ensemble_rank_SOURCE"),
        ("PERMUTED_ensemble_rank_NODE", "FULL_ensemble_rank_NODE"),
    ]
    insensitive = reliable.copy()
    insensitive &= (
        (edges["BASE_consensus_rank"] - edges["FULL_consensus_rank"]).abs()
        <= INSENSITIVE_RANK_BAND
    )
    insensitive &= (
        (
            edges["PERMUTED_consensus_rank"]
            - edges["FULL_consensus_rank"]
        ).abs()
        <= INSENSITIVE_RANK_BAND
    )
    for control, full in design_gain_columns:
        insensitive &= (edges[control] - edges[full]).abs() <= INSENSITIVE_RANK_BAND
    insensitive &= ~supported & ~deprioritized & ~background

    category = np.full(len(edges), "low-pH-unstable", dtype=object)
    category[insensitive.to_numpy()] = "low-pH-insensitive"
    category[background.to_numpy()] = "background-stable"
    category[deprioritized.to_numpy()] = "low-pH-deprioritized"
    category[supported.to_numpy()] = "low-pH-supported"
    edges["lowph_primary_category"] = category
    edges["lowph_supported_flag"] = supported
    edges["lowph_deprioritized_flag"] = deprioritized
    edges["background_stable_flag"] = background
    edges["lowph_insensitive_flag"] = insensitive
    edges["lowph_unstable_flag"] = category == "low-pH-unstable"
    return edges


def build_graph(edges: pd.DataFrame, weight_column: str) -> nx.DiGraph:
    graph = nx.DiGraph()
    for row in edges.itertuples(index=False):
        graph.add_edge(
            row.source,
            row.target,
            weight=float(getattr(row, weight_column)),
            candidate_id=row.candidate_id,
        )
    return graph


def tier_map(graph: nx.DiGraph) -> tuple[dict[str, str], pd.DataFrame]:
    sccs = list(nx.strongly_connected_components(graph))
    component_index = {}
    for index, component in enumerate(sccs):
        for node in component:
            component_index[node] = index
    condensation = nx.condensation(graph, sccs)
    tiers = {}
    for node in graph.nodes:
        component = component_index[node]
        in_degree = condensation.in_degree(component)
        out_degree = condensation.out_degree(component)
        if out_degree == 0:
            tier = "Tier3_terminal_response"
        elif in_degree == 0:
            tier = "Tier1_upstream_regulator"
        else:
            tier = "Tier2_intermediate_regulator"
        tiers[node] = tier

    rows = []
    for component, members in nx.get_node_attributes(
        condensation, "members"
    ).items():
        rows.append(
            {
                "scc_id": component,
                "member_count": len(members),
                "members": "|".join(sorted(members)),
                "condensation_indegree": condensation.in_degree(component),
                "condensation_outdegree": condensation.out_degree(component),
            }
        )
    return tiers, pd.DataFrame(rows).sort_values("scc_id")


def module_map(graph: nx.DiGraph) -> dict[str, int]:
    undirected = graph.to_undirected()
    if hasattr(nx.algorithms.community, "louvain_communities"):
        communities = nx.algorithms.community.louvain_communities(
            undirected, weight="weight", seed=2024
        )
    else:
        communities = nx.algorithms.community.greedy_modularity_communities(
            undirected, weight="weight"
        )
    communities = sorted(
        [sorted(community) for community in communities],
        key=lambda members: (-len(members), members[0]),
    )
    mapping = {}
    for module_id, members in enumerate(communities, start=1):
        for node in members:
            mapping[node] = module_id
    return mapping


def chain_tables(
    graph: nx.DiGraph,
    regulator_universe: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    two_hop = []
    for middle in sorted(regulator_universe & set(graph.nodes)):
        if graph.in_degree(middle) == 0 or graph.out_degree(middle) == 0:
            continue
        for upstream in sorted(graph.predecessors(middle)):
            for downstream in sorted(graph.successors(middle)):
                if upstream != downstream:
                    two_hop.append(
                        {
                            "upstream": upstream,
                            "intermediate_regulator": middle,
                            "downstream": downstream,
                        }
                    )

    three_hop = []
    regulator_edges = sorted(
        (left, right)
        for left, right in graph.edges
        if left in regulator_universe and right in regulator_universe
    )
    for left, right in regulator_edges:
        for upstream in sorted(graph.predecessors(left)):
            for downstream in sorted(graph.successors(right)):
                if len({upstream, left, right, downstream}) == 4:
                    three_hop.append(
                        {
                            "upstream": upstream,
                            "intermediate_regulator_1": left,
                            "intermediate_regulator_2": right,
                            "downstream": downstream,
                        }
                    )

    feed_forward = []
    for source, middle in regulator_edges:
        common = set(graph.successors(source)) & set(
            graph.successors(middle)
        )
        for target in sorted(common):
            feed_forward.append(
                {
                    "source_regulator": source,
                    "intermediate_regulator": middle,
                    "shared_target": target,
                }
            )

    return (
        pd.DataFrame(two_hop),
        pd.DataFrame(three_hop),
        pd.DataFrame(feed_forward),
    )


def node_metrics(
    graph: nx.DiGraph,
    nodes: list[str],
    prefix: str,
) -> pd.DataFrame:
    rows = []
    for node in nodes:
        rows.append(
            {
                "gene_id": node,
                f"{prefix}_in_degree": graph.in_degree(node)
                if node in graph
                else 0,
                f"{prefix}_out_degree": graph.out_degree(node)
                if node in graph
                else 0,
                f"{prefix}_in_strength": sum(
                    graph[source][node]["weight"]
                    for source in graph.predecessors(node)
                )
                if node in graph
                else 0.0,
                f"{prefix}_out_strength": sum(
                    graph[node][target]["weight"]
                    for target in graph.successors(node)
                )
                if node in graph
                else 0.0,
            }
        )
    return pd.DataFrame(rows)


def regulator_summary(
    edges: pd.DataFrame,
    nodes: pd.DataFrame,
    regulator_universe: set[str],
) -> pd.DataFrame:
    regulators = nodes.loc[nodes["gene_id"].isin(regulator_universe)].copy()
    category_counts = (
        edges.groupby(["source", "lowph_primary_category"])
        .size()
        .unstack(fill_value=0)
    )
    class_counts = (
        edges.groupby(["source", "reliability_class"])
        .size()
        .unstack(fill_value=0)
    )
    regulators = regulators.merge(
        category_counts,
        left_on="gene_id",
        right_index=True,
        how="left",
    ).merge(
        class_counts,
        left_on="gene_id",
        right_index=True,
        how="left",
    )
    for column in category_counts.columns.tolist() + class_counts.columns.tolist():
        regulators[column] = regulators[column].fillna(0).astype(int)

    score_columns = [
        "FULL_out_degree",
        "FULL_out_strength",
        "A_core37",
        "B_recurrent_stable",
        "low-pH-supported",
    ]
    percentile_parts = []
    for column in score_columns:
        values = regulators[column].astype(float)
        percentile_parts.append(values.rank(pct=True, method="average"))
    regulators["regulator_priority_score"] = pd.concat(
        percentile_parts, axis=1
    ).mean(axis=1)
    regulators["regulator_priority_rank"] = regulators[
        "regulator_priority_score"
    ].rank(ascending=False, method="min").astype(int)
    return regulators.sort_values(
        ["regulator_priority_rank", "gene_id"]
    )


def graphml_safe(value):
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return "" if not np.isfinite(value) else float(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value)


def export_graphml(
    graph: nx.DiGraph,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    path: Path,
) -> None:
    export = nx.DiGraph()
    node_lookup = nodes.set_index("gene_id").to_dict(orient="index")
    edge_lookup = edges.set_index(["source", "target"]).to_dict(orient="index")
    for node in graph.nodes:
        attrs = {
            key: graphml_safe(value)
            for key, value in node_lookup[node].items()
        }
        export.add_node(node, **attrs)
    key_edge_columns = [
        "candidate_id",
        "FULL_consensus_rank",
        "FULL_mean_design_W",
        "reliability_class",
        "lowph_primary_category",
        "strict_gold_exact",
        "FULL_matched_recurrence_min_K15000",
        "FULL_ensemble_Pdir_SOURCE",
        "FULL_ensemble_Pdir_NODE",
    ]
    for source, target in graph.edges:
        row = edge_lookup[(source, target)]
        attrs = {
            column: graphml_safe(row[column])
            for column in key_edge_columns
        }
        attrs["activation_repression"] = "not_inferred"
        export.add_edge(source, target, **attrs)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".graphml.partial")
    nx.write_graphml(export, temp)
    os.replace(temp, path)


def cytoscape_style(path: Path) -> None:
    content = """<?xml version="1.0" encoding="UTF-8"?>
<vizmap documentVersion="3.0">
  <visualStyle name="AD-FlowSAGE K15000">
    <network>
      <visualProperty name="NETWORK_BACKGROUND_PAINT" default="#FFFFFF"/>
    </network>
    <node>
      <visualProperty name="NODE_LABEL" default=""/>
      <visualProperty name="NODE_SHAPE" default="ELLIPSE"/>
      <visualProperty name="NODE_SIZE" default="28.0"/>
    </node>
    <edge>
      <visualProperty name="EDGE_TARGET_ARROW_SHAPE" default="DELTA"/>
      <visualProperty name="EDGE_WIDTH" default="1.0"/>
      <visualProperty name="EDGE_TRANSPARENCY" default="90"/>
    </edge>
  </visualStyle>
</vizmap>
"""
    path.write_text(content, encoding="utf-8")


def run() -> None:
    started = time.perf_counter()
    g2 = require_gate(G2_GATE, "P21_G2_PERMUTED_ALL_CANDIDATE_GRID")
    g3 = require_gate(
        G3_GATE, "P21_G3_MATCHED_K_RECURRENCE_AND_SCALE_INPUTS"
    )
    if g3.get("K_star_selected"):
        raise RuntimeError("G3 unexpectedly claims K* was already selected")

    if sha256(CANDIDATE_UNIVERSE) != EXPECTED["candidate_sha256"]:
        raise RuntimeError("Candidate-universe hash mismatch")
    if sha256(FULL_SEED) != EXPECTED["full_seed_sha256"]:
        raise RuntimeError("Full seed-ensemble hash mismatch")
    if sha256(BASE_SEED) != EXPECTED["base_seed_sha256"]:
        raise RuntimeError("Base seed-ensemble hash mismatch")

    for path in (
        FULL_CONSENSUS,
        BASE_CONSENSUS,
        PERM_CONSENSUS,
    ):
        require_parquet(path, CANDIDATE_ROWS)
    require_parquet(PERM_SEED, 10 * CANDIDATE_ROWS)

    scale = pd.read_csv(SCALE_SUMMARY)
    selected = scale.loc[
        scale["method"].eq("FULL435") & scale["K"].eq(K_STAR)
    ]
    if len(selected) != 1:
        raise RuntimeError("K*=15000 row is missing from scale summary")
    selected = selected.iloc[0]
    expected_scale = {
        "edge_count": EXPECTED["edge_count"],
        "node_count": EXPECTED["node_count"],
        "regulator_count": EXPECTED["regulator_count"],
        "target_count": EXPECTED["target_count"],
        "class_A_count": EXPECTED["class_A"],
        "class_B_count": EXPECTED["class_B"],
        "class_C_count": EXPECTED["class_C"],
    }
    for key, expected in expected_scale.items():
        if int(selected[key]) != expected:
            raise RuntimeError(f"Scale summary mismatch: {key}")

    full = load_consensus(FULL_CONSENSUS, "FULL")
    base = load_consensus(BASE_CONSENSUS, "BASE")
    perm = load_consensus(PERM_CONSENSUS, "PERMUTED")
    keys = ["candidate_id", "source", "target"]
    edges = (
        full.loc[full["FULL_consensus_rank"] <= K_STAR]
        .merge(base, on=keys, validate="one_to_one")
        .merge(perm, on=keys, validate="one_to_one")
        .sort_values("FULL_consensus_rank")
        .reset_index(drop=True)
    )
    if len(edges) != K_STAR or edges["candidate_id"].nunique() != K_STAR:
        raise RuntimeError("Final Full top-K edge table is not 15,000 unique rows")

    gold, gold_path = canonical_gold()
    edges["strict_gold_exact"] = [
        (source, target) in gold
        for source, target in edges[["source", "target"]].itertuples(
            index=False, name=None
        )
    ]
    edges = assign_reliability(edges)
    edges = add_seed_rank_evidence(edges)
    edges = assign_lowph_category(edges)

    class_counts = edges["reliability_class"].value_counts().to_dict()
    if class_counts != {
        "B_recurrent_stable": EXPECTED["class_B"],
        "C_network_expansion": EXPECTED["class_C"],
        "A_core37": EXPECTED["class_A"],
    }:
        raise RuntimeError(f"Reliability-class mismatch: {class_counts}")
    if int(edges["strict_gold_exact"].sum()) != EXPECTED["strict_gold_exact"]:
        raise RuntimeError("Strict-gold exact count mismatch")

    candidate = pd.read_csv(
        CANDIDATE_UNIVERSE,
        usecols=["source", "target"],
        dtype=str,
    )
    regulator_universe = set(candidate["source"])

    graph_full = build_graph(edges, "FULL_mean_design_W")
    base_edges = base.loc[base["BASE_consensus_rank"] <= K_STAR].copy()
    perm_edges = perm.loc[perm["PERMUTED_consensus_rank"] <= K_STAR].copy()
    graph_base = build_graph(base_edges, "BASE_mean_design_W")
    graph_perm = build_graph(perm_edges, "PERMUTED_mean_design_W")

    if graph_full.number_of_edges() != EXPECTED["edge_count"]:
        raise RuntimeError("Full graph edge count mismatch")
    if graph_full.number_of_nodes() != EXPECTED["node_count"]:
        raise RuntimeError("Full graph node count mismatch")
    if not nx.is_directed_acyclic_graph(graph_full):
        raise RuntimeError("K*=15,000 Full graph is not a DAG")

    tiers, scc = tier_map(graph_full)
    modules = module_map(graph_full)
    all_nodes = sorted(set(graph_full.nodes) | set(graph_base.nodes) | set(graph_perm.nodes))
    nodes = pd.DataFrame({"gene_id": all_nodes})
    nodes["is_candidate_regulator"] = nodes["gene_id"].isin(regulator_universe)
    nodes = nodes.merge(
        node_metrics(graph_full, all_nodes, "FULL"),
        on="gene_id",
        validate="one_to_one",
    ).merge(
        node_metrics(graph_base, all_nodes, "BASE"),
        on="gene_id",
        validate="one_to_one",
    ).merge(
        node_metrics(graph_perm, all_nodes, "PERMUTED"),
        on="gene_id",
        validate="one_to_one",
    )
    nodes["FULL_tier"] = nodes["gene_id"].map(tiers).fillna("not_in_full_network")
    nodes["FULL_module_id"] = nodes["gene_id"].map(modules).fillna(0).astype(int)
    nodes["FULL_minus_BASE_out_degree"] = (
        nodes["FULL_out_degree"] - nodes["BASE_out_degree"]
    )
    nodes["FULL_minus_PERMUTED_out_degree"] = (
        nodes["FULL_out_degree"] - nodes["PERMUTED_out_degree"]
    )
    nodes["FULL_minus_BASE_out_strength"] = (
        nodes["FULL_out_strength"] - nodes["BASE_out_strength"]
    )
    nodes["FULL_minus_PERMUTED_out_strength"] = (
        nodes["FULL_out_strength"] - nodes["PERMUTED_out_strength"]
    )
    nodes["gene_annotation_joined"] = False

    final_nodes = nodes.loc[nodes["gene_id"].isin(graph_full.nodes)].copy()
    tier_counts = final_nodes["FULL_tier"].value_counts().to_dict()
    expected_tiers = {
        "Tier1_upstream_regulator": 89,
        "Tier2_intermediate_regulator": 52,
        "Tier3_terminal_response": 578,
    }
    if tier_counts != expected_tiers:
        raise RuntimeError(
            f"Three-tier node counts do not match expected values: {tier_counts}"
        )

    two_hop, three_hop, feed_forward = chain_tables(
        graph_full, regulator_universe
    )
    if len(two_hop) != EXPECTED["two_hop"]:
        raise RuntimeError(f"Two-hop count mismatch: {len(two_hop)}")
    if len(three_hop) != EXPECTED["three_hop"]:
        raise RuntimeError(f"Three-hop count mismatch: {len(three_hop)}")
    if len(feed_forward) != EXPECTED["feed_forward"]:
        raise RuntimeError(f"Feed-forward count mismatch: {len(feed_forward)}")

    regulator = regulator_summary(
        edges, final_nodes, regulator_universe
    )

    edges["source_tier"] = edges["source"].map(tiers)
    edges["target_tier"] = edges["target"].map(tiers)
    edges["source_module_id"] = edges["source"].map(modules)
    edges["target_module_id"] = edges["target"].map(modules)
    edges["same_module"] = (
        edges["source_module_id"] == edges["target_module_id"]
    )
    edges["activation_repression"] = "not_inferred"
    edges["causal_status"] = "computational_hypothesis"

    module_rows = []
    for module_id, node_group in final_nodes.groupby("FULL_module_id"):
        module_nodes = set(node_group["gene_id"])
        internal = edges.loc[
            edges["source"].isin(module_nodes)
            & edges["target"].isin(module_nodes)
        ]
        module_rows.append(
            {
                "module_id": int(module_id),
                "node_count": len(module_nodes),
                "internal_edge_count": len(internal),
                "tier1_count": int(
                    (node_group["FULL_tier"] == "Tier1_upstream_regulator").sum()
                ),
                "tier2_count": int(
                    (node_group["FULL_tier"] == "Tier2_intermediate_regulator").sum()
                ),
                "tier3_count": int(
                    (node_group["FULL_tier"] == "Tier3_terminal_response").sum()
                ),
                "class_A_internal": int(
                    (internal["reliability_class"] == "A_core37").sum()
                ),
                "class_B_internal": int(
                    (internal["reliability_class"] == "B_recurrent_stable").sum()
                ),
                "class_C_internal": int(
                    (internal["reliability_class"] == "C_network_expansion").sum()
                ),
                "lowph_supported_internal": int(
                    (internal["lowph_primary_category"] == "low-pH-supported").sum()
                ),
                "background_stable_internal": int(
                    (internal["lowph_primary_category"] == "background-stable").sum()
                ),
                "base_internal_edge_overlap": int(
                    sum(
                        graph_base.has_edge(source, target)
                        for source, target in internal[
                            ["source", "target"]
                        ].itertuples(index=False, name=None)
                    )
                ),
                "permuted_internal_edge_overlap": int(
                    sum(
                        graph_perm.has_edge(source, target)
                        for source, target in internal[
                            ["source", "target"]
                        ].itertuples(index=False, name=None)
                    )
                ),
            }
        )
    modules_frame = pd.DataFrame(module_rows).sort_values(
        ["node_count", "module_id"], ascending=[False, True]
    )

    tier_matrix = (
        edges.groupby(["source_tier", "target_tier", "reliability_class"])
        .size()
        .rename("edge_count")
        .reset_index()
    )
    category_summary = (
        edges.groupby(["reliability_class", "lowph_primary_category"])
        .size()
        .rename("edge_count")
        .reset_index()
    )

    OUT_G5.mkdir(parents=True, exist_ok=True)
    OUT_G6.mkdir(parents=True, exist_ok=True)
    OUT_G7.mkdir(parents=True, exist_ok=True)

    write_csv(OUT_G5 / "P21_LOWPH_EDGE_CONTRIBUTION.csv", edges)
    write_csv(OUT_G5 / "P21_LOWPH_REGULATOR_CONTRIBUTION.csv", regulator)
    write_csv(OUT_G5 / "P21_LOWPH_MODULE_CONTRIBUTION.csv", modules_frame)
    write_csv(OUT_G5 / "P21_LOWPH_CATEGORY_SUMMARY.csv", category_summary)

    write_csv(
        OUT_G6 / "AD_FlowSAGE_Three_Tier_Hierarchy.csv",
        final_nodes[
            [
                "gene_id",
                "is_candidate_regulator",
                "FULL_tier",
                "FULL_module_id",
                "FULL_in_degree",
                "FULL_out_degree",
                "FULL_in_strength",
                "FULL_out_strength",
            ]
        ].sort_values(["FULL_tier", "gene_id"]),
    )
    write_csv(OUT_G6 / "AD_FlowSAGE_SCC_Condensation.csv", scc)
    write_csv(OUT_G6 / "AD_FlowSAGE_Two_Hop_Regulatory_Chains.csv", two_hop)
    write_csv(OUT_G6 / "AD_FlowSAGE_Three_Hop_Regulatory_Chains.csv", three_hop)
    write_csv(OUT_G6 / "AD_FlowSAGE_Feed_Forward_Motifs.csv", feed_forward)
    write_csv(OUT_G6 / "AD_FlowSAGE_Tier_Edge_Matrix.csv", tier_matrix)

    edge_export = edges.copy()
    node_export = final_nodes.copy()
    write_csv(OUT_G7 / "AD_FlowSAGE_Final_Stable_GRN_edges.csv", edge_export)
    write_csv(OUT_G7 / "AD_FlowSAGE_Final_Stable_GRN_nodes.csv", node_export)

    # Complete 418,488-edge weighted candidate network.
    full_complete = pq.read_table(FULL_CONSENSUS).to_pandas()
    full_complete.sort_values("consensus_rank").to_csv(
        OUT_G7 / "AD_FlowSAGE_Full_Weighted_418488.csv.gz",
        index=False,
        compression="gzip",
        float_format="%.10g",
    )

    core = edge_export.loc[
        edge_export["reliability_class"] == "A_core37"
    ].copy()
    write_csv(OUT_G7 / "AD_FlowSAGE_Core37_edges.csv", core)

    graphml_path = OUT_G7 / "AD_FlowSAGE_Final_Stable_GRN.graphml"
    export_graphml(graph_full, node_export, edge_export, graphml_path)

    core_graph = graph_full.edge_subgraph(
        list(core[["source", "target"]].itertuples(index=False, name=None))
    ).copy()
    core_nodes = node_export.loc[
        node_export["gene_id"].isin(core_graph.nodes)
    ].copy()
    core_graphml = OUT_G7 / "AD_FlowSAGE_Core37.graphml"
    export_graphml(core_graph, core_nodes, core, core_graphml)

    sif_path = OUT_G7 / "AD_FlowSAGE_Final_Stable_GRN.sif"
    with sif_path.open("w", encoding="utf-8", newline="\n") as handle:
        for source, target in edge_export[
            ["source", "target"]
        ].itertuples(index=False, name=None):
            handle.write(f"{source}\tdirected\t{target}\n")
    cytoscape_style(
        OUT_G7 / "AD_FlowSAGE_Final_Stable_GRN_Cytoscape_Style.xml"
    )

    # Read-back QA.
    loaded = nx.read_graphml(graphml_path)
    graphml_pass = (
        loaded.number_of_nodes() == graph_full.number_of_nodes()
        and loaded.number_of_edges() == graph_full.number_of_edges()
    )
    sif_lines = sum(1 for _ in sif_path.open("r", encoding="utf-8"))
    if not graphml_pass or sif_lines != K_STAR:
        raise RuntimeError("GraphML/SIF read-back QA failed")

    lowph_counts = edges["lowph_primary_category"].value_counts().to_dict()
    gate = {
        "gate": "P21_G5_G7_FINAL_NETWORK_ASSEMBLY",
        "status": "PASS_WITH_GENE_ANNOTATION_OPEN",
        "selected_K_star": K_STAR,
        "candidate_rows": CANDIDATE_ROWS,
        "final_edge_count": graph_full.number_of_edges(),
        "final_node_count": graph_full.number_of_nodes(),
        "final_regulator_count": int(
            len(set(edge_export["source"]))
        ),
        "final_target_count": int(len(set(edge_export["target"]))),
        "tier_counts": tier_counts,
        "reliability_class_counts": class_counts,
        "lowph_category_counts": lowph_counts,
        "strict_gold_exact_count": int(
            edge_export["strict_gold_exact"].sum()
        ),
        "canonical_strict_gold_path": str(gold_path),
        "canonical_strict_gold_sha256": sha256(gold_path),
        "weak_component_count": nx.number_weakly_connected_components(
            graph_full
        ),
        "is_DAG": nx.is_directed_acyclic_graph(graph_full),
        "two_hop_count": len(two_hop),
        "three_hop_count": len(three_hop),
        "feed_forward_count": len(feed_forward),
        "module_count": int(final_nodes["FULL_module_id"].nunique()),
        "graphml_readback_pass": graphml_pass,
        "sif_line_count": sif_lines,
        "core37_count": len(core),
        "gene_annotation_joined": False,
        "activation_repression_inferred": False,
        "training_performed": False,
        "new_inference_performed": False,
        "test_labels_accessed": 0,
        "runtime_seconds": time.perf_counter() - started,
    }
    write_json(OUT_G7 / "P21_G5_G7_GATE.json", gate)
    create_web_package()
    print(json.dumps(gate, indent=2, ensure_ascii=False))


def create_web_package() -> None:
    include = [
        OUT_G7 / "P21_G5_G7_GATE.json",
        OUT_G5 / "P21_LOWPH_CATEGORY_SUMMARY.csv",
        OUT_G5 / "P21_LOWPH_REGULATOR_CONTRIBUTION.csv",
        OUT_G5 / "P21_LOWPH_MODULE_CONTRIBUTION.csv",
        OUT_G6 / "AD_FlowSAGE_Tier_Edge_Matrix.csv",
        OUT_G6 / "AD_FlowSAGE_SCC_Condensation.csv",
        OUT_G7 / "AD_FlowSAGE_Final_Stable_GRN_edges.csv",
        OUT_G7 / "AD_FlowSAGE_Final_Stable_GRN_nodes.csv",
        OUT_G7 / "AD_FlowSAGE_Final_Stable_GRN.graphml",
        OUT_G7 / "AD_FlowSAGE_Core37_edges.csv",
    ]
    missing = [str(path) for path in include if not path.is_file()]
    if missing:
        raise RuntimeError("Missing web-package files:\n" + "\n".join(missing))
    manifest = pd.DataFrame(
        [
            {
                "file_name": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in include
        ]
    )
    manifest_path = OUT_G7 / "P21_G4_G7_WEB_MANIFEST_SHA256.csv"
    write_csv(manifest_path, manifest)
    include.append(manifest_path)

    HANDOFF.mkdir(parents=True, exist_ok=True)
    if WEB_ZIP.is_file():
        WEB_ZIP.unlink()
    with zipfile.ZipFile(
        WEB_ZIP, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in include:
            archive.write(path, path.name)
    print(f"Created: {WEB_ZIP}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "package"))
    args = parser.parse_args()
    if args.command == "run":
        run()
    else:
        create_web_package()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
