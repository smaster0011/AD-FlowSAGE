from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch

from .config import ADFlowSAGEV2TorchConfig
from .data import edge_tensor, heldout_unordered_pairs, load_feature_matrix
from .losses import combined_loss_components, formal_direction_mask
from .model import ADFlowSAGEV2Torch


def manifest_paths(manifest_csv: str | Path) -> dict[str, Path]:
    df = pd.read_csv(manifest_csv)
    paths = {}
    for row in df.itertuples(index=False):
        paths[str(row.role)] = Path(str(row.absolute_path))
    return paths


def canonical_dryrun(manifest_csv: str | Path, output_dir: str | Path, seed: int = 2024, hidden_dim: int = 16, topk_per_source: int = 2) -> dict:
    torch.manual_seed(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = manifest_paths(manifest_csv)
    nodes, x = load_feature_matrix(str(paths["formal_435_feature_matrix"]))
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    split = pd.read_csv(paths["formal_split_v3"])
    c_aug = pd.read_csv(paths["formal_augmentation_candidate_space"])
    train_rows = split[split["split"].eq("train")].copy()
    train_pos = train_rows[train_rows["label"].eq(1)].copy()
    train_neg = train_rows[train_rows["label"].eq(0)].copy()
    heldout = split[split["split"].isin(["validation", "test"])].copy()
    train_edges = edge_tensor(train_pos, node_to_idx)
    supervision = pd.concat([train_pos, train_neg], ignore_index=True)
    candidate_edges = edge_tensor(supervision, node_to_idx)
    augmentation_edges = edge_tensor(c_aug, node_to_idx)
    heldout_pairs = heldout_unordered_pairs(heldout, node_to_idx)
    regulator_sources = sorted({node_to_idx[str(src)] for src in c_aug["source"].astype(str).unique() if str(src) in node_to_idx})
    model = ADFlowSAGEV2Torch(ADFlowSAGEV2TorchConfig(input_dim=x.shape[1], hidden_dim=hidden_dim, topk_per_source=topk_per_source))
    model.eval()
    out = model(x, candidate_edges, train_edges, augmentation_edges, heldout_pairs, regulator_sources)
    labels = torch.tensor(supervision["label"].to_numpy("float32"))
    direction_evaluable = torch.tensor(supervision["direction_evaluable"].fillna(False).astype(bool).to_numpy("float32"))
    bidirectional = torch.tensor(supervision["is_bidirectional_gold_pair"].fillna(False).astype(bool).to_numpy("float32"))
    direction_labels = labels.clone()
    components = combined_loss_components(
        out["s1"],
        labels,
        out["direction_logit"],
        direction_labels,
        direction_evaluable,
        bidirectional,
        out["p0"],
        out["p1"],
        direction_weight=model.config.direction_loss_weight,
        consistency_weight=model.config.consistency_weight,
    )
    total_loss = components["total_loss"]
    total_loss.backward()
    grad_rows = []
    finite_grad_count = 0
    nonzero_grad_count = 0
    grad_param_count = 0
    for name, param in model.named_parameters():
        has_grad = param.grad is not None
        finite = bool(has_grad and torch.isfinite(param.grad).all())
        nonzero = bool(has_grad and float(param.grad.abs().sum()) > 0.0)
        grad_param_count += int(has_grad)
        finite_grad_count += int(finite)
        nonzero_grad_count += int(nonzero)
        grad_rows.append({"parameter": name, "has_grad": has_grad, "finite": finite, "nonzero": nonzero, "abs_grad_sum": float(param.grad.abs().sum()) if has_grad else 0.0})
    pd.DataFrame(grad_rows).to_csv(out_dir / "13_P12R1O_GRADIENT_AUDIT.csv", index=False)
    pd.DataFrame(out["persistent_graph_audit"]).to_csv(out_dir / "05_P12R1O_AUGMENTATION_PER_SOURCE_AUDIT.csv", index=False)
    graph_rows = [tuple(map(int, row)) for row in out["persistent_graph_edges"].detach().cpu().tolist()]
    self_loops = sum(1 for s, t in graph_rows if s == t)
    duplicate_count = len(graph_rows) - len(set(graph_rows))
    heldout_overlap = sum(1 for s, t in graph_rows if tuple(sorted((s, t))) in heldout_pairs)
    selected_aug = [edge for edge in graph_rows if edge not in {tuple(map(int, r)) for r in train_edges.tolist()}]
    checkpoint_path = out_dir / "p12r1o_checkpoint_roundtrip.pt"
    torch.save(model.state_dict(), checkpoint_path)
    clone = ADFlowSAGEV2Torch(model.config)
    clone.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    clone.eval()
    with torch.no_grad():
        repeat = clone(x, candidate_edges, train_edges, augmentation_edges, heldout_pairs, regulator_sources)
    checkpoint_identical = bool(torch.allclose(out["directed_score"].detach(), repeat["directed_score"], atol=0.0, rtol=0.0))
    pd.DataFrame([{"checkpoint_path": str(checkpoint_path), "directed_score_identical": checkpoint_identical}]).to_csv(out_dir / "14_P12R1O_CHECKPOINT_ROUNDTRIP.csv", index=False)
    mask = formal_direction_mask(direction_evaluable, bidirectional)
    summary = {
        "node_count": len(nodes),
        "feature_count": int(x.shape[1]),
        "train_positive_backbone_count": int(train_edges.shape[0]),
        "train_negative_supervision_count": int(len(train_neg)),
        "heldout_unordered_pair_count": int(len(heldout_pairs)),
        "C_augmentation_candidate_count": int(augmentation_edges.shape[0]),
        "selected_augmentation_count": int(len(selected_aug)),
        "selected_source_count": int(sum(1 for row in out["persistent_graph_audit"] if row["selected_count"] > 0)),
        "evaluated_source_count": int(len(out["persistent_graph_audit"])),
        "persistent_graph_edge_count": int(len(graph_rows)),
        "duplicate_count": int(duplicate_count),
        "self_loop_count": int(self_loops),
        "heldout_overlap_count": int(heldout_overlap),
        "edge_supervised_count": int(components["edge_supervised_count"]),
        "direction_supervised_count": int(components["direction_supervised_count"]),
        "total_loss": float(total_loss.detach()),
        "gradient_bearing_parameter_count": int(grad_param_count),
        "finite_gradient_parameter_count": int(finite_grad_count),
        "nonzero_gradient_parameter_count": int(nonzero_grad_count),
        "optimizer_steps": int(model.optimizer_steps),
        "models_trained": bool(model.models_trained),
        "validation_test_metrics_calculated": False,
        "checkpoint_roundtrip_identical": checkpoint_identical,
        "all_159_sources_evaluated_for_TopK": len(out["persistent_graph_audit"]) == 159,
        "all_773_train_positive_edges_present_once": all(graph_rows.count(tuple(map(int, r))) == 1 for r in train_edges.tolist()),
        "augmentation_subset_of_C_augmentation": all(edge in {tuple(map(int, r)) for r in augmentation_edges.tolist()} for edge in selected_aug),
        "heldout_positive_negative_pairs_excluded": heldout_overlap == 0,
        "combined_loss_backward_pass": bool(torch.isfinite(total_loss.detach()) and total_loss.grad_fn is not None),
        "all_required_gradients_finite": finite_grad_count == grad_param_count and grad_param_count > 0,
        "required_nonzero_gradients": nonzero_grad_count > 0,
        "flow_call_count": int(model.flow_call_count),
        "attention_call_count": int(model.attention_call_count),
        "refinement_call_count": int(model.refinement_call_count),
    }
    (out_dir / "canonical_dryrun_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame([summary]).to_csv(out_dir / "11_P12R1O_CANONICAL_DRYRUN_SUMMARY.csv", index=False)
    tensor_rows = []
    for key in ["H0", "H1", "E0", "s0", "p0", "E1", "s1", "p1", "Pdir", "W", "aggregate"]:
        arr = out[key].detach()
        tensor_rows.append({"tensor": key, "shape": "x".join(map(str, arr.shape)), "finite": bool(torch.isfinite(arr).all()), "min": float(arr.min()), "max": float(arr.max())})
    pd.DataFrame(tensor_rows).to_csv(out_dir / "12_P12R1O_CANONICAL_DRYRUN_TENSORS.csv", index=False)
    return {"summary": summary, "outputs": out, "loss_components": components, "supervision": supervision}
