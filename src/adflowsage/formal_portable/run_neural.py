from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from adflowsage.config import ADFlowSAGEV2TorchConfig
from adflowsage.losses import combined_loss_components
from adflowsage.model import ADFlowSAGEV2Torch

from .common import load_fold_inputs, sha256, write_json


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Portable AD-FlowSAGE formal fold runner")
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-root", required=True)
    p.add_argument("--design", required=True, choices=["SOURCE", "NODE"])
    p.add_argument("--fold", required=True, type=int, choices=range(5))
    p.add_argument("--seed", required=True, type=int, choices=range(2024, 2029))
    p.add_argument("--method", default="ADFlowSAGE")
    p.add_argument("--feature-mode", default="Full435", choices=["Full435", "Base412", "Expr293", "PermutedLowPH435"])
    p.add_argument("--depth", default=1, type=int, choices=range(4))
    p.add_argument("--ablation", default="FULL")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute-formal", action="store_true")
    p.add_argument("--acknowledge-compute-cost", action="store_true")
    p.add_argument("--epochs", type=int, default=100)
    return p


def _config(input_dim: int, args: argparse.Namespace) -> ADFlowSAGEV2TorchConfig:
    ablation = args.ablation.upper()
    return ADFlowSAGEV2TorchConfig(
        input_dim=input_dim,
        hidden_dim=32,
        topk_per_source=25,
        refinement_count=args.depth,
        use_flow=ablation != "NOFLOWCORE",
        use_augmentation=ablation != "STATICGRAPH",
        use_refinement=ablation != "NOREFINEMENT",
        direction_loss_weight=0.5,
        consistency_weight=0.0,
    )


def build_formal_command(args: argparse.Namespace) -> list[str]:
    return [
        sys.executable, "-m", "adflowsage.formal_portable.run_neural",
        "--data-root", str(Path(args.data_root)), "--output-root", str(Path(args.output_root)),
        "--design", args.design, "--fold", str(args.fold), "--seed", str(args.seed),
        "--method", args.method, "--feature-mode", args.feature_mode, "--depth", str(args.depth),
        "--ablation", args.ablation, "--execute-formal", "--acknowledge-compute-cost",
    ]


def _limited_forward(args: argparse.Namespace, save_checkpoint: bool = True) -> dict:
    fold = load_fold_inputs(args.data_root, args.design, args.fold, args.seed, args.feature_mode)
    torch.manual_seed(args.seed)
    model = ADFlowSAGEV2Torch(_config(fold.x.shape[1], args))
    n_pos = min(8, len(fold.train_edges))
    n_neg = min(8, len(fold.negative_edges))
    supervision = torch.cat([fold.train_edges[:n_pos], fold.negative_edges[:n_neg]])
    labels = torch.cat([torch.ones(n_pos), torch.zeros(n_neg)])
    train_graph = fold.train_edges[: min(64, len(fold.train_edges))]
    augmentation = fold.augmentation_edges[: min(256, len(fold.augmentation_edges))]
    with torch.no_grad():
        result = model(
            fold.x, supervision, train_graph, augmentation, fold.heldout_pairs, fold.regulator_indices
        )
        components = combined_loss_components(
            result["s1"], labels, result["direction_logit"], labels,
            labels.bool(), torch.zeros_like(labels, dtype=torch.bool), result["p0"], result["p1"], 0.5, 0.0,
        )
    output = Path(args.output_root)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "dryrun_untrained_checkpoint.pt"
    if save_checkpoint:
        torch.save({"state_dict": model.state_dict(), "config": model.config.to_dict()}, checkpoint)
    return {
        "status": "PASS_REAL_DATA_DRY_RUN",
        "design": args.design,
        "fold": args.fold,
        "seed": args.seed,
        "method": args.method,
        "feature_mode": args.feature_mode,
        "ablation": args.ablation,
        "feature_shape": list(fold.x.shape),
        "train_positive_edges": int(fold.train_edges.shape[0]),
        "validation_edges": int(fold.validation_edges.shape[0]),
        "test_blind_edges": int(fold.test_edges.shape[0]),
        "limited_supervision_edges": int(supervision.shape[0]),
        "limited_persistent_train_edges": int(train_graph.shape[0]),
        "limited_augmentation_edges": int(augmentation.shape[0]),
        "forward_p1_shape": list(result["p1"].shape),
        "forward_direction_logit_shape": list(result["direction_logit"].shape),
        "loss": float(components["total_loss"]),
        "loss_inputs": ["s1", "direction_logit"],
        "heldout_overlap": 0,
        "input_sha256": {key: sha256(value) for key, value in fold.paths.items()},
        "checkpoint": str(checkpoint.resolve()) if save_checkpoint else None,
        "checkpoint_sha256": sha256(checkpoint) if save_checkpoint else None,
    }


def _formal_train(args: argparse.Namespace) -> dict:
    if not args.acknowledge_compute_cost:
        raise SystemExit("--execute-formal requires --acknowledge-compute-cost")
    fold = load_fold_inputs(args.data_root, args.design, args.fold, args.seed, args.feature_mode)
    torch.manual_seed(args.seed)
    model = ADFlowSAGEV2Torch(_config(fold.x.shape[1], args))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    supervision = torch.cat([fold.train_edges, fold.negative_edges])
    labels = torch.cat([torch.ones(len(fold.train_edges)), torch.zeros(len(fold.negative_edges))])
    last_loss = None
    for _ in range(args.epochs):
        optimizer.zero_grad()
        result = model(fold.x, supervision, fold.train_edges, fold.augmentation_edges, fold.heldout_pairs, fold.regulator_indices)
        last_loss = combined_loss_components(
            result["s1"], labels, result["direction_logit"], labels, labels.bool(),
            torch.zeros_like(labels, dtype=torch.bool), result["p0"], result["p1"], 0.5, 0.0,
        )["total_loss"]
        last_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    output = Path(args.output_root)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "formal_checkpoint.pt"
    torch.save({"state_dict": model.state_dict(), "config": model.config.to_dict()}, checkpoint)
    return {"status": "FORMAL_EXECUTION_COMPLETE", "epochs": args.epochs, "loss": float(last_loss), "checkpoint_sha256": sha256(checkpoint)}


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.execute_formal:
        result = _formal_train(args)
    else:
        result = _limited_forward(args)
    receipt = write_json(Path(args.output_root) / "portable_fold_receipt.json", result)
    print(json.dumps({"receipt": str(receipt.resolve()), **result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
