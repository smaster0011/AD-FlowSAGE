from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from adflowsage.config import ADFlowSAGEV2TorchConfig
from adflowsage.model import ADFlowSAGEV2Torch

from .common import candidate_universe, feature_path, load_fold_inputs, sha256, write_json


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Portable formal candidate inference")
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-root", required=True)
    p.add_argument("--checkpoint", action="append", required=True, help="Explicit checkpoint path; repeat for an ensemble")
    p.add_argument("--design", required=True, choices=["SOURCE", "NODE"])
    p.add_argument("--fold", required=True, type=int, choices=range(5))
    p.add_argument("--seed", required=True, type=int, choices=range(2024, 2029))
    p.add_argument("--method", default="ADFlowSAGE")
    p.add_argument("--feature-mode", default="Full435", choices=["Full435", "Base412", "Expr293", "PermutedLowPH435"])
    p.add_argument("--depth", default=1, type=int, choices=range(4))
    p.add_argument("--ablation", default="FULL")
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--subset-size", type=int, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    fold = load_fold_inputs(args.data_root, args.design, args.fold, args.seed, args.feature_mode)
    genes, pairs = candidate_universe(args.data_root)
    if args.subset_size is not None:
        if args.subset_size < 1 or args.subset_size > len(pairs):
            raise ValueError("subset-size must be between 1 and 418488")
        pairs = pairs[: args.subset_size]
    checkpoints = [Path(value).resolve(strict=True) for value in args.checkpoint]
    models = []
    for checkpoint in checkpoints:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = ADFlowSAGEV2TorchConfig.from_dict(payload["config"])
        if config.input_dim != fold.x.shape[1]:
            raise ValueError(f"checkpoint input_dim {config.input_dim} != feature width {fold.x.shape[1]}")
        model = ADFlowSAGEV2Torch(config)
        model.load_state_dict(payload["state_dict"], strict=True)
        model.eval()
        models.append(model)
    rows = []
    for start in range(0, len(pairs), args.batch_size):
        batch_pairs = pairs[start : start + args.batch_size]
        edges = torch.tensor(batch_pairs, dtype=torch.long)
        outputs = []
        with torch.no_grad():
            for model in models:
                outputs.append(model(fold.x, edges, fold.train_edges, fold.augmentation_edges, fold.heldout_pairs, fold.regulator_indices))
        p1 = torch.stack([value["p1"] for value in outputs]).mean(0)
        pdir = torch.stack([value["Pdir"] for value in outputs]).mean(0)
        weight = torch.stack([value["W"] for value in outputs]).mean(0)
        for (source, target), pe, pdirection, w in zip(batch_pairs, p1.tolist(), pdir.tolist(), weight.tolist()):
            rows.append({"source": genes[source], "target": genes[target], "p1": pe, "Pdir": pdirection, "W": w})
    output = Path(args.output_root)
    output.mkdir(parents=True, exist_ok=True)
    predictions = output / "candidate_predictions.csv"
    pd.DataFrame(rows).to_csv(predictions, index=False)
    receipt_data = {
        "status": "PASS_SUBSET_INFERENCE" if args.subset_size is not None else "FORMAL_INFERENCE_COMPLETE",
        "candidate_universe_count": 418_488,
        "rows_written": len(rows),
        "used_test_labels": False,
        "score_fields": ["p1", "Pdir", "W"],
        "feature_sha256": sha256(feature_path(args.data_root, args.feature_mode)),
        "checkpoint_sha256": [sha256(path) for path in checkpoints],
        "predictions_sha256": sha256(predictions),
    }
    receipt = write_json(output / "candidate_inference_receipt.json", receipt_data)
    print(json.dumps({"receipt": str(receipt.resolve()), **receipt_data}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
