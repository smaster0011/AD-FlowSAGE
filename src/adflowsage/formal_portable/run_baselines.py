from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from . import ThirdPartyDependencyUnavailable
from .common import feature_path, load_fold_inputs, write_json


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Portable baseline runner")
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-root", required=True)
    p.add_argument("--design", required=True, choices=["SOURCE", "NODE"])
    p.add_argument("--fold", required=True, type=int, choices=range(5))
    p.add_argument("--seed", required=True, type=int, choices=range(2024, 2029))
    p.add_argument("--method", required=True, choices=["Pearson", "GENIE3", "GCLinkAdapted", "GRANetAdapted"])
    p.add_argument("--feature-mode", default="Expr293", choices=["Expr293", "Base412", "Full435"])
    p.add_argument("--depth", type=int, default=0)
    p.add_argument("--ablation", default="BASELINE")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--tiny-fit", action="store_true")
    return p


def _expression(data_root: str | Path) -> tuple[list[str], np.ndarray]:
    frame = pd.read_csv(feature_path(data_root, "Expr293"))
    return frame.iloc[:, 0].astype(str).tolist(), frame.iloc[:, 1:].to_numpy(float)


def _pearson(args: argparse.Namespace) -> dict:
    fold = load_fold_inputs(args.data_root, args.design, args.fold, args.seed, "Expr293")
    nodes, matrix = _expression(args.data_root)
    edges = fold.validation_edges[: min(32, len(fold.validation_edges))].numpy()
    scores = [float(np.corrcoef(matrix[s], matrix[t])[0, 1]) for s, t in edges]
    return {"status": "PASS", "method": "Pearson", "scored_edges": len(scores), "score_min": min(scores), "score_max": max(scores), "nodes": len(nodes)}


def _genie3(args: argparse.Namespace) -> dict:
    nodes, matrix = _expression(args.data_root)
    x = matrix[:64, : min(16, matrix.shape[1])]
    target = matrix[:64, min(16, matrix.shape[1] - 1)]
    model = ExtraTreesRegressor(n_estimators=8, max_depth=3, random_state=args.seed, n_jobs=1)
    model.fit(x, target)
    return {"status": "PASS", "method": "GENIE3", "tiny_fit_rows": int(x.shape[0]), "tiny_fit_features": int(x.shape[1]), "importance_sum": float(model.feature_importances_.sum()), "nodes": len(nodes)}


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.method in {"GCLinkAdapted", "GRANetAdapted"}:
        raise ThirdPartyDependencyUnavailable(
            f"{args.method} was selected, but its third-party implementation is not redistributed; see THIRD_PARTY_METADATA_REQUIRED.md"
        )
    result = _pearson(args) if args.method == "Pearson" else _genie3(args)
    receipt = write_json(Path(args.output_root) / f"{args.method.lower()}_receipt.json", result)
    print(json.dumps({"receipt": str(receipt.resolve()), **result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
