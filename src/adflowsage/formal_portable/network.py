from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import networkx as nx
import pandas as pd

from .common import sha256, write_json


def classify_reliability(frame: pd.DataFrame) -> pd.Series:
    both = (frame["SOURCE_top5_count"] >= 3) & (frame["NODE_top5_count"] >= 3)
    one = (frame["SOURCE_top5_count"] >= 3) | (frame["NODE_top5_count"] >= 3)
    return pd.Series("C", index=frame.index).mask(one, "B").mask(both, "A")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validate or reproduce the frozen K*=15,000 network")
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-root", required=True)
    p.add_argument("--validate-only", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    root = Path(args.data_root).resolve(strict=True)
    network = root / "05_predictions_and_network" / "stable_network_15000_edges.csv"
    core = root / "05_predictions_and_network" / "Core37.csv"
    lowph = root / "05_predictions_and_network" / "lowph_supported_relations_2003.csv"
    graphml = root / "05_predictions_and_network" / "stable_network.graphml"
    sif = root / "05_predictions_and_network" / "stable_network.sif"
    for path in (network, core, lowph, graphml, sif):
        if not path.is_file():
            raise FileNotFoundError(path)
    frame = pd.read_csv(network)
    if len(frame) != 15_000 or len(pd.read_csv(core)) != 37 or len(pd.read_csv(lowph)) != 2_003:
        raise ValueError("frozen K*, Core37, or low-pH count mismatch")
    receipt_data = {
        "status": "PASS_FROZEN_VALIDATION" if args.validate_only else "PASS_REPRODUCED",
        "selection_rule": "K*=15000 frozen scale decision; values are validated, not reselected",
        "k_star": 15_000,
        "core37_rows": 37,
        "lowph_supported_rows": 2_003,
        "hashes": {path.name: sha256(path) for path in (network, core, lowph, graphml, sif)},
    }
    output = Path(args.output_root)
    output.mkdir(parents=True, exist_ok=True)
    if not args.validate_only:
        for path in (network, core, lowph):
            shutil.copy2(path, output / path.name)
        graph = nx.from_pandas_edgelist(frame, "source", "target", edge_attr=True, create_using=nx.DiGraph)
        nx.write_graphml(graph, output / "stable_network.graphml")
        frame[["source", "target"]].assign(interaction="directed").loc[:, ["source", "interaction", "target"]].to_csv(output / "stable_network.sif", sep="\t", header=False, index=False)
    receipt = write_json(output / "network_receipt.json", receipt_data)
    print(json.dumps({"receipt": str(receipt.resolve()), **receipt_data}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
