from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .common import sha256, write_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render exploratory summaries of released source tables; this does not reconstruct manuscript figures")
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args(argv)
    source = Path(args.source_dir).resolve(strict=True)
    output = Path(args.output_root)
    output.mkdir(parents=True, exist_ok=True)
    rendered = []
    for csv_path in sorted(source.glob("*.csv"))[:6]:
        frame = pd.read_csv(csv_path)
        numeric = frame.select_dtypes(include="number")
        if numeric.empty:
            continue
        values = numeric.mean().head(10)
        fig, axis = plt.subplots(figsize=(8, 4.5))
        values.plot(kind="bar", ax=axis, color="#2878B5")
        axis.set_title(f"Exploratory source-data summary: {csv_path.stem}")
        fig.tight_layout()
        target = output / f"source_summary_{csv_path.stem}.png"
        fig.savefig(target, dpi=180)
        plt.close(fig)
        rendered.append({"source": csv_path.name, "source_sha256": sha256(csv_path), "output": target.name})
    receipt_data = {"status": "PASS", "manuscript_figure_reconstruction": False, "outputs": rendered}
    receipt = write_json(output / "source_summary_receipt.json", receipt_data)
    print(json.dumps({"receipt": str(receipt.resolve()), **receipt_data}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
