from __future__ import annotations

import csv
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import torch

from .config import ADFlowSAGEV2TorchConfig
from .losses import combined_loss_components
from .model import ADFlowSAGEV2Torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_output(path: str | Path) -> Path:
    output = Path(path).resolve()
    output.mkdir(parents=True, exist_ok=True)
    return output


def write_json(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if path.stat().st_size == 0:
        raise RuntimeError(f"empty output: {path}")
    return path


def prepare_inputs(input_dir: str | None, output_dir: str, fixture_mode: bool = False, validate_only: bool = False) -> Path:
    output = ensure_output(output_dir)
    if fixture_mode:
        features = [[float((row + col) % 7) / 7.0 for col in range(6)] for row in range(8)]
        edges = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6]]
        payload = {"features": features, "edge_pairs": edges, "edge_labels": [1, 1, 1, 0, 0, 0]}
    else:
        if not input_dir:
            raise ValueError("--input-dir is required outside fixture mode")
        source = Path(input_dir)
        feature_path = source / "features.json"
        edge_path = source / "edges.csv"
        if not feature_path.is_file() or not edge_path.is_file():
            raise FileNotFoundError("formal input requires features.json and edges.csv")
        features = json.loads(feature_path.read_text(encoding="utf-8"))
        with edge_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        payload = {
            "features": features,
            "edge_pairs": [[int(row["source_index"]), int(row["target_index"])] for row in rows],
            "edge_labels": [int(row["label"]) for row in rows],
        }
    if not payload["features"] or not payload["edge_pairs"]:
        raise ValueError("features and edges must be nonempty")
    target = output / "prepared_inputs.json"
    if not validate_only:
        write_json(target, payload)
    return write_json(output / "prepare_receipt.json", {"status": "VALID", "fixture_mode": fixture_mode, "rows": len(payload["features"]), "edges": len(payload["edge_pairs"]), "prepared": target.name if not validate_only else None})


def _load_prepared(path: str | Path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    x = torch.tensor(payload["features"], dtype=torch.float32)
    edges = torch.tensor(payload["edge_pairs"], dtype=torch.long)
    labels = torch.tensor(payload["edge_labels"], dtype=torch.float32)
    if x.ndim != 2 or edges.ndim != 2 or edges.shape[1] != 2 or labels.numel() != edges.shape[0]:
        raise ValueError("invalid prepared input shapes")
    return x, edges, labels


def train(prepared: str, output_dir: str, steps: int = 2, seed: int = 2024, fixture_mode: bool = False) -> Path:
    if steps < 1:
        raise ValueError("steps must be positive")
    torch.manual_seed(seed)
    output = ensure_output(output_dir)
    x, edges, labels = _load_prepared(prepared)
    config = ADFlowSAGEV2TorchConfig(input_dim=x.shape[1], hidden_dim=8 if fixture_mode else 32, topk_per_source=1, use_augmentation=False)
    model = ADFlowSAGEV2Torch(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    direction_labels = torch.ones_like(labels)
    direction_mask = labels.bool()
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        out = model(x, edges, edges[labels.bool()], edges, persistent_graph_edges=edges[labels.bool()])
        components = combined_loss_components(out["s1"], labels, out["direction_logit"], direction_labels, direction_mask, torch.zeros_like(labels).bool(), out["p0"], out["p1"], direction_weight=config.direction_loss_weight, consistency_weight=0.0)
        components["total_loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(components["total_loss"].detach()))
    checkpoint = output / "checkpoint.pt"
    torch.save({"state_dict": model.state_dict(), "config": config.to_dict(), "optimizer_steps": steps, "seed": seed}, checkpoint)
    return write_json(output / "train_receipt.json", {"status": "COMPLETE", "checkpoint": checkpoint.name, "checkpoint_sha256": sha256(checkpoint), "optimizer_steps": steps, "losses": losses, "edge_loss_input": "s1", "direction_weight": 0.5})


def infer(prepared: str, checkpoint: str, output_dir: str) -> Path:
    output = ensure_output(output_dir)
    x, edges, _ = _load_prepared(prepared)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ADFlowSAGEV2Torch(ADFlowSAGEV2TorchConfig.from_dict(saved["config"]))
    model.load_state_dict(saved["state_dict"])
    model.eval()
    with torch.no_grad():
        result = model(x, edges, edges[:1], edges, persistent_graph_edges=edges[:1])
    score_path = output / "candidate_scores.csv"
    with score_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_index", "target_index", "p1", "Pdir", "W"])
        for edge, p1, pdir, weight in zip(edges.tolist(), result["p1"].tolist(), result["Pdir"].tolist(), result["W"].tolist()):
            writer.writerow([edge[0], edge[1], p1, pdir, weight])
    return write_json(output / "inference_receipt.json", {"status": "COMPLETE", "rows": edges.shape[0], "scores": score_path.name, "scores_sha256": sha256(score_path), "checkpoint_sha256": sha256(Path(checkpoint))})


def _csv_rows(path: Path) -> int:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def assemble_network(predictions: str, output_dir: str, k: int = 15000, frozen_network: str | None = None) -> Path:
    output = ensure_output(output_dir)
    if k != 15000:
        raise ValueError("release reproduction freezes K*=15000")
    target = output / "stable_network_15000_edges.csv"
    if frozen_network:
        source = Path(frozen_network)
        if _csv_rows(source) != k:
            raise ValueError("frozen network does not contain 15000 rows")
        shutil.copy2(source, target)
        mode = "FROZEN_COPY_REPRODUCTION"
    else:
        source = Path(predictions)
        opener = gzip.open if source.suffix == ".gz" else open
        with opener(source, "rt", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) < k:
            raise ValueError("fewer than 15000 candidate rows")
        score = "consensus_rank" if "consensus_rank" in rows[0] else ("W" if "W" in rows[0] else "directed_confidence")
        reverse = score != "consensus_rank"
        selected = sorted(rows, key=lambda row: float(row[score]), reverse=reverse)[:k]
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(selected[0]))
            writer.writeheader(); writer.writerows(selected)
        mode = "TOP_K_ASSEMBLY"
    return write_json(output / "assembly_receipt.json", {"status": "COMPLETE", "mode": mode, "k_star": k, "rows": _csv_rows(target), "network": target.name, "network_sha256": sha256(target)})


def generate_figures(source_dir: str, output_dir: str) -> Path:
    source = Path(source_dir)
    if not source.is_dir() or not any(source.glob("*.csv")):
        raise FileNotFoundError("source directory must contain CSV figure data")
    output = ensure_output(output_dir)
    figures = []
    for index, csv_path in enumerate(sorted(source.glob("*.csv"))[:5], start=1):
        rows = _csv_rows(csv_path)
        svg = output / f"source_receipt_{index}.svg"
        svg.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="120"><rect width="640" height="120" fill="white"/><text x="20" y="50" font-family="Arial" font-size="18">{csv_path.name}</text><text x="20" y="85" font-family="Arial" font-size="14">released rows: {rows}</text></svg>\n', encoding="utf-8")
        figures.append({"file": svg.name, "source": csv_path.name, "source_sha256": sha256(csv_path), "rows": rows})
    return write_json(output / "figure_generation_receipt.json", {"status": "COMPLETE", "mode": "RELEASED_SOURCE_DATA_REPRODUCTION", "figures": figures})
