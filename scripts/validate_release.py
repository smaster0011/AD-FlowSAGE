from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path


TEXT_SUFFIXES = {".md", ".txt", ".toml", ".py", ".yml", ".yaml"}
FORBIDDEN = {
    "obsolete_outer_holdout": re.compile("test" + r"[_ -]?blind", re.I),
    "internal_phase": re.compile(r"\bP0[456](?:[A-Z0-9]*)?\b", re.I),
    "internal_route": re.compile(r"\bP" + "25" + r"(?:[A-Z0-9]*)?\b", re.I),
    "historical_diagnostic": re.compile("historical" + " diagnostic", re.I),
    "old_core": re.compile(r"\bCore" + "37" + r"\b", re.I),
    "old_node_count": re.compile(r"\b" + "7" + "19" + r"\b"),
    "old_edge_count": re.compile(r"\b" + "20" + "03" + r"\b"),
}
IGNORED_DIRS = {".git", ".pytest_cache", "__pycache__", "output", "adflowsage.egg-info", ".venv"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def released_files(root: Path) -> dict[str, Path]:
    files = {}
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if not path.is_file() or any(part in IGNORED_DIRS for part in rel.parts):
            continue
        if rel.as_posix() in {"release_manifest.csv", "SHA256SUMS"}:
            continue
        files[rel.as_posix()] = path
    return files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = Path(args.release_root).resolve()

    manifest_path = root / "release_manifest.csv"
    sums_path = root / "SHA256SUMS"
    assert manifest_path.is_file() and sums_path.is_file()
    rows = list(csv.DictReader(manifest_path.open(encoding="utf-8")))
    manifest = {row["path"]: row["sha256"] for row in rows}
    actual = released_files(root)
    assert set(manifest) == set(actual)
    assert all(digest(actual[path]) == expected for path, expected in manifest.items())
    sums = dict(line.strip().split("  ", 1)[::-1] for line in sums_path.read_text(encoding="utf-8").splitlines() if line.strip())
    assert sums == manifest

    names = [path.lower() for path in actual]
    assert not any("_".join(("test", "blind")) in name for name in names)
    assert not (root / "src/adflowsage/protocol_assets").exists()
    assert not (root / "src/adflowsage/formal_portable").exists()
    assert not (root / "src/baseline_wrappers").exists()

    hits = []
    for rel, path in actual.items():
        if path.suffix.lower() not in TEXT_SUFFIXES or rel == "CHANGELOG.md":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        hits.extend((rel, label) for label, pattern in FORBIDDEN.items() if pattern.search(text))
    assert not hits, hits

    positives = list((root / "data_splits").glob("*/positive_edges/*.csv"))
    assert len(positives) == 20
    assert sum(sum(1 for _ in csv.DictReader(path.open(encoding="utf-8"))) for path in positives) == 9550
    canonical = root / "data_splits/canonical_reference_cc0.csv"
    assert sum(1 for _ in csv.DictReader(canonical.open(encoding="utf-8"))) == 1104
    assert digest(canonical) == "53914f12b99e7fc6aa99eaf32cb5ad0e6a2b1295f38cd449d125a6e9e0bf2348"

    quick = (root / "examples/quickstart_adflowsage/run_example.py").read_text(encoding="utf-8")
    assert "from adflowsage.model import ADFlowSAGEV2Torch" in quick
    assert "from adflowsage.config import ADFlowSAGEV2TorchConfig" in quick
    assert "from adflowsage.losses import combined_loss_components" in quick
    assert "class ADFlowSAGE" not in quick
    assert "direction_loss_weight=0.5" in quick
    print("release_validator=PASS manifest_hashes=PASS current_route=PASS restricted_assets_absent=PASS direct_positive_splits=20 positive_rows=9550 canonical_rows=1104 true_quickstart=PASS")


if __name__ == "__main__":
    main()


