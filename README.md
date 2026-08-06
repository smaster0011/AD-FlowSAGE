# AD-FlowSAGE v1.0.3

Reference implementation, registered protocol assets, and frozen-result validation resources for:

**AD-FlowSAGE: Adaptive directional-flow graph learning for gene regulatory network inference**

## Release scope

This repository contains two complementary records:

1. **Portable reference implementation.** Installable code for the AD-FlowSAGE architecture, grouped-split validation checks, small-scale neural and baseline runs, candidate-subset inference, consensus utilities, and frozen-network validation.
2. **Formal experiment archive.** The author-written P20/P21 scripts and registered protocol assets used to document the full manuscript experiments. The archived scripts are retained for provenance and may require path adaptation, substantial compute, and the separately released data package.

The release does **not** claim a one-command rerun of the complete fold-by-seed experiment grid. The manuscript-supporting predictions, benchmark tables, split manifests, stable network, figure source tables, and SHA256 records are distributed in the companion data release.

No formal training, full 418,488-candidate rescoring, checkpoint reselection, or network reselection was performed while preparing this release. The 15,000-edge network, 719 nodes, Core37, 2,003 low-pH-supported relations, and manuscript source values remain frozen.

## Installation

```bash
python -m venv .venv
# Linux/macOS
.venv/bin/python -m pip install -e ".[test]"
# Windows
.venv\\Scripts\\python -m pip install -e ".[test]"

python -m pytest -q
```

Supported Python versions: 3.10–3.13. The companion data release is supplied separately and referenced with `--data-root`.

## Quick validation with released data

```bash
adflowsage-validate-formal --data-root /path/to/AD-FlowSAGE-data
```

This checks gene order, feature dimensions, regulator and gold counts, SOURCE/NODE fold manifests, candidate-space documentation, and pair/reverse leakage guards.

### Real-data fold dry-run

```bash
adflowsage-run-fold \
  --data-root /path/to/AD-FlowSAGE-data \
  --output-root dryrun \
  --design SOURCE --fold 0 --seed 2024 \
  --method ADFlowSAGE --feature-mode Full435 \
  --depth 1 --ablation FULL --dry-run
```

The dry-run opens released data, validates held-out-pair exclusions, instantiates the model, and performs a limited forward/loss calculation. It is a verification workflow, not a reproduction of the full manuscript training grid.

### Baseline smoke runs

`adflowsage-run-baselines` supports Pearson scoring and a small GENIE3/ExtraTrees validation run. GCLink-adapted and GRANet-adapted are not redistributed; selecting them returns an explicit third-party dependency message. See `THIRD_PARTY_NOTICES.md`.

### Candidate-subset inference

`adflowsage-infer-formal` accepts explicit checkpoint paths and can validate candidate construction and score a bounded subset. The frozen 418,488-candidate predictions reported in the manuscript are supplied in the data release; no checkpoints are distributed as part of this public code package.

### Frozen network validation

```bash
adflowsage-build-network \
  --data-root /path/to/AD-FlowSAGE-data \
  --output-root network_check --validate-only
```

This validates the released stable network, Core37, low-pH-supported relations, GraphML, and SIF exports. It does not select a new network scale.

### Source-data summaries

```bash
adflowsage-render-source-data-summaries \
  --data-root /path/to/AD-FlowSAGE-data \
  --output-root summaries
```

These utilities generate exploratory summaries of released source tables. They do not reconstruct the final manuscript artwork. Frozen main-figure PDFs are included for reference, and figure source tables are in the data release.

## Full experiment record

The full manuscript evaluation used registered feature controls, propagation depths, centered ablations, matched-input methods, five SOURCE folds, five NODE folds, and five random seeds. The release provides:

- formal configurations and protocol assets;
- fold-specific positives, negatives, direction labels, augmentation candidates, and held-out manifests;
- byte-preserved author experiment scripts under `legacy_canonical_sources/`;
- frozen predictions, benchmark results, source tables, and network outputs in the data release.

Re-running the complete grid requires substantial compute and local path adaptation of the archived scripts. The portable workflow is intended for architecture inspection, protocol validation, small-scale execution, and verification of released artifacts.

## Repository layout

- `src/adflowsage/`: portable reference implementation and CLI entry points
- `configs/`: registered feature and grouped-design configurations
- `src/adflowsage/protocol_assets/`: split, negative-pool, direction-label, augmentation, and permutation assets
- `legacy_canonical_sources/`: byte-preserved formal experiment scripts used during the project
- `tests/`: architecture, leakage, fixture, CLI, and frozen-output tests
- `docs/`: reproduction scope, method mapping, data expectations, compute requirements, and third-party notices
- `frozen_manuscript_figures/`: frozen main-figure PDFs for reference

## Licensing and third-party boundary

Author-owned source code is released under the BSD 3-Clause License. See `LICENSE` and `LICENSE_SCOPE.md`.

No GCLink, GRANet, STRING, KEGG, or other third-party source code or raw database files are redistributed. Each external dependency remains governed by its own terms. See `THIRD_PARTY_NOTICES.md` and the companion data release.

## Citation

Use `CITATION.cff`. The preferred citation is the associated manuscript.
