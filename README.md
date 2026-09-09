# AD-FlowSAGE 1.1.0

AD-FlowSAGE separates ordered edge support from conditional orientation and uses a persistent training graph for receiver-centered message propagation. The public repository is https://github.com/smaster0011/AD-FlowSAGE.

## Quickstart

Create an environment with Python 3.10 or later, install the package, and run the synthetic example:

```bash
pip install -e .
python examples/quickstart_adflowsage/run_example.py --config examples/quickstart_adflowsage/config.yaml
```

The example imports `ADFlowSAGEV2Torch` from the installed package, applies the public leakage guards, builds a persistent graph, executes ordered flow, receiver-centered propagation, refinement, the antisymmetric direction head, and the combined loss with direction weight 0.5, then writes directed candidate scores.

## Manuscript-scale resources

The study uses 2,633 genes and 435 features. SOURCE- and NODE-grouped validation each use five folds and seeds 2024-2028. No independent outer test set was used. The `data_splits/` directory contains the 1,104-row CC0 canonical subset, all 20 direct positive train/validation split files, positive pair-hash memberships, seed-specific negative edges, and held-out entities. `scripts/build_canonical_reference.py` independently rebuilds the canonical subset from the official CoryneRegNet 7 Figshare archive, and `scripts/reconstruct_splits.py` verifies all positive split files.

Rights-restricted feature matrices and low-pH values are not included. See `docs/reproducibility.md`, `docs/data_splits.md`, `PUBLIC_RELEASE_RIGHTS_FINAL_AUDIT.md`, and `THIRD_PARTY_NOTICES.md`.


## Release identifiers

Version: v1.1.0  
Release date: 2026-09-10  
GitHub release: https://github.com/smaster0011/AD-FlowSAGE/releases/tag/v1.1.0  
Software DOI: 10.5281/zenodo.22673944  
Supporting data DOI: 10.5281/zenodo.22680146
