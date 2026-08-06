# Known limitations and reproduction scope

1. The portable neural workflow is an executable reference and validation implementation. It is not claimed to reproduce every detail of the full historical checkpoint-selection lifecycle in a single command.
2. Full fold-by-seed training and 418,488-candidate rescoring are computationally intensive and were not rerun when this release was assembled.
3. Byte-preserved formal experiment scripts are provided under `legacy_canonical_sources/`; they may require path adaptation and the separately released data package.
4. GCLink-adapted and GRANet-adapted third-party implementations are not redistributed.
5. Source-summary plots are exploratory utilities and are not exact reconstructions of the final manuscript artwork.
6. Formal checkpoints are not included. Frozen manuscript predictions and network outputs are provided in the data release.

These limitations do not alter the released manuscript-supporting results, which are accompanied by split manifests, configurations, result tables, predictions, networks, provenance records, and SHA256 hashes.
