# Data splits

`data_splits/SOURCE` and `data_splits/NODE` contain the exact five-fold train/validation memberships used for seeds 2024-2028. Positive membership is fixed across seeds. Direct positive rows are in each design's `positive_edges/` directory; stable unordered pair-hash memberships are retained as an independent check. Seed-specific negative edges and held-out entities are included directly. There is no independent outer test set.

`data_splits/canonical_reference_cc0.csv` is the 1,104-row canonical source-target subset. It derives from the official CoryneRegNet 7 Figshare dataset (article 10255619, file 18517100, DOI 10.6084/m9.figshare.10255619.v1), whose API metadata identifies the dataset license as CC0. `canonical_upstream_record_ids.csv` records the exact upstream CSV line and hashes for each row.

Rebuild the canonical subset directly from Figshare:

```bash
python scripts/build_canonical_reference.py --output rebuilt_canonical.csv
```

Then verify and reconstruct all 20 positive split files without a private file:

```bash
python scripts/reconstruct_splits.py --output reconstructed_positive_splits
```

`data_splits/split_manifest.csv` records each released asset's path, schema, row count, and SHA-256.
