# Exact SOURCE and NODE split membership

This directory releases the exact five-fold memberships used for seeds 2024-2028. Direct positive train/validation source-target rows are released in each design's `positive_edges/` directory. Positive membership is fixed across seeds, and the frozen unordered pair-hash membership files (`pair_id = SHA256(min(source,target) + '|' + max(source,target))`) are retained as an independent integrity representation. Seed-specific negative edges and held-out entities are included directly.

`canonical_reference_cc0.csv` is the 1,104-row CC0 canonical subset, with exact upstream provenance recorded in `canonical_upstream_record_ids.csv`. Run `python scripts/reconstruct_splits.py --canonical-reference PATH` with that canonical reference (`source,target`) to recover every ordered positive edge and verify every membership. There is no independent outer test set; these are grouped training/validation partitions, and validation also supported checkpoint and F1-threshold selection.

