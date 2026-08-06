# Data expectations

The formal validator expects the P25 data-release layout. Raw feature tables contain one identifier column followed by 435, 412 or 293 model features. All three tables must contain the same 2,633 genes in identical order.

Fold-specific SOURCE and NODE manifests are authoritative. The `*_clean_split.csv` files are protocol records and are not substitutes. Test-blind manifests use `endpoint_a` and `endpoint_b`; train and validation files use `source` and `target`.

The frozen checks are 159 regulators, 1,104 canonical records, 1,098 modelling positives, 418,488 candidates, 15,000 stable edges, 719 network nodes, 37 Core37 rows and 2,003 low-pH-supported relations. Raw STRING, KEGG, author workbooks and original low-pH counts are not redistributed.
