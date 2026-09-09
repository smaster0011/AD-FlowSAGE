# AD-FlowSAGE bounded quickstart

This bounded example demonstrates the AD-FlowSAGE execution path on a small dataset. It is not intended to reproduce manuscript-scale performance estimates.

The data are deterministic and fully synthetic. Run from the repository root:

```bash
python examples/quickstart_adflowsage/run_example.py --config examples/quickstart_adflowsage/config.yaml
```

The script loads node features and labeled relations, excludes both orientations of validation and training-negative pairs from augmentation, builds a training-positive backbone plus per-source Top-2 edges, trains for two epochs, reports validation scores, and writes `output/directed_candidate_scores.csv` plus `output/run_receipt.json`.
