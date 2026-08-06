# Method-to-code map

| Manuscript component | Release location | Reproduction scope |
|---|---|---|
| Shared receiver-centered propagation | `src/adflowsage/propagation.py` | portable implementation and tests |
| Refined edge score and loss on `s1` | `src/adflowsage/inference.py`, `losses.py`, `formal_workflows.py` | portable implementation and tests |
| Antisymmetric direction scoring | `src/adflowsage/direction.py` | portable implementation and tests |
| Dynamic Top-K and held-out guards | `model.py`, `persistent_graph.py`, `leakage_guards.py` | portable fixture and validation implementation |
| SOURCE/NODE split records | protocol assets and companion data release | full frozen manifests and leakage validation |
| Feature, depth, ablation, and matched-input registry | `configs/`, protocol assets, `formal_workflows.py` | grid manifest and archived formal sources; full grid not rerun |
| Pearson | `formal_portable/run_baselines.py` | executable on released data |
| GENIE3-style tree baseline | `formal_portable/run_baselines.py` | bounded executable smoke workflow; formal results are frozen in data release |
| GCLink-adapted and GRANet-adapted | comparison records only | third-party implementations not redistributed |
| Fold/seed/design consensus | `formal_portable/aggregation.py`, archived P21 scripts | portable reference utilities plus frozen result validation |
| K*=15,000, reliability, Core37, low-pH categories | `formal_portable/network.py`, archived P21 scripts | frozen-network and hash validation |
| Figures 2–5, S1 Fig, S2 Fig | companion figure source tables | final artwork frozen; source-summary utilities are not exact reconstructions |
| Figure 1 | `frozen_manuscript_figures/` | frozen author architecture artwork |
