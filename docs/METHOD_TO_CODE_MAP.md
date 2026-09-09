# Method-to-code map

| Manuscript component | Release location | Scope |
|---|---|---|
| Node encoding | `src/adflowsage/node_encoder.py` | public implementation and tests |
| Ordered flow | `flow_energy.py`, `ordered_flow.py` | public implementation and tests |
| Persistent graph and guards | `persistent_graph.py`, `leakage_guards.py` | public implementation and tests |
| Receiver-centered propagation | `propagation.py` | public implementation and tests |
| Refinement and direction | `model.py`, `direction.py`, `losses.py` | public implementation and true quickstart |
| SOURCE/NODE train-validation splits | `data_splits/` | direct rows, hashes, negatives, held-out entities |
| Canonical reconstruction | `scripts/build_canonical_reference.py` | official CC0 Figshare data to the 1,104-row subset |
| Positive split verification | `scripts/reconstruct_splits.py` | verifies all 20 files without private input |
| GCLink-adapted and GRANet-adapted | `docs/baseline_protocols.md` | protocol documentation; third-party code omitted |
| Figure 1-5 | `frozen_manuscript_figures/` | locked manuscript assets |
