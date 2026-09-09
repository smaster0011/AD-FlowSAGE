from __future__ import annotations
import numpy as np
K_STAR=15000
DESIGNS=("SOURCE","NODE")
def toy_forward_shape(node_features):
    """Dependency-light shape check; model propagation remains in propagation.py."""
    array=np.asarray(node_features)
    if array.ndim!=2: raise ValueError("Expected nodes by features")
    return array.copy()
def assign_reliability(edges):
    core=edges["FULL_class_A_core36"].astype(bool)
    recurrent=edges["FULL_matched_recurrence_min_K15000"].to_numpy()>=3
    edges["reliability_class"]=np.where(core,"A_core36",np.where(recurrent,"B_recurrent_stable","C_network_expansion"))
    return edges
def select_stable_network(edges,k=K_STAR):
    if k!=K_STAR: raise ValueError("the manuscript-scale network uses the frozen K*=15000")
    out=edges.loc[edges["FULL_consensus_rank"]<=k].copy()
    if len(out)!=k: raise ValueError("Expected exactly 15000 frozen-ranked edges")
    return assign_reliability(out.sort_values("FULL_consensus_rank"))
