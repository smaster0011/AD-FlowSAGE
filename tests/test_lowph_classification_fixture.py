from adflowsage.analysis import classify_lowph
def test_frozen_supported_rule():
    row={"reliability_class":"B_recurrent_stable","FULL_consensus_rank":10}
    for control in ("BASE","PERMUTED"):
        row[f"{control}_consensus_rank"]=20; row[f"{control}_matched_recurrence_min_K15000"]=3
        for design in ("SOURCE","NODE"):
            row[f"FULL_ensemble_rank_{design}"]=10; row[f"{control}_ensemble_rank_{design}"]=20
            row[f"FULL_vs_{control}_{design}_positive_seed_count"]=3; row[f"FULL_vs_{control}_{design}_negative_seed_count"]=2; row[f"FULL_vs_{control}_{design}_median_seed_rank_gain"]=1
    assert classify_lowph(row)=="low-pH-supported"
