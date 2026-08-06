import json
from pathlib import Path
import pytest
import pandas as pd
from adflowsage.workflows import prepare_inputs

@pytest.fixture
def prepared(tmp_path):
    out=tmp_path/"prepare"; prepare_inputs(None,out,fixture_mode=True)
    return out/"prepared_inputs.json"

@pytest.fixture
def release_root(): return Path(__file__).resolve().parents[1]

@pytest.fixture
def canonical_manifest(tmp_path):
    nodes=[f"g{i}" for i in range(10)]
    pd.DataFrame({"node_id":nodes,**{f"f{i}":[(r+i)%5/5 for r in range(10)] for i in range(6)}}).to_csv(tmp_path/"features.csv",index=False)
    rows=[
      ("g0","g1","train",1,True,False),("g1","g2","train",1,True,False),("g4","g5","train",0,False,False),("g5","g6","train",0,False,False),
      ("g0","g2","validation",1,True,False),("g6","g7","validation",0,False,False),("g3","g8","test",1,True,False)]
    pd.DataFrame(rows,columns=["source","target","split","label","direction_evaluable","is_bidirectional_gold_pair"]).to_csv(tmp_path/"split.csv",index=False)
    pd.DataFrame([("g0","g3"),("g0","g4"),("g1","g4"),("g1","g5")],columns=["source","target"]).to_csv(tmp_path/"augmentation.csv",index=False)
    pd.DataFrame([{"role":"formal_435_feature_matrix","absolute_path":tmp_path/"features.csv"},{"role":"formal_split_v3","absolute_path":tmp_path/"split.csv"},{"role":"formal_augmentation_candidate_space","absolute_path":tmp_path/"augmentation.csv"}]).to_csv(tmp_path/"manifest.csv",index=False)
    return tmp_path/"manifest.csv"

@pytest.fixture
def aggregation_csv(tmp_path):
    rows=[]
    for candidate in ("a","b","c"):
      for design in ("SOURCE","NODE"):
       for seed in (2024,2025):
        for fold in (0,1): rows.append({"candidate_id":candidate,"design":design,"seed":seed,"fold":fold,"directed_confidence":{"a":.9,"b":.6,"c":.2}[candidate]+fold*.001})
    path=tmp_path/"scores.csv"; pd.DataFrame(rows).to_csv(path,index=False); return path
