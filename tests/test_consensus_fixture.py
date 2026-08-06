import json,pandas as pd
from adflowsage.formal_workflows import aggregate
def test_consensus_fixture(aggregation_csv,tmp_path):
    receipt=json.loads(aggregate(aggregation_csv,tmp_path/"out",fixture_mode=True).read_text()); result=pd.read_csv(tmp_path/"out/candidate_consensus.csv"); assert receipt["candidate_rows"]==3 and result.iloc[0].candidate_id=="a"
