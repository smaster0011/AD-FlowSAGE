import json,pandas as pd
from adflowsage.formal_workflows import run_grid
def test_grid_manifest_counts(tmp_path):
    receipt=json.loads(run_grid(tmp_path).read_text()); frame=pd.read_csv(tmp_path/"formal_grid_manifest.csv"); assert receipt["jobs"]==1000==len(frame) and frame.job_id.nunique()==1000
