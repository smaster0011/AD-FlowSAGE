import json
from adflowsage.formal_workflows import run_fold
def test_formal_fold_fixture(tmp_path):
    data=json.loads(run_fold(tmp_path,fixture_mode=True).read_text()); assert data["checkpoint_reload"] and data["loss_inputs"]==["s1","direction_logit"]
