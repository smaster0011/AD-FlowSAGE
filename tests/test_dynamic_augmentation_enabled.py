import json
from adflowsage.formal_workflows import run_fold
def test_dynamic_augmentation_enabled(tmp_path):
    data=json.loads(run_fold(tmp_path,fixture_mode=True).read_text()); assert data["dynamic_augmentation_enabled"] and data["persistent_graph_edges"]>4 and data["heldout_overlap"]==0
