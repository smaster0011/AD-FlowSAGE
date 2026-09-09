import json
def test_frozen_release_counts(release_root):
    data=json.loads((release_root/"frozen_release_receipt.json").read_text()); assert data=={"candidate_rows":418488,"core36_rows":36,"lowph_supported_rows":2077,"stable_network_nodes":726,"stable_network_rows":15000}
