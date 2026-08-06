import json
def test_frozen_release_counts(release_root):
    data=json.loads((release_root/"frozen_release_receipt.json").read_text()); assert data=={"candidate_rows":418488,"core37_rows":37,"lowph_supported_rows":2003,"stable_network_nodes":719,"stable_network_rows":15000}
