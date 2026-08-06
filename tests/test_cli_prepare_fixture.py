import json
from adflowsage.cli import prepare_main
def test_prepare_writes_fixture(tmp_path):
    prepare_main(["--fixture-mode","--output-dir",str(tmp_path)]); assert json.loads((tmp_path/"prepare_receipt.json").read_text())["edges"]==6
