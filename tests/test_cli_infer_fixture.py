import json
from adflowsage.workflows import infer,train
def test_inference_loads_checkpoint(prepared,tmp_path):
    train(prepared,tmp_path/"train",1,fixture_mode=True); receipt=infer(prepared,tmp_path/"train/checkpoint.pt",tmp_path/"infer"); assert json.loads(receipt.read_text())["rows"]==6
