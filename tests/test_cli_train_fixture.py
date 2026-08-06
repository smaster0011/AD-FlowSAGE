import json
from adflowsage.workflows import train
def test_train_performs_optimizer_steps(prepared,tmp_path):
    receipt=train(prepared,tmp_path,steps=2,fixture_mode=True); data=json.loads(receipt.read_text()); assert data["optimizer_steps"]==2 and (tmp_path/"checkpoint.pt").stat().st_size>0
