import torch
from adflowsage.losses import edge_existence_loss
def test_bce_with_logits_receives_s1(monkeypatch):
    seen={}
    def fake(logit,labels): seen["input"]=logit; return logit.sum()*0
    monkeypatch.setattr(torch.nn.functional,"binary_cross_entropy_with_logits",fake)
    s1=torch.tensor([2.,-2.]); edge_existence_loss(s1,torch.tensor([1.,0.])); assert seen["input"] is s1
