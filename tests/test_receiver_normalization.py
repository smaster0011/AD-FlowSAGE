import torch
from adflowsage.propagation import SharedReceiverCenteredPropagation
def test_receiver_sums_are_one():
    weights=torch.tensor([1.,2.,3.,4.]); receivers=torch.tensor([0,0,1,1]); alpha=SharedReceiverCenteredPropagation._group_normalize(weights,receivers)
    assert torch.allclose(alpha[receivers==0].sum(),torch.tensor(1.)) and torch.allclose(alpha[receivers==1].sum(),torch.tensor(1.))
