import torch
from adflowsage.direction import AntisymmetricDirectionHead
def test_direction_is_antisymmetric_and_complementary():
    torch.manual_seed(2); h=torch.randn(4,8); edge=torch.tensor([[0,1]]); head=AntisymmetricDirectionHead(8)
    e=torch.tensor([.2]); s=torch.tensor([.3]); er=torch.tensor([-.1]); sr=torch.tensor([-.4])
    d,p,*_=head(h,edge,e,s,er,sr); dr,pr,*_=head(h,edge[:,[1,0]],er,sr,e,s)
    assert torch.allclose(d,-dr) and torch.allclose(p+pr,torch.ones_like(p))
