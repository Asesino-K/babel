import torch
from babel.agents import Receiver
from babel.partner_receiver import PartnerReceiver


def test_initial_policy_exact_and_capacity_controls():
    torch.manual_seed(12); base=Receiver(); model=PartnerReceiver(base)
    x=torch.randn(4,4,10); m=torch.randint(8,(4,3)); ids=torch.eye(2)[torch.tensor([0,1,0,1])]
    torch.testing.assert_close(model(x,m,ids),base(x,m),rtol=0,atol=0)
    assert sum(p.numel() for p in model.parameters())-sum(p.numel() for p in base.parameters())==256
    loss=model(x,m,torch.full((4,2),.5)).square().mean(); loss.backward()
    assert torch.equal(model.film.grad[0],model.film.grad[1])
    assert model.film.grad.abs().sum()>0


def test_identity_can_change_predictions_without_label_access():
    model=PartnerReceiver(Receiver())
    with torch.no_grad(): model.film[0,64:]=1; model.film[1,64:]=-1
    x=torch.randn(3,4,10); m=torch.randint(8,(3,3))
    assert not torch.equal(model(x,m,torch.tensor([[1.,0.]]).repeat(3,1)),model(x,m,torch.tensor([[0.,1.]]).repeat(3,1)))
