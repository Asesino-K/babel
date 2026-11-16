import copy
from dataclasses import fields
import numpy as np
import torch
from babel.agents import Sender, Receiver
from babel.acquisition import ContactEnvironment, ContextEvidence, Observation, acquisition_loss, identifiability, logits
from babel.contact import fingerprint
from babel.data import encode
from babel.partner_receiver import PartnerReceiver


def test_contact_deterministic_and_visibility():
    torch.manual_seed(1); s=Sender().eval()
    a=ContactEnvironment(s,'B','A',91); b=ContactEnvironment(copy.deepcopy(s),'B','A',91)
    assert {f.name for f in fields(Observation)} == {'episode_id','group_id','sender_id','learner_id','candidates','message'}
    for _ in range(9):
        x,y=a.observe(),b.observe()
        np.testing.assert_array_equal(x.candidates,y.candidates); assert x.message==y.message
        assert a.feedback(0,'observation')=={}
        assert a.feedback(0,'interaction')=={'success':a.score(0)['correct']}
        target=a.feedback(0,'teaching')['target']; assert a.score(target)['correct']
        assert len(x.message)==3


def test_cross_situational_evidence_uses_observation_only():
    e=ContextEvidence()
    def obs(rows): return Observation('id',0,'B','A',np.array(rows,dtype=float), (1,2,3))
    pool=np.arange(24).reshape(6,4)
    assert e.observe(obs(pool[:4])).sum()==4
    assert e.observe(obs(pool[[2,3,4,5]])).tolist()==[[True,True,False,False]]
    result=identifiability(); assert result['groups_enumerated']==1000
    assert abs(result['mean_support']-2.08)<1e-10
    assert 0<result['singleton_fraction']<1


def test_objectives_and_frozen_sender():
    torch.manual_seed(2); sender=Sender().eval(); receiver=Receiver()
    env=ContactEnvironment(sender,'B','A',2); obs=env.observe()
    before=fingerprint(sender); x=encode(obs.candidates[None]); m=torch.tensor([obs.message]); action=torch.tensor([1])
    assert acquisition_loss(logits(receiver,x,m),action,{},'frozen',None,0) is None
    p0=fingerprint(receiver); opt=torch.optim.Adam(receiver.parameters(),lr=.001)
    for condition,feedback,support in [('observation',{},torch.tensor([[1,0,0,1]],dtype=torch.bool)),('interaction',{'success':True},None),('teaching',{'target':2},None)]:
        opt.zero_grad(); score=logits(receiver,x,m)
        loss=acquisition_loss(score,action,feedback,condition,support,0); loss.backward(); opt.step()
    assert fingerprint(receiver)!=p0; assert fingerprint(sender)==before
    assert all(not p.requires_grad for p in sender.parameters())
    score=torch.tensor([[1.,2.,3.,4.]],requires_grad=True)
    loss=acquisition_loss(score,action,{},'observation',torch.ones(1,4,dtype=torch.bool),0)
    assert loss.item()==0; loss.backward(); torch.testing.assert_close(score.grad,torch.zeros_like(score))


def test_reward_loss_does_not_need_target_and_identity_preserves_initial_policy():
    receiver=Receiver(); x=torch.rand(1,4,10); m=torch.tensor([[1,2,3]])
    score=receiver(x,m)
    loss=acquisition_loss(score,torch.tensor([0]),{'success':False},'interaction',None,.5)
    assert torch.isfinite(loss)
    wrapped=PartnerReceiver(receiver)
    torch.testing.assert_close(logits(wrapped,x,m,True),score)
    torch.testing.assert_close(logits(wrapped,x,m,False),score)
