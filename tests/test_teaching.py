import copy
from dataclasses import fields
import torch
from babel.agents import Receiver
from babel.audit import balanced_familiar_panel
from babel.contact import load, fingerprint
from babel.teaching import TeachingEnvironment, TeachingObservation, TeachingPolicy, select


def fixture():
    import json
    from pathlib import Path
    p=json.loads(Path('outputs/m2-cea0c4a9c0e3/pairs.json').read_text())[0]
    sender,receiver,_=load(Path(p['A'])/'checkpoint.pt')
    d=balanced_familiar_panel(24,1109)
    return sender,receiver,d


def test_policy_information_firewall():
    assert [f.name for f in fields(TeachingObservation)]==['uncertainty','frequency','repetition','progress','previous_success']
    obs=TeachingObservation(torch.ones(8),torch.ones(8)/8,torch.zeros(8),0.,0.)
    assert not obs.features().requires_grad
    assert obs.features().shape==(8,5)


def test_teacher_labels_are_own_predictions_not_evaluator_targets():
    sender,base,d=fixture();m=sender.tokens(d[0]);env=TeachingEnvironment(base,d[1],m)
    with torch.no_grad():pred=base(d[1],m).argmax(-1)
    torch.testing.assert_close(env.demonstrations,pred)
    assert not hasattr(env,'labels')
    learner=copy.deepcopy(base).requires_grad_(True);before=fingerprint(base)
    scores,target,guess=env.present(learner,0)
    optimizer=torch.optim.Adam(learner.parameters(),lr=.001)
    torch.nn.functional.cross_entropy(scores,torch.tensor([target])).backward();optimizer.step()
    assert fingerprint(base)==before==fingerprint(env.teacher)
    assert fingerprint(learner)!=before


def test_matched_information_control_and_policy_updates():
    obs=TeachingObservation(torch.arange(8).float()/8,torch.ones(8)/8,torch.zeros(8),.5,0.)
    policy=TeachingPolicy();initial=fingerprint(policy)
    a,_=select('T0',obs,policy,torch.Generator().manual_seed(10))
    b,_=select('T0_information',obs,policy,torch.Generator().manual_seed(10))
    assert a==b
    assert select('T2',obs,policy,torch.Generator())[0]==7
    _,lp=select('T3',obs,policy,torch.Generator().manual_seed(10))
    opt=torch.optim.Adam(policy.parameters(),lr=.01);(-lp).backward();opt.step()
    assert fingerprint(policy)!=initial


def test_deterministic_student_isolation_and_budget():
    import importlib.util
    spec=importlib.util.spec_from_file_location('m11','scripts/m11_teach.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    sender,base,d=fixture();before=fingerprint(base);policy=TeachingPolicy();c={'student_lr':.001,'choice_size':8}
    a,_,la=module.episode(base,base,sender,d,policy,'T0',4,c,123)
    b,_,lb=module.episode(base,base,sender,d,policy,'T0_information',4,c,123)
    assert [{k:v for k,v in r.items() if k!='strategy'} for r in la]==[{k:v for k,v in r.items() if k!='strategy'} for r in lb]
    assert fingerprint(a)==fingerprint(b)
    assert len(la)==4 and sum(r['optimizer_steps'] for r in la)==4
    assert fingerprint(base)==before
    assert all('labels' not in row['feedback'] for row in la)
