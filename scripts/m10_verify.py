"""Reconcile trace boundaries, acquisition objectives and archived held-out outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from babel.acquisition import ContextEvidence, Observation, acquisition_loss
from babel.contact import fingerprint
from babel.agents import Receiver
from babel.partner_receiver import PartnerReceiver


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify(root):
    root=Path(root); torch.set_num_threads(1)
    for name,h in json.loads((root/'manifest.json').read_text()).items():assert sha(root/name)==h,name
    for name,h in json.loads((root/'sources.json').read_text()).items():assert sha(name)==h,name
    rows=pd.read_csv(root/'metrics.csv'); counts=0; replayed=0
    for provenance in root.glob('*/*/provenance.json'):
        folder=provenance.parent; p=json.loads(provenance.read_text()); traces=(folder/'interactions.jsonl').read_text()
        assert hashlib.sha256(traces.encode()).hexdigest()==p['trace_sha256']
        evidence=ContextEvidence(); last=0; baseline=0.
        # Independently rebuild every parameter update from saved initial weights and observed input.
        initial_ck=torch.load(folder/'0.pt',weights_only=False)
        receiver=Receiver()
        if initial_ck['config']['partner_conditioning']:receiver=PartnerReceiver(receiver)
        receiver.load_state_dict(initial_ck['receiver']); opt=torch.optim.Adam(receiver.parameters(),lr=initial_ck['config']['learning_rate'])
        generator=torch.Generator();generator.set_state(initial_ck['action_rng'])
        for line in traces.splitlines():
            r=json.loads(line); assert r['interaction']==last+1;last+=1; counts+=1
            assert set(r['observation'])=={'candidates','message'}
            condition=r['update']['condition']; feedback=r['feedback']; y=r['evaluator']['target']; action=r['before']['sampled_action']
            assert r['evaluator']['correct']==(action==y)
            if condition in ('frozen','observation'):assert feedback=={}
            elif condition=='interaction':assert feedback=={'success':action==y}
            elif condition=='teaching':assert feedback=={'target':y}
            else:raise AssertionError(condition)
            if condition=='observation':
                o=Observation(r['episode_id'],r['group_id'],r['sender_id'],r['learner_id'],np.array(r['observation']['candidates']),tuple(r['observation']['message']))
                support=evidence.observe(o);assert support.squeeze(0).tolist()==r['evidence_support'];assert support[0,y]
            else:support=None
            assert fingerprint(receiver)==r['before']['model_sha256']
            from babel.acquisition import logits
            from babel.data import encode
            x=encode(np.array(r['observation']['candidates'])[None]);m=torch.tensor([r['observation']['message']])
            scores=logits(receiver,x,m,not r['native_replay']);prob=scores.softmax(-1)
            np.testing.assert_allclose(prob.detach().numpy()[0],r['before']['probabilities'],rtol=0,atol=1e-7)
            sampled=int(torch.multinomial(prob,1,generator=generator));assert sampled==action
            loss=acquisition_loss(scores,torch.tensor([sampled]),feedback,condition,support,baseline)
            if loss is not None:
                assert abs(float(loss.detach())-r['update']['loss'])<1e-6
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(receiver.parameters(),initial_ck['config']['clip']);opt.step()
            if condition=='interaction':baseline=.9*baseline+.1*float(feedback['success'])
            assert fingerprint(receiver)==r['after']['model_sha256'];replayed+=1
            with torch.no_grad():np.testing.assert_allclose(logits(receiver,x,m,not r['native_replay']).softmax(-1).numpy()[0],r['after']['probabilities'],rtol=0,atol=1e-7)
        assert fingerprint(receiver)==p['final_receiver']
        if p['arm']=='frozen':assert p['initial_receiver']==p['final_receiver']
        final=torch.load(folder/f'{last}.pt',weights_only=False);receiver.load_state_dict(final['receiver']);assert fingerprint(receiver)==p['final_receiver']
    for r in rows.itertuples():
        path=root/f'{r.pair_seed}-{r.direction}'/r.arm/r.predictions
        a=np.load(path);np.testing.assert_allclose(a['probability'].sum(1),1,atol=1e-6)
        np.testing.assert_array_equal(a['prediction'],a['probability'].argmax(1))
        d=np.load(root/(r.split+'.npz'));np.testing.assert_array_equal(a['labels'],d['labels'])
        mask=np.ones(len(a['labels']),bool)
        if r.stratum!='all':
            raw=d['raw']; y=d['labels'];novel=np.isin(raw[np.arange(len(y)),y,1]*3+raw[np.arange(len(y)),y,2],[0,4,8]);mask=novel if r.stratum=='novel_target' else ~novel
        assert abs(float((a['prediction'][mask]==a['labels'][mask]).mean())-r.accuracy)<1e-12
    result=dict(interactions=counts,exact_parameter_updates_replayed=replayed,metric_rows=len(rows),source_hashes_unchanged=True,observation_feedback_boundaries=True)
    (root/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');verify(p.parse_args().root)
