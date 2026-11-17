"""Independent replay from visible recorded scenes and released demonstrations."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from babel.data import encode
from babel.contact import fingerprint, load
from babel.agents import Receiver


def verify(root):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    root=Path(root); provenance=json.loads((root/'provenance.json').read_text())
    for name,digest in provenance['sources'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
    seen=[];datasets={}
    for name in ['qualification','validation','test','novel']:
        d=np.load(root/(name+'.npz'));raw=d['raw'];labels=d['labels'];datasets[name]=(raw,labels)
        entries=set(map(bytes,raw));assert all(not entries & x for x in seen);seen.append(entries)
    checked=0
    for path in sorted(root.glob('*/*/student.pt')):
        saved=torch.load(path,weights_only=False,map_location='cpu');model=Receiver();model.load_state_dict(saved['initial']);model.requires_grad_(True)
        opt=torch.optim.Adam(model.parameters(),lr=provenance['config']['student_lr'])
        logs=[json.loads(line) for line in (path.parent/'teaching.jsonl').read_text().splitlines()]
        assert len(logs)==(provenance['config']['pilot_budget'] if json.loads((root/'status.json').read_text())['pilot'] else provenance['config']['budget'])
        for event in logs:
            assert fingerprint(model)==event['before']
            x=encode(np.array(event['candidates'])[None]);message=torch.tensor([event['message']])
            scores=model(x,message);np.testing.assert_allclose(scores.detach().softmax(-1).numpy()[0],event['pre_probability'],rtol=0,atol=0)
            assert int(scores.argmax(-1))==event['prediction']
            label=torch.tensor([event['feedback']['teacher_referent']]);opt.zero_grad();torch.nn.functional.cross_entropy(scores,label).backward();opt.step()
            assert fingerprint(model)==event['after']
        for k,v in model.state_dict().items():torch.testing.assert_close(v,saved['final'][k],rtol=0,atol=0)
        pair=int(path.parent.parent.name)
        founder=next(p for p in json.loads(Path(provenance['config']['pairs']).read_text()) if p['pair_seed']==pair)
        foreign_sender=load(Path(founder['A'])/'checkpoint.pt')[0]
        native_sender=load(Path(founder['B'])/'checkpoint.pt')[0]
        pred=np.load(path.parent/'predictions.npz');evaluation=json.loads((path.parent/'evaluation.json').read_text())
        for name in ['native','foreign','novel']:
            labels=datasets['novel' if name=='novel' else 'test'][1]
            raw=datasets['novel' if name=='novel' else 'test'][0]
            candidates=encode(raw);target=candidates[torch.arange(len(labels)),torch.tensor(labels)]
            sender=native_sender if name=='native' else foreign_sender
            with torch.no_grad(): calculated=model(candidates,sender.tokens(target)).softmax(-1).numpy()
            np.testing.assert_array_equal(calculated,pred[name])
            accuracy=float((pred[name].argmax(-1)==labels).mean());assert abs(accuracy-evaluation[name])<1e-7
        checked+=1
    frame=pd.read_csv(root/'outcomes.csv')
    a=frame[frame.strategy=='T0'].set_index('pair');b=frame[frame.strategy=='T0_information'].set_index('pair')
    for metric in ['native','foreign','novel','forgetting','diversity']:np.testing.assert_array_equal(a[metric],b[metric])
    result={'passed':True,'student_runs_replayed':checked,'exact_update_replay':True,'panels_disjoint':True,'source_hashes_unchanged':True,'matched_information_random_control_exact':True}
    (root/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');verify(p.parse_args().run)
