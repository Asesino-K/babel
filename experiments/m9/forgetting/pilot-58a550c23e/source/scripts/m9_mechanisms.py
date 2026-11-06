"""Bounded E0/E1/E2 experiments; historical artifacts are strictly read-only."""
import argparse, copy, hashlib, json, platform, shutil, time, uuid
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from babel.agents import Receiver
from babel.contact import load, fingerprint
from babel.audit import balanced_familiar_panel, panel
from babel.data import encode
from babel.grounding import contact_data
from babel.partner_receiver import PartnerReceiver


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d): Path(p).write_text(json.dumps(d,indent=2,allow_nan=False))
def ids(kind, foreign):
    n=len(foreign)
    if kind=='none': return torch.full((n,2),.5)
    return torch.nn.functional.one_hot(torch.as_tensor(foreign,dtype=torch.long),2).float()
def forward(model,x,m,identity): return model(x,m,identity) if isinstance(model,PartnerReceiver) else model(x,m)


@torch.no_grad()
def predict(model,x,m,identity):
    model.eval()
    return torch.cat([forward(model,x[i:i+256],m[i:i+256],identity[i:i+256]).argmax(-1) for i in range(0,len(x),256)]).numpy()


def run(pilot=False):
    start=time.monotonic(); torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    c=yaml.safe_load(Path('configs/m9_mechanisms.yaml').read_text()); steps=c['pilot_steps'] if pilot else c['steps']
    checkpoints=[v for v in c['checkpoints'] if v<=steps]
    root=Path('experiments/m9/forgetting')/(('pilot-' if pilot else 'run-')+uuid.uuid4().hex[:10]); root.mkdir(parents=True)
    global LAST_RUN; LAST_RUN=root
    write(root/'status.json',{'status':'running','pilot':pilot}); (root/'config.yaml').write_text(yaml.safe_dump(c))
    write(root/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__,'threads':1,'device':'cpu'})
    sourcefiles=list(Path('src/babel').glob('*.py'))+[Path('scripts/m9_mechanisms.py'),Path('configs/m9_mechanisms.yaml'),Path('docs/research/M9_E0_E2_PROTOCOL.md')]
    sources={str(p):sha(p) for p in sourcefiles}
    for p in sourcefiles:
        dest=root/'source'/p; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dest)
    pairs=json.loads((Path(c['m2_run'])/'pairs.json').read_text()); pairs=pairs[:1] if pilot else pairs
    splits={'validation':balanced_familiar_panel(c['validation_size'],c['validation_seed']),'test':balanced_familiar_panel(c['test_size'],c['test_seed']),'shifted':panel(c['test_size'],c['shifted_seed'],2)}
    sets={name:set(map(bytes,d[3])) for name,d in splits.items()}
    for name,d in splits.items(): np.savez_compressed(root/(name+'.npz'),raw=d[3],labels=d[2].numpy())
    for i,a in enumerate(sets):
        for b in list(sets)[i+1:]: assert sets[a].isdisjoint(sets[b])
    arms=[('E0',0.,'plain'),('replay25',.25,'plain'),('replay50',.5,'plain'),('replay75',.75,'plain'),('id_none',.5,'none'),('id_correct',.5,'correct'),('id_random',.5,'random')]
    timing=[]; evaluations=[]
    for pair in pairs:
      for direction in (['AB'] if pilot else ['AB','BA']):
        seed=pair['pair_seed']; src,dst=direction; prefix=f'{seed}-{direction}'; folder=root/prefix; folder.mkdir()
        models={}
        for pop in ['A','B']:
            path=Path(pair[pop])/'checkpoint.pt'; sources[str(path)]=sha(path); models[pop]=load(path)[:2]
        sender_hashes={p:fingerprint(models[p][0]) for p in models}
        hist=Path(c['m31_run']); original=hist/f'{prefix}-contact.npz'; sources[str(original)]=sha(original)
        old=np.load(original); raw=old['raw'][:steps]; y=torch.tensor(old['labels'][:steps]); x=encode(raw); target=x[torch.arange(steps),y]
        native_seed=c['native_buffer_seed']+seed*100+(direction=='BA')*10
        native=contact_data(steps,native_seed)
        trainsets=[set(map(bytes,raw)),set(map(bytes,native[3]))]; assert trainsets[0].isdisjoint(trainsets[1])
        for s in trainsets:
            for holdout in sets.values(): assert s.isdisjoint(holdout)
        np.savez_compressed(folder/'foreign.npz',raw=raw,labels=y.numpy()); np.savez_compressed(folder/'native_buffer.npz',raw=native[3],labels=native[2].numpy())
        with torch.no_grad(): foreign_m=models[src][0].tokens(target); native_m=models[dst][0].tokens(native[0])
        cm=hist/f'{prefix}-C2-contact-messages.csv'; sources[str(cm)]=sha(cm); np.testing.assert_array_equal(pd.read_csv(cm).to_numpy()[:steps],foreign_m.numpy())
        np.savez_compressed(folder/'training_messages.npz',foreign=foreign_m.numpy(),native=native_m.numpy())
        messages={}
        for name,d in splits.items():
            with torch.no_grad(): messages[name]={'native':models[dst][0].tokens(d[0]),'foreign':models[src][0].tokens(d[0])}
            np.savez_compressed(folder/(name+'-messages.npz'),**{k:v.numpy() for k,v in messages[name].items()})
        histfile=hist/f'{prefix}-final.npz'; sources[str(histfile)]=sha(histfile); oldtest=np.load(histfile); hx=encode(oldtest['raw']); hy=torch.tensor(oldtest['labels']); ht=hx[torch.arange(len(hy)),hy]
        with torch.no_grad(): hm={'native':models[dst][0].tokens(ht),'foreign':models[src][0].tokens(ht)}
        rng=np.random.default_rng(c['schedule_seed']+seed*100+(direction=='BA')*10)
        priority=np.concatenate([rng.permutation(4) for _ in range((steps+3)//4)])[:steps]
        random_ids=torch.tensor(rng.integers(2,size=steps)); validation_order=rng.permutation(c['validation_size'])
        eval_random={name:torch.tensor(rng.integers(2,size=len(d[2]))) for name,d in splits.items()}
        for arm,ratio,kind in arms:
            armdir=folder/arm; armdir.mkdir(); selected=priority<int(ratio*4); foreign_id=~selected
            tx=torch.where(torch.tensor(selected)[:,None,None],native[1],x); tm=torch.where(torch.tensor(selected)[:,None],native_m,foreign_m); ty=torch.where(torch.tensor(selected),native[2],y)
            trainid=ids('none' if kind=='none' else 'correct',random_ids if kind=='random' else foreign_id)
            np.savez_compressed(armdir/'schedule.npz',native=selected,identity=trainid.numpy(),validation_order=validation_order,**{name+'_random_id':v.numpy() for name,v in eval_random.items()})
            torch.manual_seed(c['schedule_seed']+seed)
            receiver=copy.deepcopy(models[dst][1]); receiver.requires_grad_(True)
            if kind!='plain': receiver=PartnerReceiver(receiver)
            optimizer=torch.optim.Adam(receiver.parameters(),lr=c['learning_rate']); initial=[p.detach().clone() for p in receiver.parameters()]
            logs=[]; train_seconds=0.; eval_seconds=0.
            for step in range(steps+1):
                if step:
                    t=time.monotonic(); receiver.train(); optimizer.zero_grad(); logits=forward(receiver,tx[step-1:step],tm[step-1:step],trainid[step-1:step]); loss=torch.nn.functional.cross_entropy(logits,ty[step-1:step]); loss.backward(); torch.nn.utils.clip_grad_norm_(receiver.parameters(),c['clip']); optimizer.step()
                    j=int(validation_order[(step-1)%len(validation_order)]); vx=splits['validation'][1][j:j+1].repeat(2,1,1); vm=torch.cat([messages['validation'][k][j:j+1] for k in ['native','foreign']]); vi=ids('none' if kind=='none' else 'correct',[0,1]); pred=predict(receiver,vx,vm,vi); label=int(splits['validation'][2][j])
                    logs.append(dict(step=step,loss=float(loss.detach()),train_correct=int(logits.argmax(-1).item()==ty[step-1].item()),native_example=bool(selected[step-1]),probe_index=j,probe_label=label,probe_native_prediction=int(pred[0]),probe_foreign_prediction=int(pred[1]),probe_native_accuracy=int(pred[0]==label),probe_foreign_accuracy=int(pred[1]==label)))
                    train_seconds+=time.monotonic()-t
                if step not in checkpoints: continue
                t=time.monotonic(); delta=float(torch.sqrt(sum(((p-b).detach().square().sum() for p,b in zip(receiver.parameters(),initial)),torch.tensor(0.))))
                torch.save({'receiver':receiver.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'arm':arm,'kind':kind,'pair_seed':seed,'direction':direction,'config':c,'torch_rng':torch.get_rng_state()},armdir/f'{step}.pt')
                for name,d in splits.items():
                    for metric,mi in [('native',0),('foreign',1)]:
                        for evaluation_id in (['correct','wrong','random'] if kind=='correct' else ['correct']):
                            values=eval_random[name] if evaluation_id=='random' else np.full(len(d[2]),1-mi if evaluation_id=='wrong' else mi)
                            ei=ids('none' if kind=='none' else 'correct',values); prediction=predict(receiver,d[1],messages[name][metric],ei)
                            np.savez_compressed(armdir/f'{step}-{name}-{metric}-{evaluation_id}.npz',prediction=prediction,labels=d[2].numpy())
                            labels=d[2].numpy(); novel=np.isin((d[3][np.arange(len(labels)),labels,1]*3+d[3][np.arange(len(labels)),labels,2]).astype(int),[0,4,8])
                            for stratum,mask in [('all',np.ones(len(labels),bool)),('novel_target',novel),('familiar_target',~novel)]:
                                if stratum!='all' and name!='shifted': continue
                                evaluations.append(dict(pair_seed=seed,direction=direction,arm=arm,step=step,split=name,metric=metric,evaluation_id=evaluation_id,stratum=stratum,n=int(mask.sum()),accuracy=float((prediction[mask]==labels[mask]).mean()) if mask.any() else None,parameter_delta_norm=delta,parameters=sum(p.numel() for p in receiver.parameters()),native_presentations=int(selected[:step].sum()),foreign_presentations=int(step-selected[:step].sum())))
                if arm=='E0':
                    for metric,oldmetric in [('native','retention'),('foreign','cross')]:
                        file=hist/f'{prefix}-C2-{step}-{oldmetric}.csv'; sources[str(file)]=sha(file); saved=pd.read_csv(file)
                        prediction=predict(receiver,hx,hm[metric],ids('correct',np.zeros(len(hy))))
                        np.testing.assert_array_equal(prediction,saved.prediction); np.testing.assert_array_equal(saved[['token_0','token_1','token_2']],hm[metric].numpy())
                eval_seconds+=time.monotonic()-t
            pd.DataFrame(logs).to_csv(armdir/'steps.csv',index=False)
            timing.append(dict(pair_seed=seed,direction=direction,arm=arm,steps=steps,train_seconds=train_seconds,evaluation_seconds=eval_seconds)); pd.DataFrame(timing).to_csv(root/'timing.csv',index=False)
            pd.DataFrame(evaluations).to_csv(root/'metrics.csv',index=False)
            print(prefix,arm,'completed',steps,'updates',flush=True)
        assert all(fingerprint(models[p][0])==sender_hashes[p] for p in models)
    assert all(sha(p)==h for p,h in sources.items()); write(root/'sources.json',sources)
    artifacts={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and p.name not in ['status.json','manifest.json']}; write(root/'manifest.json',artifacts)
    elapsed=time.monotonic()-start; size=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    write(root/'status.json',{'status':'completed','pilot':pilot,'directions':1 if pilot else len(pairs)*2,'arms':len(arms),'updates':steps,'seconds':elapsed,'bytes':size,'sources_unchanged':True})
    if pilot:
        times=pd.DataFrame(timing); projected_train=times.train_seconds.sum()/steps*c['steps']*20; projected_eval=times.evaluation_seconds.sum()/len(checkpoints)*len(c['checkpoints'])*20; projected_size=size/len(checkpoints)*len(c['checkpoints'])*20
        write(root/'projection.json',{'cpu_minutes':(projected_train+projected_eval)/60,'storage_mb':projected_size/1024**2,'method':'per-update loop cost plus per-checkpoint evaluation cost, scaled to 20 directions and unchanged seven arms','within_gate':(projected_train+projected_eval)/60<=c['max_projected_cpu_minutes'] and projected_size/1024**2<=c['max_projected_storage_mb']})
    print(root,flush=True); return root


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--pilot',action='store_true'); a=p.parse_args()
    try: run(a.pilot)
    except Exception as e:
        if 'LAST_RUN' in globals(): write(LAST_RUN/'status.json',{'status':'failed','reason':repr(e)})
        raise
