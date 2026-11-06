"""Bounded, matched controlled-conflict training. Historical experiments read-only."""
import argparse,copy,hashlib,json,platform,shutil,time,uuid
from pathlib import Path
import numpy as np
import pandas as pd
import torch,yaml
from babel.agents import Receiver
from babel.partner_receiver import PartnerReceiver
from babel.controlled_protocol import construction,mapping,dataset,messages,exact_limits


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False))
def identity(values,condition):
    if condition=='none':return torch.full((len(values),2),.5)
    return torch.nn.functional.one_hot(torch.as_tensor(values,dtype=torch.long),2).float()
@torch.no_grad()
def infer(model,x,m,i,y):
    model.eval();logits=torch.cat([model(x[j:j+256],m[j:j+256],i[j:j+256]) for j in range(0,len(x),256)])
    return logits.argmax(-1).numpy(),float(torch.nn.functional.cross_entropy(logits,torch.tensor(y)))


def run(pilot=False):
    started=time.monotonic();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    c=yaml.safe_load(Path('configs/m93_controlled.yaml').read_text());steps=c['pilot_steps'] if pilot else c['steps'];points=[s for s in c['checkpoints'] if s<=steps]
    root=Path('experiments/m9/controlled_conflict')/(('pilot-' if pilot else 'run-')+uuid.uuid4().hex[:10]);root.mkdir()
    global LAST_RUN;LAST_RUN=root;write(root/'status.json',{'status':'running','pilot':pilot});(root/'config.yaml').write_text(yaml.safe_dump(c))
    write(root/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__,'device':'cpu','threads':1})
    files=list(Path('src/babel').glob('*.py'))+[Path('scripts/m93_controlled.py'),Path('configs/m93_controlled.yaml'),Path('docs/research/M93_PROTOCOL.md')];sources={str(p):sha(p) for p in files}
    for p in files:
        dest=root/'source'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    data={name:dataset(c['data_seed']+j*1000000,c[name+'_context_repetitions']) for j,name in enumerate(['train','validation','test'],1)}
    for j,a in enumerate(data):
        for b in list(data)[j+1:]:assert set(map(bytes,data[a]['raw'])).isdisjoint(set(map(bytes,data[b]['raw'])))
    for name,d in data.items():np.savez_compressed(root/(name+'.npz'),**{k:v for k,v in d.items() if k!='features'})
    metrics=[];times=[];oracles=[]
    roots=c['roots'][:1] if pilot else c['roots']
    for seed in roots:
        folder=root/str(seed);folder.mkdir();protocol=construction(c['protocol_seed']+seed)
        np.savez_compressed(folder/'protocol.npz',**protocol)
        torch.manual_seed(c['training_seed']+seed);initial=PartnerReceiver(Receiver());torch.save(initial.state_dict(),folder/'initial.pt')
        rng=np.random.default_rng(c['training_seed']+seed+1000000);indices=rng.integers(len(data['train']['labels']),size=(steps,c['batch_size']))
        random_ids=np.random.default_rng(c['training_seed']+seed+2000000).integers(2,size=indices.shape)
        np.savez_compressed(folder/'schedule.npz',indices=indices,random_ids=random_ids)
        for k in c['conflict_counts']:
            path=folder/str(k);path.mkdir();maps,perm=mapping(protocol,k);oracle=exact_limits(protocol,k);oracles.append({'root_seed':seed,'level':k,**oracle})
            cached={}
            for name,d in data.items():
                token,conflict=messages(protocol,k,d);cached[name]=torch.tensor(token)
                assert conflict.mean()==oracle['conflict'];np.savez_compressed(path/(name+'-messages.npz'),tokens=token,conflict=conflict)
            for condition in ['none','correct','random']:
                arm=path/condition;arm.mkdir();model=copy.deepcopy(initial);optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate']);logs=[];training_seconds=0.;evaluation_seconds=0.
                for step in range(steps+1):
                    if step:
                        at=time.monotonic();ix=indices[step-1];d=data['train'];x=d['features'][d['query_context'][ix]];token=cached['train'][ix];y=torch.tensor(d['labels'][ix]);value=random_ids[step-1] if condition=='random' else d['sender'][ix]
                        model.train();optimizer.zero_grad();logits=model(x,token,identity(value,condition));loss=torch.nn.functional.cross_entropy(logits,y);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),c['clip']);optimizer.step()
                        logs.append({'step':step,'loss':float(loss.detach()),'training_accuracy':float((logits.argmax(-1)==y).float().mean())});training_seconds+=time.monotonic()-at
                    if step not in points:continue
                    at=time.monotonic();torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'root_seed':seed,'level':k,'condition':condition,'config':c,'torch_rng':torch.get_rng_state()},arm/f'{step}.pt')
                    for name in ['validation','test']:
                        d=data[name];x=d['features'][d['query_context']];token=cached[name];_,conflict=messages(protocol,k,d)
                        modes=['correct','wrong'] if condition=='correct' else [condition]
                        for mode in modes:
                            value=d['random_id'] if mode=='random' else 1-d['sender'] if mode=='wrong' else d['sender']
                            pred,nll=infer(model,x,token,identity(value,condition),d['labels'])
                            np.savez_compressed(arm/f'{step}-{name}-{mode}.npz',prediction=pred,labels=d['labels'])
                            for stratum,mask in [('all',np.ones(len(pred),bool)),('conflicting',conflict),('nonconflicting',~conflict)]:
                                metrics.append(dict(root_seed=seed,level=k,measured_conflict=oracle['conflict'],condition=condition,evaluation_id=mode,step=step,split=name,stratum=stratum,n=int(mask.sum()),accuracy=float((pred[mask]==d['labels'][mask]).mean()) if mask.any() else None,nll=nll if stratum=='all' else None,parameters=sum(p.numel() for p in model.parameters())))
                    evaluation_seconds+=time.monotonic()-at
                pd.DataFrame(logs).to_csv(arm/'steps.csv',index=False);times.append({'root_seed':seed,'level':k,'condition':condition,'steps':steps,'training_seconds':training_seconds,'evaluation_seconds':evaluation_seconds})
                pd.DataFrame(times).to_csv(root/'timing.csv',index=False);pd.DataFrame(metrics).to_csv(root/'metrics.csv',index=False);write(root/'oracles.json',oracles)
            print('Completed root',seed,'conflict',oracle['conflict'],flush=True)
    assert all(sha(p)==h for p,h in sources.items());write(root/'sources.json',sources)
    write(root/'manifest.json',{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and p.name not in ['status.json','manifest.json']})
    size=sum(p.stat().st_size for p in root.rglob('*') if p.is_file());write(root/'status.json',{'status':'completed','pilot':pilot,'roots':len(roots),'models':len(roots)*15,'steps':steps,'seconds':time.monotonic()-started,'bytes':size,'sources_unchanged':True})
    if pilot:
        t=pd.DataFrame(times);minutes=(t.training_seconds.sum()/steps*c['steps']+t.evaluation_seconds.sum()/len(points)*len(c['checkpoints']))*len(c['roots'])/60
        storage=size/len(points)*len(c['checkpoints'])*len(c['roots'])/1024**2
        write(root/'projection.json',{'cpu_minutes':minutes,'storage_mb':storage,'within_gate':minutes<=c['max_projected_minutes'] and storage<=c['max_projected_storage_mb'],'method':'measured per-update training and per-checkpoint inference costs, all 10 roots/15 cells unchanged'})
    print(root,flush=True);return root


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true')
    try:run(p.parse_args().pilot)
    except Exception as error:
        if 'LAST_RUN' in globals():write(LAST_RUN/'status.json',{'status':'failed','reason':repr(error)})
        raise
