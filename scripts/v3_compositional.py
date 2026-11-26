"""Matched curriculum/direct GRU study with held-out semantic partitions."""
import argparse,copy,json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch,yaml
from babel.agents import Sender,Receiver
from babel.compositional import dataset,semantics


def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False))


@torch.no_grad()
def evaluate(s,r,d,control='normal'):
    s.eval();r.eval();m=s.tokens(d[0]);g=torch.Generator().manual_seed(400)
    if control=='shuffled':m=m[torch.randperm(len(m),generator=g)]
    if control=='no_message':m=torch.zeros_like(m)
    if control.startswith('position'):m=m.clone();m[:,int(control[-1])]=0
    candidates=d[1].clone()
    if control=='no_spatial':candidates[:,:,20:24]=0
    p=r(candidates,m).softmax(-1)
    return float((p.argmax(-1)==d[2]).float().mean()),m,p


def run(a):
    start=time.monotonic();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    c=yaml.safe_load(Path(a.config).read_text());root=Path(a.output);root.mkdir(parents=True,exist_ok=False);write(root/'config.json',c)
    steps=c['pilot_updates'] if a.pilot else c['updates'];rows=[];history=[]
    seeds=c['seeds'][:1] if a.pilot else c['seeds']
    for seed in seeds:
        data={l:{k:dataset(c['train_size'] if k=='train' else c['validation_size'] if k=='validation' else c['test_size'],seed,k,l) for k in (['train','validation','iid'] if l==1 else ['train','validation','iid','attribute','relation'] if l==3 else ['train','validation','iid','attribute'])} for l in [1,2,3]}
        for arm in ['simple','direct','curriculum']:
            torch.manual_seed(seed*100+11);s=Sender(c['hidden'],c['vocabulary'],c['length'],24)
            torch.manual_seed(seed*100+12);r=Receiver(c['hidden'],c['vocabulary'],c['length'],24)
            opt=torch.optim.Adam(list(s.parameters())+list(r.parameters()),lr=c['learning_rate']);rng=np.random.default_rng(seed)
            best=-1;state=None;folder=root/f'{seed}-{arm}';folder.mkdir()
            for step in range(1,steps+1):
                level=1 if arm=='simple' else (min(3,1+(step-1)*3//steps) if arm=='curriculum' else 3)
                d=data[level]['train'];ix=torch.tensor(rng.integers(len(d[2]),size=c['batch_size']));s.train();r.train();opt.zero_grad();scores=r(d[1][ix],s(d[0][ix],1-.5*step/steps));loss=torch.nn.functional.cross_entropy(scores,d[2][ix]);loss.backward();torch.nn.utils.clip_grad_norm_(list(s.parameters())+list(r.parameters()),5);opt.step()
                if step==1 or step%max(1,steps//9)==0:
                    val=evaluate(s,r,data[1 if arm=='simple' else 3]['validation'])[0];history.append(dict(seed=seed,arm=arm,step=step,level=level,loss=float(loss.detach()),validation=val))
                    if val>best:best=val;state={'sender':copy.deepcopy(s.state_dict()),'receiver':copy.deepcopy(r.state_dict()),'step':step,'optimizer':copy.deepcopy(opt.state_dict())}
            s.load_state_dict(state['sender']);r.load_state_dict(state['receiver']);torch.save({**state,'config':c,'seed':seed,'arm':arm},folder/'checkpoint.pt')
            level=1 if arm=='simple' else 3
            for split,d in data[level].items():
                if split in ['train','validation']:continue
                for control in ['normal','no_message','shuffled','no_spatial']+[f'position{i}' for i in range(c['length'])]:
                    acc,m,p=evaluate(s,r,d,control);rows.append(dict(seed=seed,arm=arm,split=split,control=control,accuracy=acc,diversity=len(torch.unique(m,dim=0))/len(m)))
                    np.savez_compressed(folder/f'{split}-{control}.npz',messages=m.numpy(),probabilities=p.numpy(),labels=d[2].numpy(),scenes=d[3])
                    if control=='normal':
                        trace=[dict(schema='babel-compositional-v1',level=level,category=split,scene=d[3][i].tolist(),target_semantics=semantics(d[3][i,int(d[2][i])],level),target_index=int(d[2][i]),message=m[i].tolist(),prediction=int(p[i].argmax()),probabilities=p[i].tolist(),checkpoint=str(folder/'checkpoint.pt'),visibility='target_semantics and target_index are evaluator-only, never Receiver inputs') for i in range(24)]
                        write(folder/f'{split}-trace.json',trace)
    df=pd.DataFrame(rows);df.to_csv(root/'metrics.csv',index=False);pd.DataFrame(history).to_csv(root/'learning.csv',index=False)
    summary=[];rng=np.random.default_rng(190)
    for keys,g in df.groupby(['arm','split','control']):
        x=g.accuracy.to_numpy();bs=rng.choice(x,(c['bootstrap_resamples'],len(x)),replace=True).mean(1);summary.append(dict(arm=keys[0],split=keys[1],control=keys[2],mean=float(x.mean()),low=float(np.quantile(bs,.025)),high=float(np.quantile(bs,.975)),seeds=len(x)))
    write(root/'summary.json',summary);elapsed=time.monotonic()-start
    write(root/'status.json',{'status':'complete','pilot':a.pilot,'seconds':elapsed,'projected_full_minutes':elapsed*len(c['seeds'])*(c['updates']/steps)/60 if a.pilot else elapsed/60})
    files=['src/babel/compositional.py','src/babel/agents.py','scripts/v3_compositional.py',a.config];write(root/'sources.json',{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/v3_compositional.yaml');p.add_argument('--output',required=True);p.add_argument('--pilot',action='store_true');run(p.parse_args())
