"""Bounded read-only historical replay and new protocol diagnostics."""
import argparse
import hashlib
import json
import platform
import time
import uuid
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from babel.audit import balanced_familiar_panel
from babel.contact import load, fingerprint
from babel.data import encode
from babel.agents import Receiver
from babel.interference import codes, joint, information, conflict, entropy, association


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.no_grad()
def predict(receiver,x,m):
    return torch.cat([receiver(x[i:i+256],m[i:i+256]).argmax(-1) for i in range(0,len(x),256)]).numpy()


def run(pilot=False):
    started=time.monotonic(); torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    config=yaml.safe_load(Path('configs/m9_stage1.yaml').read_text())
    root=Path('experiments/m9/protocol_interference')/('pilot-' if pilot else 'run-')
    root=root.parent/(root.name+uuid.uuid4().hex[:10]); root.mkdir()
    global LAST_RUN; LAST_RUN=root
    (root/'status.json').write_text(json.dumps({'status':'running','pilot':pilot}))
    (root/'config.yaml').write_text(yaml.safe_dump(config))
    (root/'environment.json').write_text(json.dumps({'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__,'threads':1,'device':'cpu'}))
    pairs=json.loads((Path(config['m2_run'])/'pairs.json').read_text()); pairs=pairs[:1] if pilot else pairs
    historical=Path(config['m31_run']); metrics=pd.read_csv(historical/'metrics.csv')
    sources={str(p):sha(p) for p in [Path('configs/m9_stage1.yaml'),Path('docs/research/M9_PREREGISTRATION.md'),Path('scripts/m9_stage1.py'),Path('src/babel/interference.py'),historical/'metrics.csv',historical/'verification.json']}
    panels={name:balanced_familiar_panel(config['episodes'],config[key]) for name,key in [('calibration','calibration_seed'),('test','test_seed')]}
    assert set(map(bytes,panels['calibration'][3])).isdisjoint(set(map(bytes,panels['test'][3])))
    for name,d in panels.items(): np.savez_compressed(root/(name+'.npz'),raw=d[3],labels=d[2].numpy())
    rows=[]; replay=[]; stochastic=[]; seen=0
    for pair in pairs:
        seed=pair['pair_seed']; models={}
        for pop in ['A','B']:
            path=Path(pair[pop])/'checkpoint.pt'; sources[str(path)]=sha(path); models[pop]=load(path)[:2]
        # Historical same-panel exact replay, including message production from original Senders.
        for direction in ['AB','BA']:
            s,r=direction; prefix=f'{seed}-{direction}'
            split=historical/f'{prefix}-final.npz'; sources[str(split)]=sha(split)
            d=np.load(split); x=encode(d['raw']); y=d['labels']; target=x[torch.arange(len(y)),torch.tensor(y)]
            msgs={metric:models[pop][0].tokens(target) for metric,pop in [('cross',s),('retention',r)]}
            for budget in [0,50,200,1000,5000]:
                path=historical/f'{prefix}-C2-{budget}.pt'; sources[str(path)]=sha(path)
                ck=torch.load(path,map_location='cpu',weights_only=False); receiver=Receiver(); receiver.load_state_dict(ck['receiver']); receiver.eval()
                for metric,msg in msgs.items():
                    file=historical/f'{prefix}-C2-{budget}-{metric}.csv'; sources[str(file)]=sha(file); saved=pd.read_csv(file)
                    np.testing.assert_array_equal(saved.label,y); np.testing.assert_array_equal(saved[['token_0','token_1','token_2']],msg.numpy())
                    pred=predict(receiver,x,msg); np.testing.assert_array_equal(saved.prediction,pred)
                    accuracy=float((pred==y).mean()); old=metrics.query('pair_seed==@seed and direction==@direction and condition=="C2" and budget==@budget and metric==@metric').accuracy.iloc[0]
                    assert abs(accuracy-old)<1e-7
                    if budget==0:
                        assert all(torch.equal(v,models[r][1].state_dict()[k]) for k,v in receiver.state_dict().items())
                    replay.append(dict(pair_seed=seed,direction=direction,budget=budget,metric=metric,accuracy=accuracy)); seen+=1
        # New shared objects: deterministic mappings, held-out attribute decoder and raw cross-play.
        messages={}
        for name,d in panels.items():
            target,x,y,raw=d; attr=(raw[np.arange(len(y)),y.numpy(),1]*3+raw[np.arange(len(y)),y.numpy(),2]).astype(int)
            messages[name]={pop:models[pop][0].tokens(target).numpy() for pop in ['A','B']}
            table=pd.DataFrame({'label':y.numpy(),'attribute':attr})
            for pop in ['A','B']:
                for j in range(3): table[f'{pop}_token_{j}']=messages[name][pop][:,j]
            table.to_csv(root/f'{seed}-{name}-messages.csv',index=False)
        test=panels['test']; y=test[2].numpy(); raw=test[3]; attr=(raw[np.arange(len(y)),y,1]*3+raw[np.arange(len(y)),y,2]).astype(int)
        a,b=[messages['test'][p] for p in ['A','B']]; tables={p:joint(messages['test'][p],attr) for p in ['A','B']}
        row={'pair_seed':seed,**conflict(tables['A'],tables['B']),'same_target_message_agreement':float((a==b).all(1).mean()),'token_agreement':float((a==b).mean())}
        for pop in ['A','B']:
            row.update({pop+'_'+k:v for k,v in information(tables[pop]).items()})
            sender=models[pop][0]; before=fingerprint(sender); n=config['stochastic_objects']; draws=[]
            torch.manual_seed(90421000+seed*2+(pop=='B')); sender.train()
            with torch.no_grad():
                for _ in range(config['stochastic_draws']): draws.append(sender(test[0][:n]).argmax(-1).numpy())
            sender.eval(); assert fingerprint(sender)==before
            sample=np.stack(draws); np.savez_compressed(root/f'{seed}-{pop}-stochastic.npz',tokens=sample)
            h=np.mean([entropy(np.unique(codes(sample[:,i]),return_counts=True)[1]/len(sample)) for i in range(n)])
            stochastic.append({'pair_seed':seed,'population':pop,'sampled_conditional_entropy_bits':h,'objects':n,'draws':len(sample)})
        cal=panels['calibration']; ca=(cal[3][np.arange(len(cal[2])),cal[2].numpy(),1]*3+cal[3][np.arange(len(cal[2])),cal[2].numpy(),2]).astype(int)
        for direction in ['AA','BB','AB','BA']:
            s,r=direction; msg=torch.tensor(messages['test'][s]); pred=predict(models[r][1],test[1],msg)
            np.savez_compressed(root/f'{seed}-{direction}-test.npz',tokens=msg.numpy(),prediction=pred,labels=y)
            row[direction+'_accuracy']=float((pred==y).mean())
            fitted=joint(messages['calibration'][r],ca); ix=codes(messages['test'][s]); supported=fitted.sum(1)[ix]>0
            # Explicit unseen-message fallback: most frequent calibration attribute, never test labels.
            decoder=fitted.argmax(1); decoder[fitted.sum(1)==0]=np.bincount(ca,minlength=9).argmax()
            row[direction+'_attribute_decoder_accuracy']=float((decoder[ix]==attr).mean()); row[direction+'_unseen_message_rate']=float((~supported).mean())
        sub=pd.DataFrame(replay).query('pair_seed==@seed')
        row['native_loss']=float(sub.query('budget==0 and metric=="retention"').accuracy.mean()-sub.query('budget==5000 and metric=="retention"').accuracy.mean())
        rows.append(row); print('Verified pair',seed,flush=True)
    for path,value in sources.items(): assert sha(path)==value
    pd.DataFrame(rows).to_csv(root/'pairs.csv',index=False); pd.DataFrame(replay).to_csv(root/'historical_replay.csv',index=False); pd.DataFrame(stochastic).to_csv(root/'stochastic.csv',index=False)
    stats=association([r['attribute_conflict'] for r in rows],[r['native_loss'] for r in rows],config['bootstrap_seed'],config['bootstrap_resamples'])
    (root/'association.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    (root/'sources.json').write_text(json.dumps(sources,indent=2))
    artifacts={str(p.relative_to(root)):sha(p) for p in root.iterdir() if p.is_file() and p.name!='status.json'}
    (root/'manifest.json').write_text(json.dumps(artifacts,indent=2))
    (root/'status.json').write_text(json.dumps({'status':'completed','pilot':pilot,'pairs':len(pairs),'historical_prediction_files':seen,'seconds':time.monotonic()-started,'sources_unchanged':True},indent=2))
    print(root,flush=True)
    return root


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--pilot',action='store_true')
    try: run(p.parse_args().pilot)
    except Exception as error:
        if 'LAST_RUN' in globals(): (LAST_RUN/'status.json').write_text(json.dumps({'status':'failed','reason':repr(error)}))
        raise
