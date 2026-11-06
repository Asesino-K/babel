"""Supplementary random-at-train AND random-at-test evaluation, without retraining."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from babel.agents import Receiver
from babel.partner_receiver import PartnerReceiver
from babel.data import encode
from m9_mechanisms import ids,predict
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();root=Path(a.run);torch.set_num_threads(1)
assert json.loads((root/'status.json').read_text())['status']=='completed'
rows=[];hashes={};original=pd.read_csv(root/'metrics.csv')
for folder in root.iterdir():
 if not folder.is_dir() or not (folder/'test-messages.npz').exists():continue
 seed,direction=folder.name.split('-');arm=folder/'id_random';schedule=np.load(arm/'schedule.npz')
 for ckpath in arm.glob('*.pt'):
  ck=torch.load(ckpath,map_location='cpu',weights_only=False);model=PartnerReceiver(Receiver());model.load_state_dict(ck['receiver']);model.eval()
  for name in ['validation','test','shifted']:
   d=np.load(root/(name+'.npz'));messages=np.load(folder/(name+'-messages.npz'));x=encode(d['raw']);labels=d['labels']
   novel=np.isin((d['raw'][np.arange(len(labels)),labels,1]*3+d['raw'][np.arange(len(labels)),labels,2]).astype(int),[0,4,8])
   for metric in ['native','foreign']:
    pred=predict(model,x,torch.tensor(messages[metric]),ids('correct',schedule[name+'_random_id']))
    file=arm/f'{ck["step"]}-{name}-{metric}-random.npz';np.savez_compressed(file,prediction=pred,labels=labels);hashes[str(file.relative_to(root))]=hashlib.sha256(file.read_bytes()).hexdigest()
    base=original[(original.pair_seed==int(seed))&(original.direction==direction)&(original.arm=='id_random')&(original.step==ck['step'])&(original.split==name)&(original.metric==metric)&(original.stratum=='all')].iloc[0].to_dict()
    for stratum,mask in [('all',np.ones(len(labels),bool)),('novel_target',novel),('familiar_target',~novel)]:
     if stratum!='all' and name!='shifted':continue
     rows.append({**base,'evaluation_id':'random','stratum':stratum,'n':int(mask.sum()),'accuracy':float((pred[mask]==labels[mask]).mean()) if mask.any() else None})
pd.DataFrame(rows).to_csv(root/'random_identity_evaluation.csv',index=False)
hashes['random_identity_evaluation.csv']=hashlib.sha256((root/'random_identity_evaluation.csv').read_bytes()).hexdigest()
(root/'identity_evaluation_manifest.json').write_text(json.dumps({'files':hashes,'script':str(Path(__file__)),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2));print('Supplementary predictions',len(hashes)-1)
