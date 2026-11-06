"""Verify actual construction, exact limits, matched exposure and reloaded predictions."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from babel.agents import Receiver
from babel.partner_receiver import PartnerReceiver
from babel.controlled_protocol import mapping,messages,exact_limits
from babel.data import encode
from m93_controlled import infer,identity
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();root=Path(a.run);torch.set_num_threads(1);started=time.monotonic()
status=json.loads((root/'status.json').read_text());assert status['status']=='completed'
for file,h in json.loads((root/'manifest.json').read_text()).items():assert hashlib.sha256((root/file).read_bytes()).hexdigest()==h
# Archive hashes remain sufficient for the explicitly superseded engineering pilot.
for file,h in json.loads((root/'sources.json').read_text()).items():assert hashlib.sha256((root/'source'/file).read_bytes()).hexdigest()==h
metrics=pd.read_csv(root/'metrics.csv');oracles=json.loads((root/'oracles.json').read_text());data={n:dict(np.load(root/(n+'.npz'))) for n in ['train','validation','test']}
for d in data.values():d['features']=encode(d['raw'])
for i,n in enumerate(data):
 for other in list(data)[i+1:]:assert set(map(bytes,data[n]['raw'])).isdisjoint(set(map(bytes,data[other]['raw'])))
checked=0;initials=0
for folder in root.iterdir():
 if not folder.is_dir() or not (folder/'protocol.npz').exists():continue
 protocol=dict(np.load(folder/'protocol.npz'));seed=int(folder.name);schedule=np.load(folder/'schedule.npz');indices=schedule['indices'];initial=torch.load(folder/'initial.pt',map_location='cpu',weights_only=True)
 assert indices.shape==(status['steps'],32)
 for k in range(5):
  actual=exact_limits(protocol,k);saved=next(o for o in oracles if o['root_seed']==seed and o['level']==k)
  assert all(saved[key]==value for key,value in actual.items());assert actual['conflict']==k/4
  for name,d in data.items():
   token,conflict=messages(protocol,k,d);record=np.load(folder/str(k)/(name+'-messages.npz'));np.testing.assert_array_equal(record['tokens'],token);np.testing.assert_array_equal(record['conflict'],conflict)
  token,_=messages(protocol,k,data['train'])
  for ix in indices:
   assert np.unique(token[ix],axis=0,return_counts=True)[1].tolist()==[4]*8
   assert np.bincount(data['train']['target_type'][ix],minlength=8).tolist()==[4]*8
  for condition in ['none','correct','random']:
   arm=folder/str(k)/condition;logs=pd.read_csv(arm/'steps.csv');assert len(logs)==status['steps'] and np.isfinite(logs.loss).all()
   for checkpoint in arm.glob('*.pt'):
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False);model=PartnerReceiver(Receiver());model.load_state_dict(ck['model']);model.eval()
    assert sum(p.numel() for p in model.parameters())==30592
    if ck['step']==0:assert all(torch.equal(value,initial[key]) for key,value in ck['model'].items());initials+=1
    for name in ['validation','test']:
     d=data[name];token,conflict=messages(protocol,k,d);x=d['features'][d['query_context']]
     for mode in (['correct','wrong'] if condition=='correct' else [condition]):
      values=d['random_id'] if mode=='random' else 1-d['sender'] if mode=='wrong' else d['sender'];pred,nll=infer(model,x,torch.tensor(token),identity(values,condition),d['labels'])
      original=np.load(arm/f'{ck["step"]}-{name}-{mode}.npz');np.testing.assert_array_equal(pred,original['prediction']);np.testing.assert_array_equal(d['labels'],original['labels'])
      row=metrics[(metrics.root_seed==seed)&(metrics.level==k)&(metrics.condition==condition)&(metrics.evaluation_id==mode)&(metrics.step==ck['step'])&(metrics.split==name)&(metrics.stratum=='all')].iloc[0]
      accuracy=float((pred==d['labels']).mean());assert abs(accuracy-row.accuracy)<1e-12;assert abs(nll-row.nll)<1e-6
      if condition in ['none','random']:assert accuracy<=actual['no_identity']+1e-12
      checked+=1
out={'verified_prediction_files':checked,'identical_initial_models_checked':initials,'actual_conflict_and_exact_oracles_verified':True,'per_batch_frequencies_exact':True,'seconds':time.monotonic()-started}
(root/'verification.json').write_text(json.dumps(out,indent=2));print(out)
