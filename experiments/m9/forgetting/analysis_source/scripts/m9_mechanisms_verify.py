"""Reload actual checkpoints/predictions; verify budgets and immutable provenance."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from babel.agents import Receiver
from babel.partner_receiver import PartnerReceiver
from babel.data import encode
from m9_mechanisms import ids,predict
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();root=Path(a.run);torch.set_num_threads(1)
historical_checkpoints={};start=time.monotonic();status=json.loads((root/'status.json').read_text());assert status['status']=='completed'
for path,h in json.loads((root/'manifest.json').read_text()).items():assert hashlib.sha256((root/path).read_bytes()).hexdigest()==h
for path,h in json.loads((root/'sources.json').read_text()).items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
metrics=pd.read_csv(root/'metrics.csv')
if (root/'random_identity_evaluation.csv').exists():
 metrics=pd.concat([metrics,pd.read_csv(root/'random_identity_evaluation.csv')],ignore_index=True)
 supplement=json.loads((root/'identity_evaluation_manifest.json').read_text())
 for path,h in supplement['files'].items(): assert hashlib.sha256((root/path).read_bytes()).hexdigest()==h
 assert hashlib.sha256(Path(supplement['script']).read_bytes()).hexdigest()==supplement['script_sha256']
splits={n:np.load(root/(n+'.npz')) for n in ['validation','test','shifted']};checked=0
assert metrics.pair_seed.nunique()==(1 if status['pilot'] else 10)
assert len(metrics[['pair_seed','direction']].drop_duplicates())==status['directions']
for folder in sorted(root.glob('*-A*'))+sorted(root.glob('*-B*')):
 if not folder.is_dir():continue
 for armdir in folder.iterdir():
  if not armdir.is_dir():continue
  schedule=np.load(armdir/'schedule.npz');steps=pd.read_csv(armdir/'steps.csv');assert len(steps)==status['updates'];assert np.array_equal(steps.step,np.arange(1,len(steps)+1));np.testing.assert_array_equal(steps.native_example,schedule['native'])
  assert np.isfinite(steps.loss).all();assert ((steps.probe_native_prediction==steps.probe_label).astype(int)==steps.probe_native_accuracy).all()
  assert ((steps.probe_foreign_prediction==steps.probe_label).astype(int)==steps.probe_foreign_accuracy).all()
  ratio={'E0':0,'replay25':.25,'replay50':.5,'replay75':.75}.get(armdir.name,.5);assert schedule['native'].sum()==round(len(steps)*ratio)
  for ckpath in armdir.glob('*.pt'):
   ck=torch.load(ckpath,map_location='cpu',weights_only=False);kind=ck['kind'];model=Receiver() if kind=='plain' else PartnerReceiver(Receiver());model.load_state_dict(ck['receiver']);model.eval()
   if ck['arm']=='E0':
    old=Path(ck['config']['m31_run'])/f'{ck["pair_seed"]}-{ck["direction"]}-C2-{ck["step"]}.pt';historical_checkpoints[str(old)]=hashlib.sha256(old.read_bytes()).hexdigest();saved=torch.load(old,map_location='cpu',weights_only=False)
    assert all(torch.equal(v,saved['receiver'][k]) for k,v in ck['receiver'].items())
   assert ck['optimizer']['state']=={} if ck['step']==0 else bool(ck['optimizer']['state'])
   for name,d in splits.items():
    messages=np.load(folder/(name+'-messages.npz'));x=encode(d['raw'])
    for metric,mi in [('native',0),('foreign',1)]:
     for mode in (['correct','wrong','random'] if kind=='correct' else ['correct','random'] if armdir.name=='id_random' and (root/'random_identity_evaluation.csv').exists() else ['correct']):
      values=schedule[name+'_random_id'] if mode=='random' else np.full(len(d['labels']),1-mi if mode=='wrong' else mi)
      identity=ids('none' if kind=='none' else 'correct',values);pred=predict(model,x,torch.tensor(messages[metric]),identity)
      saved=np.load(armdir/f'{ck["step"]}-{name}-{metric}-{mode}.npz');np.testing.assert_array_equal(saved['labels'],d['labels']);np.testing.assert_array_equal(pred,saved['prediction'])
      row=metrics[(metrics.pair_seed==ck['pair_seed'])&(metrics.direction==ck['direction'])&(metrics.arm==ck['arm'])&(metrics.step==ck['step'])&(metrics.split==name)&(metrics.metric==metric)&(metrics.evaluation_id==mode)&(metrics.stratum=='all')].iloc[0]
      assert abs((pred==d['labels']).mean()-row.accuracy)<1e-12;checked+=1
params=metrics.groupby('arm').parameters.first();assert params.id_none==params.id_correct==params.id_random==params.E0+256
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in historical_checkpoints.items())
report={'exact_historical_E0_checkpoints':len(historical_checkpoints),'historical_checkpoint_hashes':historical_checkpoints,'verified_prediction_files':checked,'source_hashes_unchanged':True,'seconds':time.monotonic()-start,'directions':status['directions'],'updates_per_arm':status['updates']}
(root/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
