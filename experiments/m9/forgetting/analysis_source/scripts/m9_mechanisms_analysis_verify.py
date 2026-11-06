"""Independent bootstrap implementation and raw-metric consistency checks."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();root=Path(a.run);c=yaml.safe_load((root/'config.yaml').read_text())
for name,h in json.loads((root/'analysis_manifest.json').read_text()).items():
 path=Path('scripts/m9_mechanisms_analyze.py') if name=='analysis_script_sha256' else root/name
 assert hashlib.sha256(path.read_bytes()).hexdigest()==h
for path,h in json.loads((root/'analysis_sources.json').read_text()).items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
m=pd.concat([pd.read_csv(root/'metrics.csv'),pd.read_csv(root/'random_identity_evaluation.csv')]);m['condition']=m.arm+'@'+m.evaluation_id
w=m[m.stratum=='all'].pivot(index=['pair_seed','direction','condition','split','step'],columns='metric',values='accuracy').reset_index()
b=w[w.step==0][['pair_seed','direction','condition','split','native']].rename(columns={'native':'initial_native'});w=w.merge(b,on=['pair_seed','direction','condition','split']);w['average']=(w.native+w.foreign)/2;w['forgetting']=w.initial_native-w.native
pair=w.groupby(['pair_seed','condition','split','step'])[['native','foreign','average','forgetting']].mean().reset_index()
pair.columns.name=None;saved=pd.read_csv(root/'pair_outcomes.csv');pd.testing.assert_frame_equal(pair,saved,check_exact=False,atol=1e-12,rtol=1e-12)
rng=np.random.default_rng(c['bootstrap_seed']);summary=pd.read_csv(root/'summary.csv');count=0
# Recompute intervals directly, without the project's seed_interval helper.
def check(values,row):
 global count
 values=np.asarray(values);assert len(values)==10
 draws=rng.integers(0,10,size=(10000,10));lo,hi=np.quantile(np.mean(values[draws],axis=1),[.025,.975])
 for actual,key in [(values.mean(),'mean'),(values.std(ddof=1),'sd'),(lo,'low'),(hi,'high')]:assert abs(actual-row[key])<1e-12
 count+=1
for (condition,split,step),sub in pair.groupby(['condition','split','step']):
 for metric in ['native','foreign','average','forgetting']:
  row=summary[(summary.condition==condition)&(summary.split==split)&(summary.step==step)&(summary.metric==metric)].iloc[0];check(sub[metric],row)
speed=[]
for (seed,direction,condition,split),sub in w.groupby(['pair_seed','direction','condition','split']):
 sub=sub.sort_values('step');speed.append(dict(pair_seed=seed,condition=condition,split=split,foreign_auc=np.trapezoid(sub.foreign,sub.step)/5000,peak_grid_forgetting=sub.initial_native.iloc[0]-sub.native.min()))
auc=pd.DataFrame(speed).groupby(['pair_seed','condition','split']).foreign_auc.mean().reset_index();end=pair[pair.step==5000].merge(auc,on=['pair_seed','condition','split'])
contrasts=pd.read_csv(root/'contrasts.csv');order=[('replay25@correct','E0@correct'),('replay50@correct','E0@correct'),('replay75@correct','E0@correct'),('id_correct@correct','id_none@correct'),('id_correct@correct','id_random@correct'),('id_correct@wrong','id_correct@correct'),('id_correct@random','id_correct@correct'),('id_none@correct','replay50@correct'),('id_correct@correct','id_random@random')]
for split in ['test','shifted','validation']:
 for treatment,reference in order:
  left=end[(end.split==split)&(end.condition==treatment)].set_index('pair_seed');right=end[(end.split==split)&(end.condition==reference)].set_index('pair_seed')
  for metric in ['native','foreign','average','forgetting','foreign_auc']:
   row=contrasts[(contrasts.split==split)&(contrasts.treatment==treatment)&(contrasts.reference==reference)&(contrasts.metric==metric)].iloc[0];check(left[metric]-right[metric],row)
rng=np.random.default_rng(c['bootstrap_seed']+1);ss=pd.read_csv(root/'speed_summary.csv')
for (condition,split),sub in pd.DataFrame(speed).groupby(['condition','split']):
 for metric in ['foreign_auc','peak_grid_forgetting']:
  row=ss[(ss.condition==condition)&(ss.split==split)&(ss.metric==metric)].iloc[0];check(sub.groupby('pair_seed')[metric].mean(),row)
diag=pd.read_csv(root/'conflict_strata.csv');assert (diag.lost<=diag.n).all()
for row in diag.itertuples():
 assert (np.isnan(row.risk) if row.n==0 else abs(row.risk-row.lost/row.n)<1e-12)
for file in root.glob('*/conflict-diagnostic.npz'):
 d=np.load(file);assert np.isnan(d['score'][~d['seen']]).all();assert ((d['score'][d['seen']]>=0)&(d['score'][d['seen']]<=1)).all()
report={'verified_bootstrap_intervals':count,'independent_units':10,'raw_metrics_and_pair_aggregation_match':True,'method':'Independent NumPy bootstrap, same recorded random seed and group ordering'}
(root/'analysis_verification.json').write_text(json.dumps(report,indent=2));print(report)
