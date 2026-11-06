"""Paired ten-root inference and calibration-only conflict diagnostics for E0–E2."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
import pandas as pd
os.environ.setdefault('MPLCONFIGDIR','/tmp/babel-m9-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from babel.interference import codes,joint
from babel.statistics import seed_interval

p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();root=Path(a.run)
status=json.loads((root/'status.json').read_text());assert status['status']=='completed' and not status['pilot']
c=__import__('yaml').safe_load((root/'config.yaml').read_text());frame=pd.read_csv(root/'metrics.csv')
if (root/'random_identity_evaluation.csv').exists(): frame=pd.concat([frame,pd.read_csv(root/'random_identity_evaluation.csv')],ignore_index=True)
frame['condition']=frame.arm+'@'+frame.evaluation_id
base=frame[(frame.stratum=='all')&(frame.evaluation_id=='correct')]
# Direction-level paired native/foreign metrics, before independent-root averaging.
wide=frame[frame.stratum=='all'].pivot(index=['pair_seed','direction','condition','split','step'],columns='metric',values='accuracy').reset_index()
initial=wide[wide.step==0][['pair_seed','direction','condition','split','native']].rename(columns={'native':'initial_native'})
wide=wide.merge(initial,on=['pair_seed','direction','condition','split']);wide['average']=(wide.native+wide.foreign)/2;wide['forgetting']=wide.initial_native-wide.native
wide.to_csv(root/'direction_outcomes.csv',index=False)
pair=wide.groupby(['pair_seed','condition','split','step'])[['native','foreign','average','forgetting']].mean().reset_index();pair.to_csv(root/'pair_outcomes.csv',index=False)
rng=np.random.default_rng(c['bootstrap_seed']);summaries=[]
for (condition,split,step),sub in pair.groupby(['condition','split','step']):
 for metric in ['native','foreign','average','forgetting']:
  summaries.append(dict(condition=condition,split=split,step=step,metric=metric,**seed_interval(sub[metric],rng,c['bootstrap_resamples'])))
summary=pd.DataFrame(summaries);summary.to_csv(root/'summary.csv',index=False)
# Fixed-grid adaptation speed, with explicit censoring; no invented intermediate crossing time.
speed=[]
for (seed,direction,condition,split),sub in wide.groupby(['pair_seed','direction','condition','split']):
 sub=sub.sort_values('step');hits=sub[sub.foreign>=.9]
 speed.append(dict(pair_seed=seed,direction=direction,condition=condition,split=split,foreign_auc=float(np.trapezoid(sub.foreign,sub.step)/c['steps']),first_grid_90=int(hits.step.iloc[0]) if len(hits) else None,censored=not len(hits),peak_grid_forgetting=float(sub.initial_native.iloc[0]-sub.native.min())))
speed=pd.DataFrame(speed);speed.to_csv(root/'adaptation_speed.csv',index=False)
speed_summary=[];speed_rng=np.random.default_rng(c['bootstrap_seed']+1)
for (condition,split),sub in speed.groupby(['condition','split']):
 for metric in ['foreign_auc','peak_grid_forgetting']:
  values=sub.groupby('pair_seed')[metric].mean();speed_summary.append(dict(condition=condition,split=split,metric=metric,**seed_interval(values,speed_rng,c['bootstrap_resamples'])))
pd.DataFrame(speed_summary).to_csv(root/'speed_summary.csv',index=False)
aucs=speed.groupby(['pair_seed','condition','split']).foreign_auc.mean().reset_index()
end=pair[pair.step==c['steps']].merge(aucs,on=['pair_seed','condition','split'])
contrasts=[('replay25@correct','E0@correct'),('replay50@correct','E0@correct'),('replay75@correct','E0@correct'),('id_correct@correct','id_none@correct'),('id_correct@correct','id_random@correct'),('id_correct@wrong','id_correct@correct'),('id_correct@random','id_correct@correct'),('id_none@correct','replay50@correct'),('id_correct@correct','id_random@random')]
contrasts_out=[];raw=[]
for split in ['test','shifted','validation']:
 for treatment,reference in contrasts:
  left=end[(end.split==split)&(end.condition==treatment)].set_index('pair_seed');right=end[(end.split==split)&(end.condition==reference)].set_index('pair_seed');assert len(left)==len(right)==10
  for metric in ['native','foreign','average','forgetting','foreign_auc']:
   delta=left[metric]-right[metric];assert delta.notna().all()
   est=seed_interval(delta,rng,c['bootstrap_resamples']);dz=float(delta.mean()/delta.std(ddof=1)) if delta.std(ddof=1)>0 else None
   contrasts_out.append(dict(treatment=treatment,reference=reference,split=split,metric=metric,paired_dz=dz,**est))
   raw.extend(dict(pair_seed=int(seed),treatment=treatment,reference=reference,split=split,metric=metric,difference=float(value)) for seed,value in delta.items())
pd.DataFrame(contrasts_out).to_csv(root/'contrasts.csv',index=False);pd.DataFrame(raw).to_csv(root/'paired_differences.csv',index=False)
# Calibration-based coarse conflict predictor; native test labels used for analysis only.
cal=np.load(Path(c['stage1_run'])/'calibration.npz');cy=cal['labels'];ct=(cal['raw'][np.arange(len(cy)),cy,1]*3+cal['raw'][np.arange(len(cy)),cy,2]).astype(int)
test=np.load(root/'test.npz');assert set(map(bytes,cal['raw'])).isdisjoint(set(map(bytes,test['raw'])))
y=test['labels'];attr=(test['raw'][np.arange(len(y)),y,1]*3+test['raw'][np.arange(len(y)),y,2]).astype(int);diagnostic=[]
for folder in root.iterdir():
 if not folder.is_dir() or not (folder/'test-messages.npz').exists():continue
 seed,direction=folder.name.split('-');seed=int(seed);native,foreign=direction[1],direction[0]
 calib=pd.read_csv(Path(c['stage1_run'])/f'{seed}-calibration-messages.csv');tab=joint(calib[[f'{foreign}_token_{j}' for j in range(3)]].to_numpy(),ct)
 norm=tab.sum(1);conditional=np.divide(tab,norm[:,None],out=np.zeros_like(tab),where=norm[:,None]>0)
 msg=np.load(folder/'test-messages.npz')['native'];key=codes(msg);seen=norm[key]>0;score=1-conditional[key,attr];score[~seen]=np.nan
 np.savez_compressed(folder/'conflict-diagnostic.npz',score=score,seen=seen,attributes=attr)
 for arm in folder.iterdir():
  if not arm.is_dir():continue
  for mode in (['correct','wrong','random'] if arm.name=='id_correct' else ['correct','random'] if arm.name=='id_random' else ['correct']):
   before=np.load(arm/f'0-test-native-{mode}.npz')['prediction'];after=np.load(arm/f'{c["steps"]}-test-native-{mode}.npz')['prediction'];eligible=before==y
   for group,mask in [('high',seen&(score>=.5)),('low',seen&(score<.5)),('unseen',~seen)]:
    mask=mask&eligible;n=int(mask.sum());lost=int(((after!=y)&mask).sum());diagnostic.append(dict(pair_seed=seed,direction=direction,condition=arm.name+'@'+mode,group=group,n=n,lost=lost,risk=lost/n if n else None))
diag=pd.DataFrame(diagnostic);diag.to_csv(root/'conflict_strata.csv',index=False)
risks=diag.pivot(index=['pair_seed','direction','condition'],columns='group',values='risk').reset_index();risks['high_minus_low']=risks.high-risks.low
riskpair=risks.groupby(['pair_seed','condition']).high_minus_low.mean().reset_index();riskpair.to_csv(root/'conflict_pair_differences.csv',index=False)
risk_summary=[]
for condition,sub in riskpair.groupby('condition'):
 valid=sub.high_minus_low.dropna();risk_summary.append(dict(condition=condition,usable_pairs=len(valid),**(seed_interval(valid,rng,c['bootstrap_resamples']) if len(valid)>1 else {'mean':float(valid.mean()) if len(valid) else None,'low':None,'high':None})))
pd.DataFrame(risk_summary).to_csv(root/'conflict_summary.csv',index=False)
# Support-shift strata are never silently pooled into IID conclusions.
strata=frame[(frame.split=='shifted')&(frame.step==c['steps'])].groupby(['pair_seed','condition','metric','stratum']).accuracy.mean().reset_index();strata.to_csv(root/'shifted_pair_strata.csv',index=False)
strata_summary=[]
for (condition,metric,stratum),sub in strata.groupby(['condition','metric','stratum']): strata_summary.append(dict(condition=condition,metric=metric,stratum=stratum,**seed_interval(sub.accuracy,rng,c['bootstrap_resamples'])))
pd.DataFrame(strata_summary).to_csv(root/'shifted_strata_summary.csv',index=False)
colors=['#245c6a','#b87037','#52865b','#945f8b','#706f4e']
for title,conditions,file in [('Native replay',[v+'@correct' for v in ['E0','replay25','replay50','replay75']],'replay'),('Partner identity',['id_none@correct','id_random@correct','id_correct@correct','id_correct@wrong','replay50@correct'],'identity')]:
 fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
 for ax,metric in zip(axes,['native','foreign']):
  for condition,color in zip(conditions,colors):
   sub=summary[(summary.condition==condition)&(summary.split=='test')&(summary.metric==metric)].sort_values('step');ax.plot(sub.step,100*sub['mean'],marker='o',label={'E0@correct':'No replay','replay25@correct':'25% replay','replay50@correct':'50% replay, base Receiver','replay75@correct':'75% replay','id_none@correct':'No identity','id_random@correct':'Random ID training / true eval','id_correct@correct':'Correct identity','id_correct@wrong':'Wrong ID at evaluation'}[condition],color=color);ax.fill_between(sub.step,100*sub.low,100*sub.high,alpha=.1,color=color)
  ax.set(xlabel='Updates (symlog scale)',ylabel='Held-out accuracy (%)',ylim=(0,105),title=title+' — '+metric);ax.set_xscale('symlog',linthresh=50);ax.set_xlim(0,c['steps']);ax.set_xticks([0,50,200,1000,5000],['0','50','200','1,000','5,000']);ax.grid(alpha=.15)
 axes[1].legend(fontsize=8);fig.savefig(root/(file+'.png'),dpi=180);fig.savefig(root/(file+'.pdf'));plt.close(fig)
files=['direction_outcomes.csv','pair_outcomes.csv','summary.csv','adaptation_speed.csv','speed_summary.csv','contrasts.csv','paired_differences.csv','conflict_strata.csv','conflict_pair_differences.csv','conflict_summary.csv','shifted_pair_strata.csv','shifted_strata_summary.csv','replay.png','replay.pdf','identity.png','identity.pdf']
files += [str(p.relative_to(root)) for p in root.glob('*/conflict-diagnostic.npz')]
analysis_sources=[Path(__file__),Path(c['stage1_run'])/'calibration.npz',Path('src/babel/interference.py'),Path('src/babel/statistics.py'),Path('scripts/m9_identity_evaluation.py'),root/'random_identity_evaluation.csv',root/'identity_evaluation_manifest.json']+list(Path(c['stage1_run']).glob('*-calibration-messages.csv'))
(root/'analysis_sources.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in analysis_sources},indent=2));files.append('analysis_sources.json')
manifest={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files};manifest['analysis_script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(root/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2));print('Analysis complete',root)
