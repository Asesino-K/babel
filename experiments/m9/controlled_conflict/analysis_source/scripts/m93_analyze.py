"""Root-paired effects, exact-limit decomposition and controlled-conflict figures."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
import pandas as pd
os.environ.setdefault('MPLCONFIGDIR','/tmp/babel-m93-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from babel.controlled_protocol import mapping

p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();root=Path(a.run);c=__import__('yaml').safe_load((root/'config.yaml').read_text());assert json.loads((root/'status.json').read_text())['status']=='completed'
m=pd.read_csv(root/'metrics.csv');m=m[(m.split=='test')&(m.step==c['steps'])].copy();m['case']=np.where(m.condition=='correct',m.evaluation_id,m.condition)
assert m.root_seed.nunique()==10
roots=sorted(m.root_seed.unique());rng=np.random.default_rng(c['bootstrap_seed']);boot=rng.integers(10,size=(c['bootstrap_resamples'],10));np.savez_compressed(root/'bootstrap_indices.npz',indices=boot,roots=roots)
def estimate(values):
 v=np.asarray(values,dtype=float);v=v[np.isfinite(v)]
 if not len(v):return dict(mean=None,sd=None,low=None,high=None,roots=0)
 assert len(v)==10
 sample=v[boot].mean(1)
 return dict(mean=float(v.mean()),sd=float(v.std(ddof=1)),low=float(np.quantile(sample,.025)),high=float(np.quantile(sample,.975)),roots=10)
summary=[]
for (level,case,stratum),sub in m.groupby(['level','case','stratum']):
 sub=sub.sort_values('root_seed');row=estimate(sub.accuracy);summary.append(dict(level=level,conflict=level/4,case=case,stratum=stratum,**row))
summary=pd.DataFrame(summary);summary.to_csv(root/'accuracy_summary.csv',index=False)
wide=m[m.stratum=='all'].pivot(index=['root_seed','level','measured_conflict'],columns='case',values='accuracy').reset_index();wide['benefit']=wide.correct-wide.none;wide['benefit_vs_random']=wide.correct-wide.random;wide['wrong_penalty']=wide.wrong-wide.correct
wide['optimal_benefit']=wide.measured_conflict/2;wide['no_id_limit']=1-wide.measured_conflict/2;wide['no_id_gap']=wide.no_id_limit-wide.none;wide['correct_id_gap']=1-wide.correct;wide['random_id_gap']=wide.no_id_limit-wide.random;wide['benefit_residual']=wide.benefit-wide.optimal_benefit
assert np.allclose(wide.benefit_residual,wide.no_id_gap-wide.correct_id_gap)
wide.to_csv(root/'root_effects.csv',index=False);effects=[]
for level,sub in wide.groupby('level'):
 for metric in ['benefit','benefit_vs_random','wrong_penalty','no_id_gap','correct_id_gap','random_id_gap','benefit_residual']:
  effects.append(dict(level=level,conflict=level/4,metric=metric,**estimate(sub.sort_values('root_seed')[metric])))
effects=pd.DataFrame(effects);effects.to_csv(root/'effect_summary.csv',index=False)
slopes=[]
for seed,sub in wide.groupby('root_seed'):
 sub=sub.sort_values('level');x=sub.measured_conflict.to_numpy();xc=x-x.mean();row={'root_seed':int(seed)}
 for metric in ['benefit','benefit_vs_random']:
  values=sub[metric].to_numpy();slope=float(xc@values/(xc@xc));row[metric+'_slope']=slope;row[metric+'_endpoint_change']=float(values[-1]-values[0])
 row['slope_minus_optimal']=row['benefit_slope']-.5;slopes.append(row)
slopes=pd.DataFrame(slopes);slopes.to_csv(root/'root_trends.csv',index=False);trends={key:estimate(slopes.sort_values('root_seed')[key]) for key in slopes if key!='root_seed'}
(root/'trend_summary.json').write_text(json.dumps(trends,indent=2,allow_nan=False))
# True type confusion and identity counterfactuals from actual saved model predictions.
d=dict(np.load(root/'test.npz'));types=d['context_types'][d['query_context']];true=d['target_type'];confusions=[];switches=[];examples=[];maps=[]
for seed in roots:
 folder=root/str(seed);protocol=dict(np.load(folder/'protocol.npz'))
 for k in range(5):
  codes,perm=mapping(protocol,k);conflict=perm[true]!=true
  for t,token in enumerate(codes[0]):maps.append(dict(root_seed=int(seed),level=k,message=' '.join(map(str,token)),A_type=t,B_type=int(perm[t]),conflicting=bool(perm[t]!=t)))
  predictions={case:np.load(folder/str(k)/('correct' if case in ['correct','wrong'] else case)/f'{c["steps"]}-test-{case}.npz')['prediction'] for case in ['none','correct','random','wrong']}
  correct=predictions['correct'];wrong=predictions['wrong']
  for label,mask in [('all',np.ones(len(true),bool)),('conflicting',conflict),('nonconflicting',~conflict)]:switches.append(dict(root_seed=int(seed),level=k,stratum=label,n=int(mask.sum()),switch_rate=float((correct[mask]!=wrong[mask]).mean()) if mask.any() else None))
  for t in range(8):
   j=int(np.flatnonzero((d['sender']==0)&(true==t))[0]);examples.append(dict(root_seed=int(seed),level=k,message=' '.join(map(str,codes[0,t])),candidate_types=' '.join(map(str,types[j])),target_ID0=t,target_ID1=int(perm[t]),predicted_type_ID0=int(types[j,correct[j]]),predicted_type_ID1=int(types[j,wrong[j]])))
  for case,pred in predictions.items():
   predtype=types[np.arange(len(pred)),pred];matrix=np.zeros((8,8),dtype=int);np.add.at(matrix,(true,predtype),1)
   for t in range(8):
    for q in range(8):confusions.append(dict(root_seed=int(seed),level=k,case=case,true_type=t,predicted_type=q,count=int(matrix[t,q]),row_probability=float(matrix[t,q]/matrix[t].sum())))
pd.DataFrame(confusions).to_csv(root/'confusions.csv',index=False);pd.DataFrame(switches).to_csv(root/'identity_switches.csv',index=False);pd.DataFrame(examples).to_csv(root/'counterfactual_predictions.csv',index=False);pd.DataFrame(maps).to_csv(root/'protocol_mappings.csv',index=False)
switch_summary=[]
for (k,stratum),sub in pd.DataFrame(switches).groupby(['level','stratum']):switch_summary.append(dict(level=k,stratum=stratum,**estimate(sub.sort_values('root_seed').switch_rate)))
pd.DataFrame(switch_summary).to_csv(root/'identity_switch_summary.csv',index=False)
# Okabe–Ito colors plus marker/line redundancy; exact curves have no statistical CI.
colors={'none':'#0072B2','correct':'#009E73','random':'#E69F00','wrong':'#D55E00'};labels={'none':'No identity','correct':'Correct identity','random':'Random identity','wrong':'Incorrect ID at evaluation'};markers={'none':'o','correct':'s','random':'D','wrong':'^'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
figures=[]
def save(fig,name):
 for ext in ['png','pdf','svg']:fig.savefig(root/(name+'.'+ext),bbox_inches='tight')
 plt.close(fig);figures.extend([name+'.'+ext for ext in ['png','pdf','svg']])
def line(ax,sub,label,color,marker='o',scale=100):
 ax.set_xticks([0,25,50,75,100]);ax.plot(sub.conflict*100,sub['mean']*scale,marker=marker,markerfacecolor='none' if marker=='D' else color,linestyle='--' if marker=='D' else '-',label=label,color=color);ax.fill_between(sub.conflict*100,sub.low*scale,sub.high*scale,color=color,alpha=.15)
fig,ax=plt.subplots(figsize=(6.4,4.4),layout='constrained');line(ax,effects[effects.metric=='benefit'].sort_values('level'),'Observed paired ID benefit',colors['correct']);ax.plot([0,100],[0,50],'--',color='black',label='Exact optimal benefit c/2');ax.set(xlabel='Measured conditional conflict (%)',ylabel='Identity benefit (percentage points)',title='Controlled ambiguity and identity benefit');ax.legend();save(fig,'identity_benefit')
fig,ax=plt.subplots(figsize=(7.3,4.5),layout='constrained')
for case in colors:line(ax,summary[(summary.case==case)&(summary.stratum=='all')].sort_values('level'),labels[case],colors[case],markers[case])
ax.plot([0,100],[100,50],'k--',alpha=.7,label='Exact no-ID / random-ID limit');ax.axhline(100,color='gray',ls=':',label='Exact true-ID limit');ax.set(xlabel='Measured conditional conflict (%)',ylabel='Test accuracy (%)',ylim=(-2,104),title='Matched neural conditions');ax.legend(fontsize=8);save(fig,'accuracy_conditions')
fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
for case,gap in [('none','no_id_gap'),('correct','correct_id_gap'),('random','random_id_gap')]:
 bound=np.ones(len(wide)) if case=='correct' else wide.no_id_limit;axes[0].scatter(bound*100,wide[case]*100,color=colors[case],marker=markers[case],alpha=.5,label=labels[case]);line(axes[1],effects[effects.metric==gap].sort_values('level'),labels[case],colors[case],markers[case])
axes[0].plot([45,100],[45,100],'k--');axes[0].set(xlabel='Exact optimal accuracy (%)',ylabel='Observed accuracy (%)',title='One point per root and level');axes[1].axhline(0,color='black',ls='--');axes[1].set(xlabel='Conflict (%)',ylabel='Optimal minus observed (points)',title='Optimization/approximation gap');axes[0].legend(fontsize=8);save(fig,'optimality_gaps')
fig,axes=plt.subplots(1,2,figsize=(10,4.1),layout='constrained')
for ax,stratum in zip(axes,['conflicting','nonconflicting']):
 for case in colors:
  sub=summary[(summary.case==case)&(summary.stratum==stratum)].sort_values('level').copy();sub['mean'],sub['low'],sub['high']=1-sub['mean'],1-sub.high,1-sub.low;line(ax,sub,labels[case],colors[case],markers[case])
 ax.set(xlabel='Conflict (%)',ylabel='Error (%)',ylim=(-2,104),title=stratum+' messages')
axes[1].legend(fontsize=8);save(fig,'conflicting_errors')
fig,ax=plt.subplots(figsize=(10,3.7),layout='constrained');ax.axis('off');first=roots[0];table=pd.DataFrame(maps);table=table[table.root_seed==first];cell=[]
for t in range(8):
 rows=table[table.A_type==t].sort_values('level');cell.append([rows.message.iloc[0],f'{t} ({t//3},{t%3})']+[f'{int(v)} ({int(v)//3},{int(v)%3})' for v in rows.B_type])
tab=ax.table(cellText=cell,colLabels=['Message','A: type (shape,size)']+[f'B: {k*25}% conflict' for k in range(5)],cellLoc='center',loc='center');tab.auto_set_font_size(False);tab.set_fontsize(8);tab.scale(1,1.5)
for t in range(8):
 for k in range(5):
  if int(table[(table.A_type==t)&(table.level==k)].B_type.iloc[0])!=t:tab[t+1,k+2].set_facecolor('#E69F0040')
ax.set_title(f'Representative mapping, preregistered first root {first} — same message, different reference');save(fig,'protocol_mapping')
cm=pd.DataFrame(confusions).groupby(['level','case','true_type','predicted_type']).row_probability.mean().reset_index();fig,axes=plt.subplots(4,5,figsize=(13,10),layout='constrained')
for row,case in enumerate(colors):
 for k in range(5):
  matrix=cm[(cm.level==k)&(cm.case==case)].pivot(index='true_type',columns='predicted_type',values='row_probability').to_numpy();im=axes[row,k].imshow(matrix,vmin=0,vmax=1,cmap='cividis');axes[row,k].set_xticks(range(8));axes[row,k].set_yticks(range(8));axes[row,k].tick_params(labelsize=6)
  if row==0:axes[row,k].set_title(f'{k*25}% conflict')
  if k==0:axes[row,k].set_ylabel(labels[case]+'\nTrue type',fontsize=8)
  if row==3:axes[row,k].set_xlabel('Predicted type',fontsize=8)
fig.colorbar(im,ax=axes,shrink=.55,label='Mean within-root row probability');save(fig,'confusion_matrices')
files=['accuracy_summary.csv','root_effects.csv','effect_summary.csv','root_trends.csv','trend_summary.json','confusions.csv','identity_switches.csv','counterfactual_predictions.csv','protocol_mappings.csv','identity_switch_summary.csv','bootstrap_indices.npz']+figures
(root/'analysis_manifest.json').write_text(json.dumps({'files':{f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files},'script':str(Path(__file__)),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2));print('Analysis complete',root)
