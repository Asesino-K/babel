"""Independent check from final predictions, known posteriors and root bootstrap."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations,permutations,product
import numpy as np
import pandas as pd
import torch
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();root=Path(a.run)
man=json.loads((root/'analysis_manifest.json').read_text())
for file,h in man['files'].items():assert hashlib.sha256((root/file).read_bytes()).hexdigest()==h
assert hashlib.sha256(Path(man['script']).read_bytes()).hexdigest()==man['script_sha256']
d=dict(np.load(root/'test.npz'));source=d['sender'];y=d['labels'];x=d['context_types'][d['query_context']];t=d['target_type'];bootstrap=np.load(root/'bootstrap_indices.npz');seeds=bootstrap['roots'];ix=bootstrap['indices'];assert len(seeds)==10 and ix.shape==(10000,10) and len(np.unique(ix,axis=0))>9000
records=[];oracle_count=0;initial_fingerprints=set();protocol_fingerprints=set()
for seed in seeds:
 folder=root/str(seed);proto=np.load(folder/'protocol.npz');code=proto['codebook'];order=proto['swap_order']
 initial=torch.load(folder/'initial.pt',map_location='cpu',weights_only=True);initial_fingerprints.add(hashlib.sha256(b''.join(v.numpy().tobytes() for v in initial.values())).hexdigest());protocol_fingerprints.add(hashlib.sha256(code.tobytes()+order.tobytes()).hexdigest())
 reference_inputs=None
 for k in range(5):
  perm=np.arange(8)
  for pair in order[:k]:i=int(pair)*2;perm[i:i+2]=perm[i:i+2][::-1]
  maps=np.stack([code,code[perm]]);test_tokens=maps[source,t]
  inputs=Counter((int(ctx),int(s),int(r),tuple(msg)) for ctx,s,r,msg in zip(d['query_context'],source,d['random_id'],test_tokens))
  if reference_inputs is None:reference_inputs=inputs
  else:assert inputs==reference_inputs
  table=defaultdict(Counter);with_id=defaultdict(Counter);states=0
  # Separate enumeration implementation: no analytical limit helper called.
  for pairs in combinations(range(4),2):
   for candidates in permutations([2*p+j for p in pairs for j in [0,1]]):
    for target,s in product(range(4),range(2)):
     key=(tuple(maps[s,candidates[target]]),candidates);table[key][target]+=1;with_id[(key,s)][target]+=1;states+=1
  measured=sum(sum(v.values()) for v in table.values() if len(v)>1)/states
  limit=sum(max(v.values()) for v in table.values())/states;correctlimit=sum(max(v.values()) for v in with_id.values())/states
  assert measured==k/4 and limit==1-measured/2 and correctlimit==1;oracle_count+=1
  for case in ['none','correct','random','wrong']:
   folderarm=folder/str(k)/('correct' if case=='wrong' else case);files=sorted(folderarm.glob('*-test-'+case+'.npz'),key=lambda p:int(p.name.split('-')[0]));pred=np.load(files[-1])['prediction'];conflict=perm[t]!=t
   for stratum,mask in [('all',np.ones(len(y),bool)),('conflicting',conflict),('nonconflicting',~conflict)]:records.append(dict(root_seed=int(seed),level=k,case=case,stratum=stratum,accuracy=float((pred[mask]==y[mask]).mean()) if mask.any() else np.nan))
assert len(initial_fingerprints)==len(protocol_fingerprints)==10
raw=pd.DataFrame(records);summary=pd.read_csv(root/'accuracy_summary.csv');checked=0
def check(values,row):
 global checked
 values=np.asarray(values,dtype=float);values=values[np.isfinite(values)]
 if not len(values):assert pd.isna(row['mean']) and row.roots==0;return
 assert len(values)==10 and row.roots==10
 lo,hi=np.quantile(values[ix].mean(1),[.025,.975])
 for computed,key in [(values.mean(),'mean'),(values.std(ddof=1),'sd'),(lo,'low'),(hi,'high')]:assert abs(computed-row[key])<1e-12
 checked+=1
for (k,case,stratum),sub in raw.groupby(['level','case','stratum']):check(sub.sort_values('root_seed').accuracy,summary[(summary.level==k)&(summary.case==case)&(summary.stratum==stratum)].iloc[0])
w=raw[raw.stratum=='all'].pivot(index=['root_seed','level'],columns='case',values='accuracy').reset_index();w['benefit']=w.correct-w.none;w['benefit_vs_random']=w.correct-w.random;w['wrong_penalty']=w.wrong-w.correct;w['no_id_gap']=1-w.level/8-w.none;w['correct_id_gap']=1-w.correct;w['random_id_gap']=1-w.level/8-w.random;w['benefit_residual']=w.benefit-w.level/8
s=pd.read_csv(root/'effect_summary.csv')
for k,sub in w.groupby('level'):
 for metric in ['benefit','benefit_vs_random','wrong_penalty','no_id_gap','correct_id_gap','random_id_gap','benefit_residual']:check(sub.sort_values('root_seed')[metric],s[(s.level==k)&(s.metric==metric)].iloc[0])
trends=[]
for seed,sub in w.groupby('root_seed'):
 sub=sub.sort_values('level');c=sub.level.to_numpy()/4;z=c-c.mean();row={'root_seed':seed}
 for metric in ['benefit','benefit_vs_random']:
  v=sub[metric].to_numpy();row[metric+'_slope']=float(z@v/(z@z));row[metric+'_endpoint_change']=float(v[-1]-v[0])
 row['slope_minus_optimal']=row['benefit_slope']-.5;trends.append(row)
trend=json.loads((root/'trend_summary.json').read_text());trends=pd.DataFrame(trends)
for metric in trend:check(trends.sort_values('root_seed')[metric],pd.Series(trend[metric]))
confusion=pd.read_csv(root/'confusions.csv');assert confusion['count'].sum()==len(y)*10*5*4
for _,sub in confusion.groupby(['root_seed','level','case','true_type']):assert abs(sub.row_probability.sum()-1)<1e-12
representation_checks=0
if (root/'representation_manifest.json').exists():
 rep=json.loads((root/'representation_manifest.json').read_text())
 for file,h in rep['files'].items():assert hashlib.sha256((root/file).read_bytes()).hexdigest()==h
 for file,h in rep['sources'].items():assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==h
 for file in root.glob('*/*/representations.npz'):
  v=np.load(file);assert v['post_identity'].shape==(2,8,64);np.testing.assert_allclose(np.linalg.norm(v['post_identity'][0]-v['post_identity'][1],axis=1),v['l2_distance'],rtol=1e-6);representation_checks+=1
out={'joint_input_distribution_invariant':True,'distinct_initial_networks':len(initial_fingerprints),'distinct_protocol_constructions':len(protocol_fingerprints),'representation_arrays_verified':representation_checks,'exact_posterior_enumerations_verified':oracle_count,'root_bootstrap_intervals_verified':checked,'root_units':10,'final_accuracies_recomputed_from_predictions':True,'confusion_mass_verified':True}
(root/'analysis_verification.json').write_text(json.dumps(out,indent=2));print(out)
