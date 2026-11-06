"""Summarize predeclared Stage 1 without treating directions as replicates."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from babel.statistics import seed_interval

p=argparse.ArgumentParser(); p.add_argument('run'); a=p.parse_args(); root=Path(a.run)
rows=pd.read_csv(root/'pairs.csv'); replay=pd.read_csv(root/'historical_replay.csv')
rng=np.random.default_rng(90420003)
summary={key:seed_interval(rows[key],rng) for key in ['attribute_conflict','marginal_overlap','message_js_bits','same_target_message_agreement','native_loss','AA_accuracy','BB_accuracy','AB_accuracy','BA_accuracy']}
for budget in [0,5000]:
    for metric in ['cross','retention']:
        values=replay.query('budget==@budget and metric==@metric').groupby('pair_seed').accuracy.mean()
        summary[f'historical_{budget}_{metric}']=seed_interval(values,rng)
(root/'descriptive_summary.json').write_text(json.dumps(summary,indent=2))
cases=[]
for pair in rows.pair_seed:
    messages=pd.read_csv(root/f'{pair}-test-messages.csv')
    for pop in ['A','B']:
        messages[pop+'_message']=messages[[f'{pop}_token_{j}' for j in range(3)]].astype(str).agg(' '.join,axis=1)
    for message in sorted(set(messages.A_message)&set(messages.B_message)):
        for pop in ['A','B']:
            subset=messages[messages[pop+'_message']==message]
            for attribute,count in subset.attribute.value_counts().items():
                cases.append(dict(pair_seed=pair,population=pop,message=message,attribute=int(attribute),count=int(count),message_count=len(subset),conditional_probability=count/len(subset)))
pd.DataFrame(cases).to_csv(root/'shared_message_attributes.csv',index=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
axes[0].scatter(rows.attribute_conflict,100*rows.native_loss,color='#236d72')
for r in rows.itertuples(): axes[0].annotate(str(r.pair_seed),(r.attribute_conflict,100*r.native_loss),xytext=(4,3),textcoords='offset points',fontsize=8)
axes[0].set(xlabel='Overlap-weighted attribute conflict',ylabel='Native accuracy loss (percentage points)',title='Ten independent pairs; observational association')
for metric,label,color in [('cross','Foreign','#236d72'),('retention','Native','#a86735')]:
    subset=replay[replay.metric==metric].groupby(['pair_seed','budget']).accuracy.mean().unstack()
    axes[1].plot(subset.columns,100*subset.mean(),marker='o',label=label,color=color)
axes[1].set(xlabel='Historical distinct adaptation events',ylabel='Accuracy (%)',ylim=(0,105),title='Recomputed M3.1 C2; lines join saved checkpoints');axes[1].legend()
fig.savefig(root/'stage1.png',dpi=180);fig.savefig(root/'stage1.pdf');plt.close(fig)
# This post-run analysis has its own manifest, separate from the immutable acquisition manifest.
import hashlib
files=['descriptive_summary.json','pairs.csv','historical_replay.csv','association.json','shared_message_attributes.csv','stage1.png','stage1.pdf']
(root/'analysis_manifest.json').write_text(json.dumps({f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files},indent=2))
print(json.dumps({'summary':summary,'association':json.loads((root/'association.json').read_text())},indent=2))
