"""Pair-clustered acquisition outcomes, no episode-level pseudo-replication."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def analyze(root):
    root=Path(root); c=yaml.safe_load((root/'config.yaml').read_text()); d=pd.read_csv(root/'metrics.csv')
    normal=d[(d.control=='normal')&(d.stratum=='all')&(d.split=='test')]
    pair=normal.groupby(['pair_seed','arm','step','partner']).accuracy.mean().unstack('partner').reset_index()
    initial=pair[pair.step==0].set_index(['pair_seed','arm']).native
    pair['average']=(pair.native+pair.foreign)/2
    pair['forgetting']=[initial.loc[(r.pair_seed,r.arm)]-r.native for r in pair.itertuples()]
    baseline=pair[pair.arm=='frozen'].set_index(['pair_seed','step']).foreign
    pair['foreign_gain']=[r.foreign-baseline.loc[(r.pair_seed,r.step)] for r in pair.itertuples()]
    pair.to_csv(root/'per_pair.csv',index=False)
    rng=np.random.default_rng(c['bootstrap_seed']); records=[]
    def summarize(frame,keys,metrics):
        for key,group in frame.groupby(keys):
            if not isinstance(key,tuple):key=(key,)
            for metric in metrics:
                v=group[metric].to_numpy(); draws=v[rng.integers(len(v),size=(c['bootstrap_resamples'],len(v)))].mean(1)
                records.append(dict(zip(keys,key))|dict(metric=metric,mean=float(v.mean()),low=float(np.quantile(draws,.025)),high=float(np.quantile(draws,.975)),pairs=len(v)))
    summarize(pair,['arm','step'],['foreign','native','average','forgetting','foreign_gain'])
    summary=pd.DataFrame(records);summary.to_csv(root/'summary.csv',index=False)
    # Candidate novelty and message interventions retain their own scopes.
    strata=d.groupby(['pair_seed','arm','step','split','partner','control','stratum']).accuracy.mean().reset_index()
    strata.to_csv(root/'per_pair_controls.csv',index=False)
    records=[];summarize(strata,['arm','step','split','partner','control','stratum'],['accuracy'])
    pd.DataFrame(records).to_csv(root/'control_summary.csv',index=False)
    speeds=[]
    for (seed,arm),g in pair.groupby(['pair_seed','arm']):
        g=g.sort_values('step'); above=g[g.foreign>=.8]
        speeds.append(dict(pair_seed=seed,arm=arm,foreign_auc=float(np.trapezoid(g.foreign,g.step)/g.step.max()),first_observed_80=None if above.empty else int(above.step.min()),censored=above.empty))
    speed=pd.DataFrame(speeds);speed.to_csv(root/'sample_efficiency.csv',index=False)
    records=[];summarize(speed,['arm'],['foreign_auc']);pd.DataFrame(records).to_csv(root/'efficiency_summary.csv',index=False)
    endpoint=pair[pair.step==pair.step.max()].set_index(['pair_seed','arm'])
    contrasts=[]
    for treatment,reference in [('teaching_replay25','teaching'),('observation','teaching'),('interaction','frozen')]:
        for metric in ['native','foreign','average']:
            diff=endpoint.xs(treatment,level='arm')[metric]-endpoint.xs(reference,level='arm')[metric]
            draws=diff.to_numpy()[rng.integers(len(diff),size=(c['bootstrap_resamples'],len(diff)))].mean(1)
            contrasts.append(dict(treatment=treatment,reference=reference,metric=metric,mean=diff.mean(),low=np.quantile(draws,.025),high=np.quantile(draws,.975)))
    pd.DataFrame(contrasts).to_csv(root/'paired_contrasts.csv',index=False)
    evidence=[]
    for path in root.glob('*/*/interactions.jsonl'):
        if path.parent.name!='observation':continue
        sizes=[sum(json.loads(line)['evidence_support']) for line in path.read_text().splitlines()]
        evidence.append(dict(pair_direction=path.parent.parent.name,mean_support=np.mean(sizes),singleton_interactions=sum(v==1 for v in sizes),interactions=len(sizes)))
    pd.DataFrame(evidence).to_csv(root/'observable_evidence.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,metric in zip(axes,['foreign','native']):
        for arm,g in summary[summary.metric==metric].groupby('arm'):
            g=g.sort_values('step');ax.plot(g.step,g['mean'],label=arm);ax.fill_between(g.step,g.low,g.high,alpha=.12)
        ax.set(xlabel='Total observed interactions (including native replay)',ylabel=metric+' accuracy',ylim=(0,1.03));ax.grid(alpha=.2)
    axes[1].legend(fontsize=7);fig.tight_layout();fig.savefig(root/'learning_curves.png',dpi=180);plt.close(fig)
    final=summary[summary.step==summary.step.max()];print(final.to_string(index=False))
    (root/'analysis_scope.json').write_text(json.dumps(dict(unit='founder pair; AB/BA averaged within pair',pairs=int(pair.pair_seed.nunique()),resamples=c['bootstrap_resamples'],interval='marginal percentile bootstrap; fixed panels; no multiple-testing adjustment',test_selection=False),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');analyze(p.parse_args().root)
