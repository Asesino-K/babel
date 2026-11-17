"""Pair-level analysis. Retrospective labels never enter teaching-policy inputs."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def analyze(root):
    root=Path(root);out=pd.read_csv(root/'outcomes.csv');rng=np.random.default_rng(110019);summary=[];diagnostics=[];curves=[]
    for (split,strategy),g in out.groupby(['split','strategy']):
        for metric in ['native','foreign','average','forgetting','novel_target','diversity','foreign_auc']:
            x=g[metric].to_numpy();bs=rng.choice(x,(2000,len(x)),replace=True).mean(1)
            summary.append(dict(split=split,strategy=strategy,metric=metric,n_pairs=len(x),mean=x.mean(),low=np.quantile(bs,.025),high=np.quantile(bs,.975),sd=np.std(x,ddof=1) if len(x)>1 else None))
    for p in root.glob('*/*/teaching.jsonl'):
        pair=int(p.parent.parent.name);strategy=p.parent.name
        pool=np.load(root/f'pool-{pair}.npz');labels=pool['labels']
        events=[json.loads(x) for x in p.read_text().splitlines()]
        for i,e in enumerate(events):
            action=e['policy_decision'];uncertainty=e['policy_observation'][action][0]
            diagnostics.append(dict(pair=pair,strategy=strategy,step=e['step'],selected=e['selected_example'],phase='early' if i<len(events)//2 else 'late',
                                    uncertainty=uncertainty,teacher_correct=e['feedback']['teacher_referent']==int(labels[e['selected_example']]),
                                    student_correct=e['prediction']==int(labels[e['selected_example']]),teacher_agreement=e['feedback']['teacher_agreement'],
                                    previous_mistake=i>0 and not events[i-1]['feedback']['teacher_agreement'],
                                    changed_example=i>0 and e['selected_example']!=events[i-1]['selected_example'],
                                    difficulty=1-e['pre_probability'][int(labels[e['selected_example']])],
                                    message='-'.join(map(str,e['message']))))
        for r in json.loads((p.parent/'learning_curve.json').read_text()):curves.append(dict(pair=pair,strategy=strategy,**r))
    summary=pd.DataFrame(summary);summary.to_csv(root/'summary.csv',index=False)
    diag=pd.DataFrame(diagnostics);diag.to_csv(root/'selection_diagnostics.csv',index=False)
    diag.groupby(['pair','strategy','phase'])[['uncertainty','teacher_correct','student_correct','difficulty','changed_example']].mean().to_csv(root/'early_late.csv')
    diag.groupby(['pair','strategy','previous_mistake'])[['uncertainty','difficulty','changed_example']].mean().to_csv(root/'after_mistakes.csv')
    pd.DataFrame(curves).to_csv(root/'learning_curves.csv',index=False)
    for name,metrics in [('learning',['foreign','native']),('selection',['difficulty','student_correct'])]:
        fig,ax=plt.subplots(1,2,figsize=(10,4))
        for axis,metric in zip(ax,metrics):
            data=pd.DataFrame(curves) if name=='learning' else diag
            xaxis='step'
            for strategy in ['T0','T1','T2','T3','T3_no_history','T3_static']:
                df=data[data.strategy==strategy].groupby(xaxis)[metric].mean();axis.plot(df.index,df.values,label=strategy,marker='o' if name=='learning' else None,markersize=3)
            axis.set(xlabel='Teaching interactions',ylabel=metric,ylim=(0,1));axis.grid(alpha=.2)
        ax[1].legend(fontsize=7);fig.tight_layout();fig.savefig(root/(name+'.png'),dpi=160);fig.savefig(root/(name+'.pdf'));plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));unseen=out[out.split=='unseen']
    for pair,g in unseen.groupby('pair'):ax.plot(g.foreign,g.native,'o',label=str(pair))
    for strategy,g in unseen.groupby('strategy'):ax.annotate(strategy,(g.foreign.mean(),g.native.mean()),fontsize=8)
    ax.set(xlabel='Foreign held-out accuracy',ylabel='Native held-out accuracy',title='Unseen students: retention/adaptation endpoints',xlim=(0,1),ylim=(0,1));fig.tight_layout();fig.savefig(root/'retention.png',dpi=160);plt.close(fig)
    write={'pairs':out.pair.nunique(),'split_counts':out.groupby('split').pair.nunique().to_dict(),'strategies':sorted(out.strategy.unique()),'total_evaluation_student_updates':int(out.budget.sum()),'teacher_errors':int((~diag.teacher_correct).sum())}
    (root/'analysis.json').write_text(json.dumps(write,indent=2));print(json.dumps(write))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');analyze(p.parse_args().run)
