import argparse,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from babel.agents import Sender,Receiver
from babel.compositional import dataset


def run(root):
    root=Path(root);torch.set_num_threads(1);c=json.loads((root/'config.json').read_text());stats=[];failures=[]
    for folder in sorted(root.glob('*-*')):
        if not folder.is_dir():continue
        ck=torch.load(folder/'checkpoint.pt',weights_only=False);s=Sender(c['hidden'],c['vocabulary'],c['length'],24);r=Receiver(c['hidden'],c['vocabulary'],c['length'],24);s.load_state_dict(ck['sender']);r.load_state_dict(ck['receiver']);s.eval();r.eval();level=1 if ck['arm']=='simple' else 3
        for file in folder.glob('*-normal.npz'):
            split=file.name[:-11];d=dataset(c['test_size'],ck['seed'],split,level);saved=np.load(file)
            with torch.no_grad():m=s.tokens(d[0]);p=r(d[1],m).softmax(-1)
            np.testing.assert_array_equal(m.numpy(),saved['messages']);np.testing.assert_array_equal(p.numpy(),saved['probabilities']);np.testing.assert_array_equal(d[2].numpy(),saved['labels'])
            n=min(128,len(m));a,b=np.triu_indices(n,1);semantic=(d[0][:n].numpy()[a]!=d[0][:n].numpy()[b]).mean(1);message=(m.numpy()[a]!=m.numpy()[b]).mean(1)
            corr=spearmanr(semantic,message).statistic if message.std()>0 else None
            stats.append(dict(seed=ck['seed'],arm=ck['arm'],split=split,topographic_similarity=float(corr) if corr is not None and np.isfinite(corr) else None,unique_messages=len(torch.unique(m,dim=0))))
            frequency=pd.DataFrame(m.numpy(),columns=[f'position{i}' for i in range(c['length'])]);frequency.value_counts().to_csv(folder/f'{split}-message_frequency.csv')
            frequency.apply(pd.Series.value_counts).fillna(0).to_csv(folder/f'{split}-token_positions.csv')
            for i in np.flatnonzero(p.argmax(-1).numpy()!=d[2].numpy())[:5]:failures.append(dict(seed=ck['seed'],arm=ck['arm'],split=split,index=int(i),message=m[i].tolist(),prediction=int(p[i].argmax()),target=int(d[2][i])))
    pd.DataFrame(stats).to_csv(root/'protocol_analysis.csv',index=False);(root/'failure_cases.json').write_text(json.dumps(failures,indent=2))
    df=pd.read_csv(root/'metrics.csv');fig,ax=plt.subplots(figsize=(9,4));normal=df[df.control=='normal'];groups=list(normal.groupby(['arm','split']));ax.bar(range(len(groups)),[g.accuracy.mean() for _,g in groups]);ax.set_xticks(range(len(groups)),['/'.join(k) for k,_ in groups],rotation=35,ha='right');ax.set(ylabel='Accuracy',ylim=(0,1));fig.tight_layout();fig.savefig(root/'generalization.png',dpi=160);plt.close(fig)
    pairs=[];rng=np.random.default_rng(901)
    for split in ['iid','attribute','relation']:
        t=normal[normal.split==split].pivot(index='seed',columns='arm',values='accuracy');delta=(t.curriculum-t.direct).to_numpy();boot=rng.choice(delta,(2000,len(delta)),replace=True).mean(1);pairs.append(dict(split=split,mean=float(delta.mean()),low=float(np.quantile(boot,.025)),high=float(np.quantile(boot,.975))))
    (root/'paired_curriculum.json').write_text(json.dumps(pairs,indent=2));(root/'verification.json').write_text(json.dumps({'passed':True,'exact_saved_message_and_probability_replay':True,'protocol_rows':len(stats)}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');run(p.parse_args().run)
