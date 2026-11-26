"""Relation-only minimal-pair diagnostic; all four candidates share attributes."""
import argparse,json
from pathlib import Path
import numpy as np,torch,pandas as pd
from babel.agents import Sender,Receiver
from babel.compositional import dataset,features


def run(root):
    root=Path(root);torch.set_num_threads(1);rows=[]
    for folder in root.glob('*-*'):
        if not folder.is_dir() or folder.name.endswith('simple'):continue
        ck=torch.load(folder/'checkpoint.pt',weights_only=False);c=ck['config'];s=Sender(c['hidden'],c['vocabulary'],c['length'],24);r=Receiver(c['hidden'],c['vocabulary'],c['length'],24);s.load_state_dict(ck['sender']);r.load_state_dict(ck['receiver']);s.eval();r.eval()
        d=dataset(256,ck['seed']+800,'iid',3);raw=d[3][:,:2].copy()
        # Preserve every object's attribute. Swap subject/anchor coordinates only.
        raw[:,1]=raw[:,0];raw[:,1,:,4:6]=raw[:,0,::-1,4:6]
        x=torch.tensor(np.array([[features(o,3) for o in scene] for scene in raw]));rng=np.random.default_rng(ck['seed']);y=torch.tensor(rng.integers(2,size=len(x)));target=x[torch.arange(len(x)),y]
        with torch.no_grad():m=s.tokens(target);p=r(x,m).softmax(-1)
        acc=float((p.argmax(-1)==y).float().mean());rows.append(dict(seed=ck['seed'],arm=ck['arm'],accuracy=acc,chance=.5,diagnostic='two-way spatial counterfactual; may cross relation holdout support'))
        np.savez_compressed(folder/'relation_minimal_pair.npz',scenes=raw,labels=y.numpy(),messages=m.numpy(),probabilities=p.numpy())
    pd.DataFrame(rows).to_csv(root/'relation_minimal_pair.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');run(p.parse_args().run)
