"""Independently recompute every checkpoint prediction from source Senders."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from babel.agents import Receiver
from babel.partner_receiver import PartnerReceiver
from babel.contact import load
from babel.data import encode
from babel.acquisition import logits


def verify(root):
    root=Path(root);torch.set_num_threads(1);d=pd.read_csv(root/'metrics.csv');checked=0
    models={}; panels={}
    for name in d.split.unique():
        saved=np.load(root/(name+'.npz'));x=encode(saved['raw']);y=torch.tensor(saved['labels']);panels[name]=(x,y)
    with torch.no_grad():
        for path,g in d.groupby('checkpoint'):
            checkpoint=torch.load(root/path,weights_only=False); receiver=Receiver()
            if checkpoint['config']['partner_conditioning']:receiver=PartnerReceiver(receiver)
            receiver.load_state_dict(checkpoint['receiver']);receiver.eval()
            folder=(root/path).parent;p=json.loads((folder/'provenance.json').read_text())
            for item in g.drop_duplicates('predictions').itertuples():
                saved=np.load(folder/item.predictions);x,y=panels[item.split]
                senderpath=p['native_checkpoint'] if item.partner=='native' else p['foreign_sender_checkpoint']
                if senderpath not in models:models[senderpath]=load(senderpath)[0]
                actual=models[senderpath].tokens(x[torch.arange(len(y)),y])
                if item.control=='constant':actual=torch.zeros_like(actual)
                if item.control=='shuffled':actual=actual[torch.tensor(np.random.default_rng(p['train_seed']).permutation(len(y)))]
                np.testing.assert_array_equal(actual.numpy(),saved['message'])
                probability=logits(receiver,x,actual,item.partner=='foreign').softmax(-1).numpy()
                np.testing.assert_array_equal(probability,saved['probability']);checked+=1
    result={'checkpoint_control_prediction_arrays_exact':checked,'source_senders_recomputed':len(models)}
    (root/'evaluation_verification.json').write_text(json.dumps(result,indent=2));print(result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');verify(p.parse_args().root)
