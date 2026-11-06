"""Frozen zero-shot partner swaps, without labels in the forward path."""
import hashlib
import torch
from babel.agents import Sender,Receiver
from babel.evaluation import predict


def load(path):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    c=ck['config']; args=(c['hidden'],c['vocabulary'],c['length'])
    models=(Sender(*args),Receiver(*args),Receiver(*args))
    for model,key in zip(models,['sender','receiver','baseline']):
        model.load_state_dict(ck[key]); model.eval()
        model.requires_grad_(False)
    return models


def fingerprint(model):
    return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()


def crossplay(a,b,target,candidates,seed):
    results={}
    for label,sender,receiver in [('AA',a[0],a[1]),('BB',b[0],b[1]),('AB',a[0],b[1]),('BA',b[0],a[1])]:
        results[label]=predict(sender,receiver,target,candidates)
        results[label+'_shuffled']=predict(sender,receiver,target,candidates,'shuffled',seed)
    results['A_constant']=predict(a[0],a[2],target,candidates,'constant')
    results['B_constant']=predict(b[0],b[2],target,candidates,'constant')
    return results
