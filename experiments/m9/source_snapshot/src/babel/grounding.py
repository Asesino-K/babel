"""Receiver-only shared-reference adaptation; inference never accepts labels."""
import copy
import numpy as np
import torch
from babel.audit import panel


def contact_data(n, seed):
    # Balance target positions to within one; preserve randomized candidates.
    _,_,labels,raw=panel(max(n*3,1024),seed,0)
    chosen=[]
    strata=[]
    for position in range(4):
        indices=np.flatnonzero(labels.numpy()==position)
        quota=n//4+(position<n%4)
        if len(indices)<quota:
            raise ValueError('insufficient stratification pool')
        strata.append(list(indices[:quota]))
    rng=np.random.default_rng(seed+1)
    for block in range((n+3)//4):
        positions=[p for p in range(4) if block<len(strata[p])]
        rng.shuffle(positions)
        chosen.extend(strata[p][block] for p in positions)
    from babel.data import encode
    raw=raw[chosen]; labels=labels[chosen]
    candidates=encode(raw)
    return candidates[torch.arange(n),labels].clone(),candidates,labels,raw


def contact_messages(messages,condition,seed):
    if condition=='C3':
        return torch.zeros_like(messages)
    if condition=='C4':
        # Permute whole messages independently of candidate sets/labels.
        order=np.random.default_rng(seed).permutation(len(messages))
        return messages[torch.tensor(order,device=messages.device)]
    return messages.clone()


def receiver_copy(receiver,condition):
    result=copy.deepcopy(receiver)
    result.requires_grad_(condition in ('C2','C3','C4'))
    return result


def adapt_step(receiver,optimizer,candidates,messages,reference):
    receiver.train()
    optimizer.zero_grad()
    # Model prediction occurs before privileged reference enters loss.
    logits=receiver(candidates,messages)
    loss=torch.nn.functional.cross_entropy(logits,reference)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(receiver.parameters(),5.0)
    optimizer.step()
    return float(loss.detach())


@torch.no_grad()
def infer(receiver,candidates,messages):
    receiver.eval()
    return receiver(candidates,messages).argmax(-1)
