"""Discrete demonstration imitation without weight inheritance."""
import torch
from torch.nn import functional as F


def imitation_loss(learner,observed_objects,teacher_tokens):
    h=learner.object(observed_objects)
    previous=torch.zeros_like(h); logits=[]
    for position in range(teacher_tokens.shape[1]):
        h=learner.cell(previous,h); logits.append(learner.head(h))
        previous=learner.embedding(F.one_hot(teacher_tokens[:,position],learner.vocabulary).float())
    values=torch.stack(logits,1)
    return F.cross_entropy(values.flatten(0,1),teacher_tokens.flatten())


def demonstration_tokens(teacher,objects,control,seed):
    teacher.eval()
    with torch.no_grad(): tokens=teacher.tokens(objects).detach().clone()
    if control=='shuffled':
        generator=torch.Generator().manual_seed(seed)
        tokens=tokens[torch.randperm(len(tokens),generator=generator)]
    elif control!='grounded':
        raise ValueError('demonstration control must be grounded or shuffled')
    return tokens
