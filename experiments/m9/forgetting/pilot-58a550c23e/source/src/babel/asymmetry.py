"""Independent latent environment and role observation/concept operators."""
import numpy as np
import torch
from babel.concepts import ConceptMap,representation
from babel.perception import ObservationMask
from babel.world import WorldDistribution,sample_world


def color_task(n,seed,distribution=WorldDistribution(),boundaries=(1/3,2/3)):
    """Two objects sharing categorical attributes; color bins differ.

    Candidate rejection uses declared latent bins, never model performance.
    Targets alternate positions then shuffle, giving exact balance for even n.
    """
    if n<=0: raise ValueError('positive episode count required')
    if not any(distribution.color_low < b < distribution.color_high for b in boundaries):
        raise ValueError('color support must span at least two diagnostic bins')
    rng=np.random.default_rng(seed); raw=[]; rejected=0
    while len(raw)<n:
        x=sample_world(2,rng,distribution)
        if np.digitize(x[0,0],boundaries)==np.digitize(x[1,0],boundaries):
            rejected+=1; continue
        x[1,1:]=x[0,1:]
        raw.append(x[rng.permutation(2)])
    labels=np.arange(n)%2; rng.shuffle(labels)
    return np.array(raw),torch.tensor(labels),rejected


def inputs(raw,labels,mask=ObservationMask(),concept=ConceptMap()):
    features=representation(raw.reshape(-1,4),mask,concept).reshape(len(raw),raw.shape[1],-1)
    candidates=torch.tensor(features,dtype=torch.float32)
    target=candidates[torch.arange(len(raw)),labels].clone()
    return target,candidates


def receiver_equivalence_ceiling(candidates):
    """Oracle target-class description ceiling under uniform position prior.

    This is receiver-only and optimistic if sender observations/channel lose
    information. For K=2: 1 if distinguishable, 1/2 if identical.
    """
    return float(np.mean([len(np.unique(x,axis=0))/len(x) for x in candidates.numpy()]))
