"""Evaluation-only panels with target-independent candidate generation."""
import numpy as np
import torch
from babel.data import encode
from babel.world import sample_world

HELD_OUT = (0, 4, 8)


def panel(n, seed, novel_candidates):
    """Fix candidate novelty count before uniformly choosing target.

    Four candidates cannot all be novel: only three held-out pairs exist.
    Counts 0..3 expose target and distractor novelty separately.
    """
    if novel_candidates not in range(4):
        raise ValueError('novel_candidates must be 0..3')
    rng = np.random.default_rng(np.random.SeedSequence([seed, 50, novel_candidates]))
    raw, labels = [], []
    familiar = [i for i in range(9) if i not in HELD_OUT]
    for _ in range(n):
        pairs = np.concatenate((rng.choice(HELD_OUT, novel_candidates, replace=False),
                                rng.choice(familiar, 4-novel_candidates, replace=False)))
        rng.shuffle(pairs)
        x = sample_world(4, rng)
        x[:, 1], x[:, 2] = pairs//3, pairs%3
        raw.append(x)
        labels.append(int(rng.integers(4)))
    raw = np.array(raw)
    y = torch.tensor(labels)
    candidates = encode(raw)
    return candidates[torch.arange(n), y].clone(), candidates, y, raw


def novelty(raw):
    return np.isin(raw[..., 1]*3+raw[..., 2], HELD_OUT)


def balanced_familiar_panel(n, seed):
    """Stratify corrected IID panel by six target pairs and four positions.

    Requires multiples of 24. Conditional candidate/nuisance distribution is
    inherited unchanged from panel(); ordering of accepted episodes is shuffled.
    """
    if n <= 0 or n % 24:
        raise ValueError('balanced panel size must be a positive multiple of 24')
    quota=n//24
    buckets={(pair,position):[] for pair in [1,2,3,5,6,7] for position in range(4)}
    counts={key:0 for key in buckets}
    offset=0
    while min(counts.values()) < quota:
        _,_,labels,raw=panel(max(n,1024),seed+offset,0)
        for x,label in zip(raw,labels.tolist()):
            key=(int(x[label,1]*3+x[label,2]),label)
            if counts[key] < quota:
                buckets[key].append((x,label)); counts[key]+=1
        offset+=1
    samples=[item for bucket in buckets.values() for item in bucket]
    order=np.random.default_rng(np.random.SeedSequence([seed,51])).permutation(n)
    raw=np.array([samples[i][0] for i in order]); y=torch.tensor([samples[i][1] for i in order])
    candidates=encode(raw)
    return candidates[torch.arange(n),y].clone(),candidates,y,raw
