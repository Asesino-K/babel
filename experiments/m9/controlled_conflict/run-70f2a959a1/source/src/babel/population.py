"""Explicit finite-population interaction schedules and fresh replacement."""
from dataclasses import dataclass
import numpy as np
import torch
from babel.agents import Sender,Receiver


@dataclass(frozen=True)
class Interaction:
    source_population: int
    source_individual: int
    receiver_population: int
    receiver_individual: int


def schedule(events,populations,individuals,mixing,seed):
    if populations<2 or individuals<2 or events<0 or not 0<=mixing<=1:
        raise ValueError('need multiple populations/individuals and valid event budget/mixing')
    rng=np.random.default_rng(seed)
    cross_count=round(events*mixing)
    cross=np.zeros(events,dtype=bool); cross[:cross_count]=True; rng.shuffle(cross)
    result=[]
    for foreign in cross:
        p=int(rng.integers(populations)); s=int(rng.integers(individuals))
        q=int(rng.choice([i for i in range(populations) if i!=p])) if foreign else p
        r=int(rng.integers(individuals))
        result.append(Interaction(p,s,q,r))
    return result


def fresh_generation(populations,individuals,seed):
    """Construct new weights; no teacher parameters or optimizer accepted."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return [[(Sender(),Receiver()) for _ in range(individuals)] for _ in range(populations)]
