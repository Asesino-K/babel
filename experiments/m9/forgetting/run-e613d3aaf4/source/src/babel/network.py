"""Explicit topology constrains contact edges, not evaluation accessibility."""
import numpy as np


def edges(topology,n):
    if n<3: raise ValueError('network experiment needs at least three populations')
    if topology=='chain': undirected=[(i,i+1) for i in range(n-1)]
    elif topology=='star': undirected=[(0,i) for i in range(1,n)]
    elif topology=='complete': undirected=[(i,j) for i in range(n) for j in range(i+1,n)]
    else: raise ValueError('unknown topology')
    return undirected+[(b,a) for a,b in undirected]


def network_schedule(topology,n,events,seed):
    allowed=edges(topology,n); rng=np.random.default_rng(seed)
    # Equalize directed-edge exposure to within one at fixed global budget.
    order=np.arange(events)%len(allowed); rng.shuffle(order)
    return [allowed[i] for i in order]
