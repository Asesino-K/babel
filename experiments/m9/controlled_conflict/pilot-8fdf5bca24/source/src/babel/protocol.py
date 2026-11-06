"""Secondary protocol diagnostics; no remapping in primary inference."""
from collections import Counter
from itertools import permutations
import numpy as np


def entropy(messages):
    counts=np.array(list(Counter(map(tuple,messages)).values()),dtype=float)
    p=counts/counts.sum()
    return float(-(p*np.log2(p)).sum())


def optimal_permutation(a,b,vocabulary):
    """Exact best positionwise token agreement on calibration objects only."""
    counts=np.zeros((vocabulary,vocabulary),dtype=int)
    np.add.at(counts,(a.ravel(),b.ravel()),1)
    best=max(permutations(range(vocabulary)),key=lambda p: sum(counts[i,p[i]] for i in range(vocabulary)))
    return np.array(best)
