"""Uncertainty across independent trained population pairs, not episodes."""
import numpy as np


def seed_interval(values,rng,resamples=10000):
    values=np.asarray(values,dtype=float)
    bootstrap=values[rng.integers(len(values),size=(resamples,len(values)))].mean(1)
    return {'mean':float(values.mean()),'sd':float(values.std(ddof=1)) if len(values)>1 else 0.,'low':float(np.quantile(bootstrap,.025)),'high':float(np.quantile(bootstrap,.975)),'pairs':len(values)}


def pair_means(frame,keys):
    return frame.groupby(['pair_seed']+list(keys),as_index=False).accuracy.mean()
