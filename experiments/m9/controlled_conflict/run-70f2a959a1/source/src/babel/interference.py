"""Descriptive complete-message/attribute diagnostics, not semantic or Bayes bounds."""
import numpy as np


def codes(tokens):
    tokens = np.asarray(tokens, dtype=int)
    return tokens @ np.array([64, 8, 1])


def joint(messages, targets):
    table = np.zeros((512, 9), dtype=float)
    np.add.at(table, (codes(messages), np.asarray(targets, dtype=int)), 1)
    return table/table.sum()


def entropy(p):
    p = np.asarray(p); p = p[p > 0]
    return float(-(p*np.log2(p)).sum())


def information(table):
    hm = entropy(table.sum(1)); ht = entropy(table.sum(0)); hmt = entropy(table)
    return {'message_entropy_bits': hm, 'conditional_message_entropy_bits': hmt-ht,
            'attribute_mi_bits': hm+ht-hmt}


def conflict(a, b):
    pa, pb = a.sum(1), b.sum(1)
    qa = np.divide(a, pa[:, None], out=np.zeros_like(a), where=pa[:, None] > 0)
    qb = np.divide(b, pb[:, None], out=np.zeros_like(b), where=pb[:, None] > 0)
    weight = np.minimum(pa, pb)
    tv = abs(qa-qb).sum(1)/2
    mid = (pa+pb)/2
    js = entropy(mid)-(entropy(pa)+entropy(pb))/2
    return {'marginal_overlap': float(weight.sum()), 'attribute_conflict': float(weight@tv),
            'message_js_bits': float(js)}


def association(x, y, seed=90420003, resamples=10000):
    x, y = np.asarray(x), np.asarray(y)
    def corr(a,b):
        return None if len(a)<3 or np.std(a)==0 or np.std(b)==0 else float(np.corrcoef(a,b)[0,1])
    rng = np.random.default_rng(seed); boot=[]; invalid=0
    for _ in range(resamples):
        ix=rng.integers(len(x),size=len(x)); value=corr(x[ix],y[ix])
        if value is None: invalid+=1
        else: boot.append(value)
    return {'pearson_r': corr(x,y), 'low':float(np.quantile(boot,.025)) if boot else None,
            'high':float(np.quantile(boot,.975)) if boot else None, 'independent_pairs':len(x),
            'invalid_bootstrap_resamples':invalid, 'leave_one_pair_out':[corr(np.delete(x,i),np.delete(y,i)) for i in range(len(x))]}
