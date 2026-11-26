"""Numerical scene reference; evaluator semantics never enter model features."""
import numpy as np
import torch
from babel.data import encode
from babel.world import sample_world

SPLITS={'train':1,'validation':2,'iid':3,'attribute':4,'relation':5}


def relation(objects):
    return int(objects[0,4] > objects[1,4])  # 0:left,1:right


def keys(objects):
    return (int(objects[0,1]),int(objects[0,2])),(int(objects[0,1]),relation(objects),int(objects[1,1]))


def allowed(objects, split):
    attribute, rel=keys(objects)
    novel_attribute=attribute[0]==attribute[1]
    novel_relation=rel[0]==rel[2] and rel[1]==1
    if split=='attribute':return novel_attribute and not novel_relation
    if split=='relation':return novel_relation and not novel_attribute
    return not novel_attribute and not novel_relation


def features(objects, level):
    # Ordered subject/anchor roles are shared schema, not target slots.
    value=np.zeros(24,dtype=np.float32)
    if level==1:
        value[:3]=np.eye(3)[int(objects[0,1])]
    else:
        value[:10]=encode(objects[0:1,:4]).numpy()[0]
        if level==3:
            value[10:20]=encode(objects[1:2,:4]).numpy()[0]
            value[20:24]=objects[:,4:6].reshape(-1)
    return value


def dataset(n,seed,split,level=3):
    rng=np.random.default_rng(np.random.SeedSequence([seed,SPLITS[split],level]))
    scenes=[];observations=[];labels=[]
    for _ in range(n):
        candidates=[];observed=[]
        while len(candidates)<4:
            objects=np.column_stack((sample_world(2,rng),rng.uniform(.05,.95,(2,2))))
            if abs(objects[0,4]-objects[1,4])<.2:continue
            if not allowed(objects,split):continue
            v=features(objects,level)
            # L1 needs unique shapes; L2/L3 include a minimal distinguishable key.
            key=int(objects[0,1]) if level==1 else tuple(v)
            # Four candidates with three shapes requires L1 to use K=3 instead.
            if level==1 and len(candidates)==3:break
            if level==1 and any(int(o[0,1])==key for o in candidates):continue
            candidates.append(objects);observed.append(v)
        scenes.append(candidates);observations.append(observed);labels.append(int(rng.integers(len(candidates))))
    raw=np.array(scenes);x=torch.tensor(np.array(observations));y=torch.tensor(labels)
    return x[torch.arange(n),y].clone(),x,y,raw


def semantics(objects,level):
    obj=lambda o:dict(color=float(o[0]),shape=int(o[1]),size=int(o[2]),texture=int(o[3]))
    if level==1:return {'type':'object','shape':int(objects[0,1])}
    if level==2:return {'type':'object','attributes':obj(objects[0])}
    return {'type':'relation','subject':obj(objects[0]),'relation':['left_of','right_of'][relation(objects)],'object':obj(objects[1])}
