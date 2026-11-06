"""Known synthetic protocols with exact candidate-conditioned conflict; no training."""
from collections import Counter,defaultdict
from itertools import combinations,permutations,product
import numpy as np
from babel.data import encode


def construction(seed, types=8):
    if types not in (4,8): raise ValueError('four-type validation toy or eight-type main setting')
    rng=np.random.default_rng(seed)
    return {'codebook':np.stack([rng.permutation(types) for _ in range(3)],1),
            'swap_order':rng.permutation(types//2)}


def mapping(protocol,k):
    types=len(protocol['codebook']); perm=np.arange(types)
    for pair in protocol['swap_order'][:k]:
        a=2*int(pair);perm[a],perm[a+1]=perm[a+1],perm[a]
    return np.stack([protocol['codebook'],protocol['codebook'][perm]]),perm


def contexts(types=8):
    return np.array([order for pairs in combinations(range(types//2),2)
                     for order in permutations([v for p in pairs for v in (2*p,2*p+1)])],dtype=int)


def dataset(seed,repetitions=2):
    rng=np.random.default_rng(seed);ct=np.tile(contexts(),(repetitions,1));raw=np.empty((len(ct),4,4))
    raw[:,:,0]=rng.random((len(ct),4));raw[:,:,1]=ct//3;raw[:,:,2]=ct%3;raw[:,:,3]=rng.integers(3,size=(len(ct),4))
    query=np.array(list(product(range(len(ct)),range(4),range(2),range(2))),dtype=int)
    ix,y,s,random_id=query.T
    return {'raw':raw,'context_types':ct,'query_context':ix,'labels':y,'sender':s,'random_id':random_id,
            'target_type':ct[ix,y],'features':encode(raw)}


def messages(protocol,k,data):
    maps,perm=mapping(protocol,k)
    return maps[data['sender'],data['target_type']],perm[data['target_type']]!=data['target_type']


def exact_limits(protocol,k):
    maps,perm=mapping(protocol,k);n=len(perm);tables=[defaultdict(Counter) for _ in range(3)];frequency=Counter();states=0;conflicts=0;individual=[0,0]
    for x in contexts(n):
        for y,s in product(range(4),range(2)):
            token=tuple(maps[s,x[y]]);key=(token,tuple(x));tables[0][key][y]+=1;tables[1][(key,s)][y]+=1
            for r in range(2):tables[2][(key,r)][y]+=1
            frequency[token]+=1;states+=1;conflicts+=int(perm[x[y]]!=x[y])
            decoded=np.flatnonzero(np.all(maps[s]==token,axis=1));individual[s]+=int(len(decoded)==1 and decoded[0]==x[y])
    accuracy=[sum(max(count.values()) for count in table.values())/(states*(2 if j==2 else 1)) for j,table in enumerate(tables)]
    c=sum(sum(count.values()) for count in tables[0].values() if len(count)>1)/states
    assert c==conflicts/states
    assert all(v==states//2 for v in individual)
    assert len(set(frequency.values()))==1
    assert accuracy==[1-c/2,1.,1-c/2]
    return {'conflict':c,'no_identity':accuracy[0],'correct_identity':accuracy[1],'random_identity':accuracy[2],
            'identity_benefit':c/2,'known_decoder_wrong_identity_accuracy':1-c,'states':states,
            'message_counts':{' '.join(map(str,key)):value for key,value in frequency.items()},'conditional_entropy_bits_no_id':c}


def balanced_schedule(data,steps,seed):
    """Two complementary contexts × four targets × two Senders × two random IDs."""
    rng=np.random.default_rng(seed);types=data['context_types'];groups={}
    for i,x in enumerate(types):groups.setdefault(tuple(sorted(x)),[]).append(i)
    batches=[]
    for _ in range(steps):
        first=int(rng.integers(len(types)));missing=tuple(sorted(set(range(8))-set(types[first])))
        second=int(rng.choice(groups[missing]));ix=np.concatenate([np.arange(i*16,(i+1)*16) for i in [first,second]])
        rng.shuffle(ix);batches.append(ix)
    return np.array(batches)
