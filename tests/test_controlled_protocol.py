import numpy as np
from babel.controlled_protocol import construction,mapping,contexts,dataset,messages,exact_limits


def test_all_conflicts_exact_decodable_and_frequency_matched():
    for seed in [11,23,37]:
        p=construction(seed)
        for k in range(5):
            maps,perm=mapping(p,k);oracle=exact_limits(p,k)
            assert oracle['conflict']==k/4
            assert oracle['no_identity']==1-k/8
            assert len(set(map(tuple,maps[0])))==len(set(map(tuple,maps[1])))==8
            assert sorted(map(tuple,maps[0]))==sorted(map(tuple,maps[1]))
            for position in range(3):assert sorted(maps[0,:,position])==list(range(8))
            for x in contexts():
                for t in x:assert perm[t] in x


def test_enumerated_small_toy_and_disjoint_counterfactual_contexts():
    assert exact_limits(construction(19,4),1)['no_identity']==.75
    a,b=dataset(1,1),dataset(2,1)
    assert set(map(bytes,a['raw'])).isdisjoint(set(map(bytes,b['raw'])))
    p=construction(8);tokens,conflict=messages(p,2,a)
    assert conflict.mean()==.5 and len(tokens)==2304
    # Every fixed context/target/source occurs under both independent random-ID values.
    for i in range(0,len(tokens),2):
        assert a['query_context'][i]==a['query_context'][i+1]
        assert a['sender'][i]==a['sender'][i+1]
        assert a['random_id'][i:i+2].tolist()==[0,1]


def test_balanced_batches_control_realized_message_and_identity_frequencies():
    from babel.controlled_protocol import balanced_schedule
    d=dataset(31,1);schedule=balanced_schedule(d,8,55);p=construction(2)
    for k in range(5):
        token,_=messages(p,k,d)
        for ix in schedule:
            assert np.bincount(d['target_type'][ix],minlength=8).tolist()==[4]*8
            assert np.unique(token[ix],axis=0,return_counts=True)[1].tolist()==[4]*8
            for source in [0,1]:
                assert np.bincount(d['random_id'][ix][d['sender'][ix]==source],minlength=2).tolist()==[8,8]


def test_joint_message_context_identity_input_law_is_invariant():
    from collections import Counter
    d=dataset(92,1);p=construction(77)
    reference=None
    for k in range(5):
        token,_=messages(p,k,d)
        counts=Counter((int(ctx),int(s),int(r),tuple(m)) for ctx,s,r,m in zip(d['query_context'],d['sender'],d['random_id'],token))
        if reference is None:reference=counts
        else:assert counts==reference
