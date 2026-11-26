import numpy as np
import torch
from babel.compositional import dataset,allowed,relation,features
from babel.agents import Sender,Receiver


def test_scene_partitions_and_relations():
    for split in ['train','validation','iid','attribute','relation']:
        d=dataset(16,11,split)
        assert all(allowed(o,split) for scene in d[3] for o in scene)
        for scene in d[3]:
            for o in scene:assert relation(o)==int(o[0,4]>o[1,4])
    train=dataset(16,11,'train')[3];test=dataset(16,11,'iid')[3]
    assert not set(map(bytes,train))&set(map(bytes,test))


def test_numerical_observation_no_target_slot():
    s,x,y,raw=dataset(24,4,'train')
    torch.testing.assert_close(s,x[torch.arange(24),y])
    assert x.shape==(24,4,24)
    assert np.array_equal(features(raw[0,0],3),x[0,0].numpy())
    assert len(set(y.tolist()))==4


def test_gru_discrete_and_checkpoint(tmp_path):
    d=dataset(8,7,'iid');s=Sender(input_dim=24);r=Receiver(input_dim=24);s.eval();r.eval()
    m=s.tokens(d[0]);assert m.shape==(8,3)
    p=r(d[1],m);assert p.shape==(8,4)
    torch.save(r.state_dict(),tmp_path/'r.pt');r2=Receiver(input_dim=24);r2.load_state_dict(torch.load(tmp_path/'r.pt',weights_only=True));torch.testing.assert_close(p,r2(d[1],m),rtol=0,atol=0)
    torch.testing.assert_close(s.tokens(d[0]),m)


def test_single_object_uses_three_solvable_candidates():
    d=dataset(8,5,'train',1);assert d[1].shape==(8,3,24)
    assert all(len(set(scene[:,0,1]))==3 for scene in d[3])
