"""Exploratory actual FiLM-state inspection; never a claim of separate languages."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd,torch,yaml
from babel.agents import Receiver
from babel.partner_receiver import PartnerReceiver
from babel.data import encode
from babel.controlled_protocol import mapping
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();root=Path(a.run);torch.set_num_threads(1);c=yaml.safe_load((root/'config.yaml').read_text());d=dict(np.load(root/'test.npz'));features=encode(d['raw']);rows=[];hashes={};sources={str(Path(__file__)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
for seed in c['roots']:
 protocol=dict(np.load(root/str(seed)/'protocol.npz'))
 for k in range(5):
  checkpoint=root/str(seed)/str(k)/'correct'/f'{c["steps"]}.pt';sources[str(checkpoint)]=hashlib.sha256(checkpoint.read_bytes()).hexdigest();model=PartnerReceiver(Receiver());model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model']);model.eval();maps,perm=mapping(protocol,k);token=torch.tensor(maps[0]);onehot=torch.nn.functional.one_hot(token,8).float()
  with torch.no_grad():
   _,h=model.base.gru(model.base.embedding(onehot));h=h[-1];states=torch.stack([h*(1+model.film[i,:64])+model.film[i,64:] for i in range(2)])
   for t in range(8):
    context=int(np.flatnonzero((d['sender']==0)&(d['target_type']==t))[0]);x=features[d['query_context'][context]][None]
    for supplied in [0,1]:
     actual=model(x,token[t:t+1],torch.eye(2)[supplied:supplied+1]);derived=(model.base.object(x)*states[supplied,t]).sum(-1)
     torch.testing.assert_close(actual,derived,rtol=1e-5,atol=1e-5)
     file=checkpoint.parent/f'{c["steps"]}-test-{"correct" if supplied==0 else "wrong"}.npz';assert actual.argmax(-1).item()==np.load(file)['prediction'][context]
  v=states.numpy();distance=np.linalg.norm(v[0]-v[1],axis=1);conflict=perm!=np.arange(8)
  file=root/str(seed)/str(k)/'representations.npz';np.savez_compressed(file,messages=token.numpy(),pre_identity=h.numpy(),post_identity=v,conflicting=conflict,l2_distance=distance);hashes[str(file.relative_to(root))]=hashlib.sha256(file.read_bytes()).hexdigest()
  for group,mask in [('all',np.ones(8,bool)),('conflicting',conflict),('nonconflicting',~conflict)]:rows.append(dict(root_seed=seed,level=k,stratum=group,messages=int(mask.sum()),mean_l2=float(distance[mask].mean()) if mask.any() else None))
pd.DataFrame(rows).to_csv(root/'representation_distances.csv',index=False);hashes['representation_distances.csv']=hashlib.sha256((root/'representation_distances.csv').read_bytes()).hexdigest();(root/'representation_manifest.json').write_text(json.dumps({'files':hashes,'sources':sources,'all_readout_checks_passed':True},indent=2));print('Saved 50 actual state probes; 800 conditioned readout comparisons match full model and recorded choices.')
