import copy
import hashlib
import json
import platform
import random
import subprocess
import uuid
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from babel.agents import Sender, Receiver
from babel.data import dataset
from babel.evaluation import predict, accuracy
from babel.analysis import analyze


def run(config, output='outputs'):
    c = yaml.safe_load(Path(config).read_text())
    expected = {'seed','hidden','vocabulary','length','train_size','validation_size','test_size','updates','batch_size','learning_rate','clip','temperature_start','temperature_end','device'}
    if set(c) != expected:
        raise ValueError('config keys must match supported M1 schema')
    if any(c[k] <= 0 for k in expected - {'device', 'seed'}):
        raise ValueError('numeric hyperparameters must be positive')
    seed = c['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device(c['device'])
    folder = Path(output) / ('m1-' + uuid.uuid4().hex[:12])
    folder.mkdir(parents=True, exist_ok=False)
    (folder / 'config.yaml').write_text(yaml.safe_dump(c))
    (folder / 'status.json').write_text(json.dumps({'status':'running'}))
    subprocess.run([str(Path(__import__('sys').executable)), '-m', 'pip', 'freeze'], stdout=(folder/'requirements.txt').open('w'), check=True)
    splits = {name: dataset(c[size], seed, name) for name, size in [('train','train_size'),('validation','validation_size'),('test','test_size'),('novel','test_size')]}
    manifest = {name: {'episodes':len(d[2]), 'sha256':hashlib.sha256(d[3].tobytes()+d[2].numpy().tobytes()).hexdigest()} for name,d in splits.items()}
    (folder/'splits.json').write_text(json.dumps(manifest, indent=2))
    tensors = {name: tuple(t.to(device) for t in d[:3]) for name,d in splits.items()}
    args = (c['hidden'], c['vocabulary'], c['length'])
    torch.manual_seed(seed*100+11)
    sender = Sender(*args).to(device)
    torch.manual_seed(seed*100+12)
    receiver = Receiver(*args).to(device)
    torch.manual_seed(seed*100+13)
    baseline = Receiver(*args).to(device)
    optimizer = torch.optim.Adam(list(sender.parameters())+list(receiver.parameters()), lr=c['learning_rate'])
    base_optimizer = torch.optim.Adam(baseline.parameters(), lr=c['learning_rate'])
    rng = np.random.default_rng(np.random.SeedSequence([seed, 20]))
    history, best, best_score = [], None, -1
    initial = accuracy(predict(sender,receiver,*tensors['validation'][:2])[0],tensors['validation'][2])
    for step in range(1,c['updates']+1):
        sender.train(); receiver.train(); baseline.train()
        ix = torch.tensor(rng.integers(c['train_size'],size=c['batch_size']),device=device)
        s,x,y = [v[ix] for v in tensors['train']]
        tau = c['temperature_start']*(c['temperature_end']/c['temperature_start'])**(step/c['updates'])
        optimizer.zero_grad()
        logits = receiver(x,sender(s,tau))
        loss = torch.nn.functional.cross_entropy(logits,y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(sender.parameters())+list(receiver.parameters()),c['clip'])
        optimizer.step()
        base_optimizer.zero_grad()
        base_loss = torch.nn.functional.cross_entropy(baseline(x,torch.zeros((len(y),c['length']),dtype=torch.long,device=device)),y)
        base_loss.backward()
        torch.nn.utils.clip_grad_norm_(baseline.parameters(),c['clip'])
        base_optimizer.step()
        if step == 1 or step % 100 == 0 or step == c['updates']:
            v = tensors['validation']
            val = accuracy(predict(sender,receiver,*v[:2])[0],v[2])
            history.append({'step':step,'loss':float(loss.detach()),'sampled_train_accuracy':accuracy(logits.argmax(-1),y),'validation_accuracy':val,'temperature':tau})
            if val > best_score:
                best_score = val
                best = {'sender':copy.deepcopy(sender.state_dict()), 'receiver':copy.deepcopy(receiver.state_dict()),'step':step}
    sender.load_state_dict(best['sender']); receiver.load_state_dict(best['receiver'])
    checkpoint = {**best,'baseline':baseline.state_dict(),'config':c,'optimizer':optimizer.state_dict(),'baseline_optimizer':base_optimizer.state_dict(),'torch_rng':torch.get_rng_state(),'numpy_rng':rng.bit_generator.state}
    torch.save(checkpoint,folder/'checkpoint.pt')
    pd.DataFrame(history).to_csv(folder/'metrics.csv',index=False)
    results = {'initial_validation_accuracy':initial,'selected_step':best['step'],'random_choice_theoretical':0.25}
    for name,(s,x,y) in tensors.items():
        pred,tokens = predict(sender,receiver,s,x)
        results[name+'_accuracy'] = accuracy(pred,y)
        if name in ('test','novel'):
            results[name+'_shuffled_accuracy'] = accuracy(predict(sender,receiver,s,x,'shuffled',seed+30)[0],y)
            results[name+'_no_message_accuracy'] = accuracy(predict(sender,baseline,s,x,'constant')[0],y)
            results[name+'_random_accuracy'] = accuracy(torch.tensor(np.random.default_rng(seed+31).integers(4,size=len(y)),device=device),y)
            pd.DataFrame({'label':y.cpu(),'prediction':pred.cpu(),'correct':(pred==y).cpu()}).to_csv(folder/(name+'_predictions.csv'),index=False)
        if name == 'test':
            results.update(analyze(splits[name][3],y,tokens,folder))
            results['repeat_message_stability'] = float((tokens == sender.tokens(s)).all(1).float().mean())
            results['message_sha256'] = hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest()
    results['environment'] = {'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'device':str(device)}
    (folder/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    (folder/'status.json').write_text(json.dumps({'status':'completed'}))
    print(folder)
    return folder
