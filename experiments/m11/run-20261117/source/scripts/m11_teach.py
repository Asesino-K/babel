"""Bounded teaching study; policy reward uses validation, never final test."""
import argparse, copy, hashlib, json, time, platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from babel.teaching import TeachingEnvironment, TeachingObservation, TeachingPolicy, select
from babel.contact import load, fingerprint
from babel.partner_receiver import PartnerReceiver
from babel.audit import balanced_familiar_panel, panel
from babel.acquisition import logits


def write(p, x):
    Path(p).write_text(json.dumps(x, indent=2, allow_nan=False))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@torch.no_grad()
def accuracy(model, sender, data, foreign=True):
    model.eval()
    messages = sender.tokens(data[0])
    probabilities = logits(model, data[1], messages, foreign).softmax(-1)
    return float((probabilities.argmax(-1) == data[2]).float().mean()), probabilities


def models(pair, c):
    foreign, _student, _ = load(Path(pair['A'])/'checkpoint.pt')
    native, student, _ = load(Path(pair['B'])/'checkpoint.pt')
    teacher = PartnerReceiver(student)
    teacher.load_state_dict(torch.load(Path(c['m9'])/f"{pair['pair_seed']}-AB/id_correct/5000.pt", weights_only=False, map_location='cpu')['receiver'])
    return foreign, native, student, teacher.eval().requires_grad_(False)


def episode(base, teacher, sender, data, policy, strategy, budget, c, seed, path=None):
    torch.manual_seed(seed)
    student = copy.deepcopy(base).requires_grad_(True)
    optimizer = torch.optim.Adam(student.parameters(), lr=c['student_lr'])
    with torch.no_grad(): messages = sender.tokens(data[0])
    env = TeachingEnvironment(teacher, data[1], messages)
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed+1)
    logs, logp, checkpoints = [], [], []
    for step in range(budget):
        indices = torch.tensor(rng.choice(len(messages), c['choice_size'], replace=False))
        obs = env.observe(student, indices, step, budget)
        if strategy in ('T3_no_history', 'T3_static'):
            obs = TeachingObservation(obs.uncertainty if strategy == 'T3_no_history' else torch.zeros_like(obs.uncertainty), obs.frequency, torch.zeros_like(obs.repetition), 0., 0.)
        action, probability = select(strategy, obs, policy, generator)
        index = int(indices[action]); before = fingerprint(student)
        scores, target, prediction = env.present(student, index)
        pre = scores.detach().softmax(-1).tolist()[0]
        optimizer.zero_grad(); loss = torch.nn.functional.cross_entropy(scores, torch.tensor([target])); loss.backward(); optimizer.step()
        with torch.no_grad(): post = student(data[1][index:index+1], messages[index:index+1]).softmax(-1).tolist()[0]
        if probability is not None: logp.append(probability)
        logs.append(dict(schema='babel-teaching-v1', step=step+1, teacher_id=env.teacher_hash,
                         student_id=fingerprint(base), strategy=strategy, selected_example=index,
                         candidate_indices=indices.tolist(), candidates=data[3][index].tolist(),
                         message=messages[index].tolist(), policy_observation=obs.features().tolist(),
                         policy_decision=action, prediction=prediction, feedback={'teacher_referent':target,'teacher_agreement':prediction==target},
                         pre_probability=pre, post_probability=post, loss=float(loss.detach()),
                         before=before, after=fingerprint(student), optimizer_steps=1))
        if path and (step+1 in (1, budget//2, budget)):
            checkpoints.append((step+1, copy.deepcopy(student.state_dict())))
    assert fingerprint(teacher) == env.teacher_hash
    if path:
        path.mkdir(parents=True)
        torch.save({'initial':base.state_dict(),'final':student.state_dict(),'optimizer':optimizer.state_dict(),
                    'checkpoints':checkpoints,'seed':seed},path/'student.pt')
        (path/'teaching.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in logs))
    return student, logp, logs


def run(args):
    t=time.monotonic(); torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    c=yaml.safe_load(Path(args.config).read_text()); root=Path(args.output); root.mkdir(parents=True,exist_ok=False)
    write(root/'status.json',{'status':'running','pilot':args.pilot}); (root/'config.yaml').write_text(yaml.safe_dump(c))
    pairs=json.loads(Path(c['pairs']).read_text()); sources={}
    for p in [args.config,'src/babel/teaching.py','scripts/m11_teach.py',c['pairs']]: sources[p]=sha(p)
    budget=c['pilot_budget'] if args.pilot else c['budget']; audit=[]; eligible=[]; m10_audit=[]
    q=balanced_familiar_panel(c['qualification_size'],c['seed']+1)
    # Qualified teachers are selected only on a dedicated qualification panel.
    for pair in pairs[:1] if args.pilot else pairs:
        foreign,native,base,teacher=models(pair,c)
        for arm in ['observation','interaction','teaching','teaching_replay25']:
            cp=Path(c['m10'])/f"{pair['pair_seed']}-AB"/arm/'1000.pt'
            old=copy.deepcopy(base);old.load_state_dict(torch.load(cp,weights_only=False,map_location='cpu')['receiver'])
            mn,_=accuracy(old,native,q,False);mf,_=accuracy(old,foreign,q)
            m10_audit.append(dict(pair=pair['pair_seed'],arm=arm,native=mn,foreign=mf,eligible=min(mn,mf)>=c['qualification_accuracy']))
            sources[str(cp)]=sha(cp)
        na,_=accuracy(teacher,native,q,False); fa,_=accuracy(teacher,foreign,q,True)
        ok=min(na,fa)>=c['qualification_accuracy']
        audit.append(dict(pair=pair['pair_seed'],native=na,foreign=fa,eligible=ok))
        if ok: eligible.append(pair)
        for p in [Path(pair['A'])/'checkpoint.pt',Path(pair['B'])/'checkpoint.pt',Path(c['m9'])/f"{pair['pair_seed']}-AB/id_correct/5000.pt"]:sources[str(p)]=sha(p)
    write(root/'teacher_audit.json',audit);write(root/'m10_teacher_audit.json',m10_audit)
    if not eligible: write(root/'status.json',{'status':'failed','reason':'No qualified bilingual teacher'});return
    # Fixed founder split; no pair outcome selects this split or the policy.
    training_ids={p['pair_seed'] for p in pairs[:c['meta_training_pairs']]}
    policy=TeachingPolicy(); torch.manual_seed(c['seed']); policy=TeachingPolicy()
    opt=torch.optim.Adam(policy.parameters(),lr=c['policy_lr']); meta=[]
    meta_n=2 if args.pilot else c['meta_episodes']
    initial_policy=fingerprint(policy)
    for pair in eligible:
        if pair['pair_seed'] not in training_ids:continue
        foreign,native,base,teacher=models(pair,c)
        validation=balanced_familiar_panel(c['validation_size'],c['seed']+2)
        initial,_=accuracy(base,foreign,validation)
        for rep in range(meta_n):
            data=balanced_familiar_panel(c['pool_size'],c['seed']+1000+pair['pair_seed']*100+rep)
            learner,lp,_=episode(base,teacher,foreign,data,policy,'T3',budget,c,c['seed']+rep+pair['pair_seed'])
            value,_=accuracy(learner,foreign,validation); reward=value-initial
            opt.zero_grad(); loss=-torch.stack(lp).mean()*reward; loss.backward();opt.step()
            meta.append(dict(pair=pair['pair_seed'],episode=rep,reward=reward,policy_loss=float(loss.detach())))
    torch.save({'policy':policy.state_dict(),'optimizer':opt.state_dict(),'training_pairs':sorted(training_ids)},root/'policy.pt')
    pd.DataFrame(meta).to_csv(root/'policy_training.csv',index=False)
    test=balanced_familiar_panel(c['test_size'],c['seed']+3); novel=panel(c['novel_size'],c['seed']+4,2)
    for name,d in [('qualification',q),('validation',balanced_familiar_panel(c['validation_size'],c['seed']+2)),('test',test),('novel',novel)]:np.savez_compressed(root/(name+'.npz'),raw=d[3],labels=d[2].numpy())
    rows=[]
    for pair in eligible:
        foreign,native,base,teacher=models(pair,c)
        seed=c['seed']+100000+pair['pair_seed']; data=balanced_familiar_panel(c['pool_size'],seed)
        np.savez_compressed(root/f"pool-{pair['pair_seed']}.npz",raw=data[3],labels=data[2].numpy())
        initial_native,_=accuracy(base,native,test,False); initial_foreign,_=accuracy(base,foreign,test)
        for strategy in ['T0','T1','T2','T0_information','T3','T3_no_history','T3_static']:
            folder=root/str(pair['pair_seed'])/strategy
            learner,_,logs=episode(base,teacher,foreign,data,policy,strategy,budget,c,seed,folder)
            native_a,nprob=accuracy(learner,native,test,False); foreign_a,fprob=accuracy(learner,foreign,test); novel_a,vprob=accuracy(learner,foreign,novel)
            np.savez_compressed(folder/'predictions.npz',native=nprob.numpy(),foreign=fprob.numpy(),novel=vprob.numpy())
            raw=novel[3]; y=novel[2].numpy(); mask=np.isin(raw[np.arange(len(y)),y,1]*3+raw[np.arange(len(y)),y,2],[0,4,8])
            novel_target=float((vprob.argmax(-1).numpy()[mask]==y[mask]).mean())
            record=dict(pair=pair['pair_seed'],strategy=strategy,split='seen' if pair['pair_seed'] in training_ids else 'unseen',
                        initial_native=initial_native,initial_foreign=initial_foreign,native=native_a,foreign=foreign_a,
                        average=(native_a+foreign_a)/2,forgetting=initial_native-native_a,novel=novel_a,novel_target=novel_target,
                        diversity=len({x['selected_example'] for x in logs})/budget,budget=budget)
            curves=[dict(step=0,native=initial_native,foreign=initial_foreign)]
            saved=torch.load(folder/'student.pt',weights_only=False)
            for step,state in saved['checkpoints']:
                learner.load_state_dict(state)
                na,_=accuracy(learner,native,test,False); fa,_=accuracy(learner,foreign,test)
                curves.append(dict(step=step,native=na,foreign=fa))
            learner.load_state_dict(saved['final'])
            write(folder/'learning_curve.json',curves)
            record['foreign_auc']=float(np.trapezoid([r['foreign'] for r in curves],[r['step'] for r in curves])/budget)
            crossings=[r['step'] for r in curves if r['foreign']>=.8]
            record['first_80_step']=min(crossings) if crossings else None
            record['right_censored_80']=not bool(crossings)
            write(folder/'evaluation.json',record)
            rows.append(record)
    frame=pd.DataFrame(rows);frame.to_csv(root/'outcomes.csv',index=False)
    contrasts=[]; rng=np.random.default_rng(c['seed']+9)
    for split,df in [('all',frame),('unseen',frame[frame['split']=='unseen'])]:
        for reference in ['T0','T1','T2','T0_information','T3_no_history','T3_static']:
            for metric in ['foreign','native','forgetting','novel_target','diversity']:
                table=df.pivot(index='pair',columns='strategy',values=metric)
                if len(table):
                    delta=(table.T3-table[reference]).to_numpy(); bs=rng.choice(delta,(c['bootstrap_resamples'],len(delta)),replace=True).mean(1)
                    contrasts.append(dict(split=split,reference=reference,metric=metric,n_pairs=len(delta),difference=float(delta.mean()),low=float(np.quantile(bs,.025)),high=float(np.quantile(bs,.975))))
    pd.DataFrame(contrasts).to_csv(root/'contrasts.csv',index=False)
    write(root/'provenance.json',{'sources':sources,'python':platform.python_version(),'torch':torch.__version__,'config':c,'initial_policy':initial_policy,'final_policy':fingerprint(policy),'training_pairs':sorted(training_ids),'strategy_information':'All arms query the same8-scene uncertainty panel per step; T0_information matches T0 and is an exact negative control. T3 features exclude identities, seeds, targets and final outcomes.'})
    elapsed=time.monotonic()-t; size=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    write(root/'projection.json',{'elapsed_seconds':elapsed,'projected_full_cpu_minutes':elapsed*(len(pairs) if args.pilot else 1)*(c['budget']/budget)*(c['meta_episodes']/meta_n if args.pilot else 1)/60,'storage_mb':size/2**20,'projected_full_storage_mb':size/2**20*(len(pairs) if args.pilot else 1)*(c['budget']/budget if args.pilot else 1)})
    write(root/'status.json',{'status':'complete','pilot':args.pilot,'elapsed_seconds':elapsed,'eligible_pairs':len(eligible)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/m11_teaching.yaml');p.add_argument('--output',required=True);p.add_argument('--pilot',action='store_true');run(p.parse_args())
