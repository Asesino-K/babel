"""Matched acquisition study. No foreign labels in reward/observation objectives."""
import argparse
import copy
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from babel.acquisition import ContactEnvironment, ContextEvidence, acquisition_loss, identifiability, logits
from babel.audit import balanced_familiar_panel, panel
from babel.contact import load, fingerprint
from babel.data import encode
from babel.partner_receiver import PartnerReceiver


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False))


@torch.no_grad()
def evaluate(receiver, senders, panels, folder, step, seed):
    receiver.eval(); rows = []
    for split, d in panels.items():
        x, y, raw = d[1], d[2], d[3]
        for partner, sender in senders.items():
            message = sender.tokens(d[0])
            order = torch.tensor(np.random.default_rng(seed).permutation(len(y)))
            for control, m in [('normal', message), ('shuffled', message[order]), ('constant', torch.zeros_like(message))]:
                probability = logits(receiver, x, m, partner == 'foreign').softmax(-1)
                prediction = probability.argmax(-1)
                name = f'{step}-{split}-{partner}-{control}.npz'
                np.savez_compressed(folder/name, prediction=prediction.numpy(), probability=probability.numpy(), labels=y.numpy(), message=m.numpy())
                novel = np.isin(raw[np.arange(len(y)), y, 1]*3+raw[np.arange(len(y)), y, 2], [0, 4, 8])
                masks = [('all', np.ones(len(y), bool))]
                if split == 'novel':
                    masks += [('novel_target', novel), ('familiar_target', ~novel)]
                for stratum, mask in masks:
                    rows.append(dict(step=step, split=split, partner=partner, control=control, stratum=stratum,
                                     n=int(mask.sum()), accuracy=float((prediction.numpy()[mask] == y.numpy()[mask]).mean()), predictions=name))
    return rows


def run(config, output, pilot):
    started = time.monotonic(); torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    c = yaml.safe_load(Path(config).read_text()); steps = c['pilot_steps'] if pilot else c['steps']
    root = Path(output); root.mkdir(parents=True, exist_ok=False)
    write(root/'status.json', {'status': 'running', 'pilot': pilot})
    (root/'config.yaml').write_text(yaml.safe_dump(c)); write(root/'identifiability.json', identifiability(c['group_size']))
    files = [Path(config), Path('scripts/m10_acquire.py'), Path('src/babel/acquisition.py'), Path('src/babel/agents.py'), Path('src/babel/feedback.py'), Path('src/babel/data.py'), Path('src/babel/audit.py'), Path('src/babel/partner_receiver.py')]
    sources = {str(p): sha(p) for p in files}
    for p in files:
        target = root/'source'/p; target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(p.read_bytes())
    pairs = json.loads((Path(c['m2_run'])/'pairs.json').read_text()); sources[str(Path(c['m2_run'])/'pairs.json')] = sha(Path(c['m2_run'])/'pairs.json')
    if pilot:
        pairs = pairs[:1]
    founders = [p[k] for p in pairs for k in ['A', 'B']]; assert len(set(founders)) == len(founders)
    panels = {'validation': balanced_familiar_panel(c['validation_size'], c['validation_seed']),
              'test': balanced_familiar_panel(c['test_size'], c['test_seed']),
              'novel': panel(c['novel_size'], c['novel_seed'], 2)}
    sets = [set(map(bytes, d[3])) for d in panels.values()]
    assert all(not a & b for i, a in enumerate(sets) for b in sets[i+1:])
    for name, d in panels.items():
        np.savez_compressed(root/(name+'.npz'), raw=d[3], labels=d[2].numpy())
    all_rows, timings = [], []
    checkpoints = sorted(set([0, steps]+[s for s in c['checkpoints'] if s <= steps]))
    for pair in pairs:
        models = {}
        for pop in ['A', 'B']:
            path = Path(pair[pop])/'checkpoint.pt'; sources[str(path)] = sha(path); models[pop] = load(path)[:2]
        hashes = {k: fingerprint(v[0]) for k, v in models.items()}
        for direction in (['AB'] if pilot else ['AB', 'BA']):
            src, dst = direction; seed = c['train_seed']+pair['pair_seed']*10+(direction == 'BA')
            for arm in c['arms']:
                t0 = time.monotonic(); folder = root/f"{pair['pair_seed']}-{direction}"/arm; folder.mkdir(parents=True)
                torch.manual_seed(c['action_seed']+pair['pair_seed'])
                receiver = copy.deepcopy(models[dst][1]).requires_grad_(True)
                if c['partner_conditioning']:
                    receiver = PartnerReceiver(receiver)
                optimizer = torch.optim.Adam(receiver.parameters(), lr=c['learning_rate'])
                initial = fingerprint(receiver); evidence = ContextEvidence(); baseline = 0.
                env = ContactEnvironment(models[src][0], src, dst, seed, c['group_size'])
                native = ContactEnvironment(models[dst][0], dst, dst, seed+1000000, c['group_size'])
                generator = torch.Generator().manual_seed(c['action_seed']+seed)
                stream = (folder/'interactions.jsonl').open('w'); cumulative = hashlib.sha256(); eval_time = 0.; updated = 0
                for step in range(steps+1):
                    if step:
                        replay = arm == 'teaching_replay25' and step % 4 == 0
                        obs = (native if replay else env).observe()
                        assert all(obs.candidates.tobytes() not in s for s in sets)
                        condition = 'teaching' if replay else arm.replace('_replay25', '')
                        support = evidence.observe(obs) if not replay else torch.ones(1, 4, dtype=torch.bool)
                        x = encode(obs.candidates[None]); message = torch.tensor([obs.message]); receiver.train()
                        scores = logits(receiver, x, message, not replay); probabilities = scores.softmax(-1)
                        action = torch.multinomial(probabilities, 1, generator=generator).squeeze(1)
                        feedback = (native if replay else env).feedback(int(action), condition)
                        pre = probabilities.detach().squeeze(0).tolist(); before_hash = fingerprint(receiver)
                        loss = acquisition_loss(scores, action, feedback, condition, support, baseline)
                        if loss is not None:
                            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(receiver.parameters(), c['clip']); optimizer.step(); updated += 1
                        if condition == 'interaction':
                            baseline = .9*baseline+.1*float(feedback['success'])
                        with torch.no_grad():
                            after = logits(receiver, x, message, not replay).softmax(-1).squeeze(0).tolist()
                        evaluator = (native if replay else env).score(int(action))
                        record = dict(schema_version=1, episode_id=f'{pair["pair_seed"]}-{direction}-{arm}-{step}', interaction=step,
                                      sender_id=obs.sender_id, learner_id=obs.learner_id, group_id=obs.group_id, native_replay=replay,
                                      observation=dict(candidates=obs.candidates.tolist(), message=list(obs.message)),
                                      before=dict(probabilities=pre, sampled_action=int(action), greedy_prediction=int(scores.argmax(-1)), model_sha256=before_hash),
                                      feedback=feedback, evidence_support=support.squeeze(0).tolist() if condition == 'observation' else None,
                                      update=dict(condition=condition, loss=None if loss is None else float(loss.detach()), applied=loss is not None),
                                      after=dict(probabilities=after, model_sha256=fingerprint(receiver)), evaluator=evaluator,
                                      checkpoint_before=max(s for s in checkpoints if s < step))
                        line = json.dumps(record, allow_nan=False)+'\n'; stream.write(line); cumulative.update(line.encode())
                    if step in checkpoints:
                        torch.save(dict(receiver=receiver.state_dict(), optimizer=optimizer.state_dict(), step=step, arm=arm, config=c,
                                        torch_rng=torch.get_rng_state(), action_rng=generator.get_state(), baseline=baseline), folder/f'{step}.pt')
                        t = time.monotonic(); rows = evaluate(receiver, {'native': models[dst][0], 'foreign': models[src][0]}, panels, folder, step, seed)
                        for row in rows:
                            row.update(pair_seed=pair['pair_seed'], direction=direction, arm=arm, checkpoint=str((folder/f'{step}.pt').relative_to(root)))
                        all_rows += rows; eval_time += time.monotonic()-t
                stream.close()
                if arm == 'frozen':
                    assert fingerprint(receiver) == initial
                write(folder/'provenance.json', dict(pair=pair, direction=direction, arm=arm, initial_receiver=initial,
                      final_receiver=fingerprint(receiver), train_seed=seed, updates=updated, trace_sha256=cumulative.hexdigest(),
                      foreign_sender_checkpoint=pair[src]+'/checkpoint.pt', native_checkpoint=pair[dst]+'/checkpoint.pt'))
                timings.append(dict(pair=pair['pair_seed'], direction=direction, arm=arm, seconds=time.monotonic()-t0, evaluation_seconds=eval_time))
                pd.DataFrame(all_rows).to_csv(root/'metrics.csv', index=False); print(pair['pair_seed'], direction, arm, flush=True)
        assert all(fingerprint(models[k][0]) == hashes[k] for k in models)
    assert all(sha(p) == h for p, h in sources.items()); write(root/'sources.json', sources)
    pd.DataFrame(timings).to_csv(root/'timing.csv', index=False)
    size = sum(p.stat().st_size for p in root.rglob('*') if p.is_file()); elapsed = time.monotonic()-started
    write(root/'environment.json', dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, threads=1, device='cpu'))
    write(root/'status.json', dict(status='completed', pilot=pilot, seconds=elapsed, bytes=size, pairs=len(pairs), steps=steps, sources_unchanged=True))
    write(root/'manifest.json', {str(p.relative_to(root)): sha(p) for p in root.rglob('*') if p.is_file() and p.name != 'manifest.json'})
    if pilot:
        scale=20; estimated = sum((r['seconds']-r['evaluation_seconds'])*c['steps']/steps+r['evaluation_seconds']*len(c['checkpoints'])/len(checkpoints) for r in timings)*scale
        write(root/'projection.json', dict(cpu_minutes=estimated/60, storage_mb=size*c['steps']/steps*scale/1024**2,
              within_gate=estimated/60 <= c['max_cpu_minutes'] and size*c['steps']/steps*scale/1024**2 <= c['max_storage_mb']))
    print(root, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--config', default='configs/m10_acquisition.yaml'); parser.add_argument('--output', required=True); parser.add_argument('--pilot', action='store_true'); args = parser.parse_args()
    run(args.config, args.output, args.pilot)
