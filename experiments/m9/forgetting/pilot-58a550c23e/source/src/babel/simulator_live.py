"""Bounded CPU demonstration, isolated from research runs and historical weights."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from babel.agents import Sender, Receiver
from babel.audit import panel
from babel.data import dataset
from babel.simulator import episode_event, forward_trace, sha256, write_json

MAX_UPDATES = 500
MAX_SECONDS = 120


def validate_config(config):
    if set(config) != {'seed', 'updates'}:
        raise ValueError('Exactly seed and updates are required')
    if type(config['seed']) is not int or not 0 <= config['seed'] <= 2**31-1:
        raise ValueError('seed must be an integer between 0 and 2147483647')
    if type(config['updates']) is not int or not 1 <= config['updates'] <= MAX_UPDATES:
        raise ValueError(f'updates must be an integer between 1 and {MAX_UPDATES}')
    return dict(config)


def train_session(folder, config, cancel, pace=0.08):
    """Spawn-process entry point. One log row per genuine optimizer update.

    The optional pacing delay lets visitors follow execution, not scientific time.
    Reproducibility concerns values, not process/wall-clock timing.
    """
    folder = Path(folder)
    started = time.monotonic()
    step = 0
    try:
        config = validate_config(config)
        write_json(folder/'status.json', {'status': 'running', 'updates_completed': 0})
        full = {**config, 'hidden': 64, 'vocabulary': 8, 'length': 3,
                'batch_size': 32, 'train_size': 512, 'validation_size': 128,
                'learning_rate': .001, 'device': 'cpu', 'threads': 1,
                'max_seconds': MAX_SECONDS, 'presentation_pacing_seconds': pace,
                'torch_version': torch.__version__, 'numpy_version': np.__version__}
        write_json(folder/'config.json', full)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        seed = config['seed']
        torch.manual_seed(seed * 100 + 11)
        sender = Sender()
        torch.manual_seed(seed * 100 + 12)
        receiver = Receiver()
        torch.manual_seed(seed * 100 + 13)
        train = dataset(512, seed, 'train')
        # A separate evaluation namespace, not sampled training episodes.
        validation = panel(128, seed + 100000, 0)
        manifest = {name: {'sha256': __import__('hashlib').sha256(d[3].tobytes()+d[2].numpy().tobytes()).hexdigest(), 'episodes': len(d[2])}
                    for name, d in [('train', train), ('validation', validation)]}
        write_json(folder/'splits.json', manifest)
        optimizer = torch.optim.Adam(list(sender.parameters())+list(receiver.parameters()), lr=.001)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 20]))

        @torch.no_grad()
        def evaluate():
            sender.eval(); receiver.eval()
            s, x, y = validation[:3]
            msg = sender(s)
            logits = receiver(x, msg)
            return {'validation_accuracy': float((logits.argmax(-1)==y).float().mean()),
                    'validation_loss': float(torch.nn.functional.cross_entropy(logits, y))}

        initial = evaluate()
        write_json(folder/'initial.json', initial)
        source = [{'path': str(folder/'events.jsonl'), 'sha256': None,
                   'note': 'Append-only live stream. Final hash is stored in manifest.json.'}]
        with (folder/'events.jsonl').open('a', buffering=1) as log:
            for step in range(1, config['updates']+1):
                if cancel.is_set() or time.monotonic()-started > MAX_SECONDS:
                    step -= 1
                    break
                ix = torch.tensor(rng.integers(512, size=32))
                s, x, y = [v[ix] for v in train[:3]]
                sender.train(); receiver.train(); optimizer.zero_grad()
                temperature = 1.0 * .5**(step/config['updates'])
                message, logits, trace = forward_trace(sender, receiver, s, x, temperature)
                individual = torch.nn.functional.cross_entropy(logits, y, reduction='none')
                loss = individual.mean()
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(list(sender.parameters())+list(receiver.parameters()), 5.0)
                optimizer.step()
                metrics = {'step': step, 'loss': float(loss.detach()),
                           'sampled_train_accuracy': float((logits.argmax(-1)==y).float().mean()),
                           'gradient_norm_before_clip': float(norm),
                           'temperature': temperature,
                           'validation_accuracy': None, 'validation_loss': None}
                if step == 1 or step % 10 == 0 or step == config['updates']:
                    metrics.update(evaluate())
                event = episode_event(event_id=f'{folder.name}-{step}', experiment_id='local-demo',
                                      run_id=folder.name, seed=seed, step=step,
                                      sender_id=f'{folder.name}-S', receiver_id=f'{folder.name}-R',
                                      raw=train[3][ix[0]].tolist(), target_features=s[0].tolist(),
                                      candidates=x[0].tolist(), label=int(y[0]),
                                      tokens=message[0].argmax(-1).tolist(), prediction=int(logits[0].argmax(-1)),
                                      trace=trace, loss=float(individual[0].detach()),
                                      updated=True, origin='live', provenance=source,
                                      logical_index=step-1, metrics=metrics)
                event['episode'] = step-1; event['direction'] = 'AA'
                event['initial_evaluation'] = initial
                event['evidence']['parameter_update'] = 'optimizer_step_completed_after_captured_prediction'
                log.write(json.dumps(event, allow_nan=False, separators=(',', ':'))+'\n')
                if cancel.wait(pace):
                    break
        final = evaluate()
        # Every session owns its own directory; never resume a historical checkpoint.
        torch.save({'sender': sender.state_dict(), 'receiver': receiver.state_dict(),
                    'optimizer': optimizer.state_dict(), 'step': step, 'config': full,
                    'torch_rng': torch.get_rng_state(), 'numpy_rng': rng.bit_generator.state}, folder/'checkpoint.pt')
        write_json(folder/'manifest.json', {'events_sha256': sha256(folder/'events.jsonl'),
                   'checkpoint_sha256': sha256(folder/'checkpoint.pt'),
                   'config_sha256': sha256(folder/'config.json'), 'splits': manifest})
        status = 'stopped' if cancel.is_set() else 'completed' if step == config['updates'] else 'time_limit'
        write_json(folder/'status.json', {'status': status, 'updates_completed': step,
                   'initial': initial, 'final': final, 'elapsed_seconds': time.monotonic()-started})
    except Exception as exc:
        write_json(folder/'status.json', {'status': 'failed', 'updates_completed': step,
                   'error': f'{type(exc).__name__}: {exc}'})
        raise
