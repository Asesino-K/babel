"""Scientific episode instrumentation; presentation clocks never enter model inference."""
import hashlib
import json
from pathlib import Path

import torch

STAGES = ('target', 'sender_encoding', 'token_generation', 'transmission',
          'receiver_encoding', 'candidate_scoring', 'prediction', 'feedback',
          'parameter_update', 'next_episode')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def forward_trace(sender, receiver, target_features, candidates, temperature=1.0):
    """Run the actual networks once, collecting hooks without changing their mode/RNG.

    Labels deliberately absent from this interface. Gradients remain intact for
    callers doing real training. Only the first batch row is exported as a trace.
    """
    trace = {'sender_states': [], 'token_logits': []}
    handles = []

    def capture(key, sequence=False):
        def hook(_module, _inputs, output):
            if key == 'receiver_state':
                value = output[1][-1, 0]
            else:
                value = output[0]
            value = value.detach().cpu().tolist()
            if sequence:
                trace[key].append(value)
            else:
                trace[key] = value
        return hook

    for module, key, sequence in [(sender.object, 'sender_encoded', False),
                                   (sender.cell, 'sender_states', True),
                                   (sender.head, 'token_logits', True),
                                   (receiver.gru, 'receiver_state', False),
                                   (receiver.object, 'candidate_embeddings', False)]:
        handles.append(module.register_forward_hook(capture(key, sequence)))
    try:
        message = sender(target_features, temperature)
        logits = receiver(candidates, message)
    finally:
        for handle in handles:
            handle.remove()
    trace['candidate_logits'] = logits[0].detach().cpu().tolist()
    trace['candidate_probabilities'] = logits[0].detach().softmax(-1).cpu().tolist()
    return message, logits, trace


def episode_event(*, event_id, experiment_id, run_id, seed, step, sender_id,
                  receiver_id, raw, target_features, candidates, label, tokens,
                  prediction, provenance, origin='historical', trace=None,
                  loss=None, reward=None, updated=False, logical_index=0,
                  metrics=None, condition=None, budget=None):
    """One measured episode with explicit scope/evidence, not ten invented measurements."""
    return {
        'schema_version': 1, 'type': 'episode', 'id': event_id,
        'experiment_id': experiment_id, 'run_id': run_id, 'seed': seed,
        'training_step': step, 'sender_id': sender_id, 'receiver_id': receiver_id,
        'target_object': raw[label], 'sender_observation': target_features,
        'candidate_objects': raw, 'receiver_observations': candidates,
        'message': tokens, 'prediction': prediction, 'correct_target': label,
        'correct': prediction == label, 'loss': loss, 'reward': reward,
        'parameter_update': {'applied': updated, 'scope': 'both agents' if updated else 'evaluation only'},
        'logical_index': logical_index, 'origin': origin, 'trace': trace,
        'metrics': metrics, 'condition': condition, 'contact_budget': budget,
        'provenance': provenance,
        'evidence': {
            'episode': 'recorded' if origin == 'historical' else 'new_live_measurement',
            'correct': 'derived_prediction_equals_label',
            'trace': 'derived_frozen_checkpoint_inference' if origin == 'historical' and trace else
                     'new_live_forward_pass' if trace else 'unavailable',
            'presentation_stages': 'illustrative_order_not_measured_neural_timing',
            'loss_scope': 'individual_pre_update_episode' if loss is not None else 'unavailable',
        },
    }


def write_json(path, value):
    """Atomic status/checkpoint manifest updates for readers in another process."""
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False, indent=2))
    temporary.replace(path)
