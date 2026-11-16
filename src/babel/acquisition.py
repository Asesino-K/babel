"""Contact boundary: observations omit labels; feedback is released after action."""
from dataclasses import dataclass
from itertools import combinations, product
import numpy as np
import torch
from babel.data import encode
from babel.feedback import reward_loss
from babel.partner_receiver import PartnerReceiver


@dataclass(frozen=True)
class Observation:
    episode_id: str
    group_id: int
    sender_id: str
    learner_id: str
    candidates: np.ndarray
    message: tuple


class ContactEnvironment:
    def __init__(self, sender, sender_id, learner_id, seed, group_size=3):
        self.sender, self.sender_id, self.learner_id = sender, sender_id, learner_id
        self.seed, self.group_size = seed, group_size
        self.rng = np.random.default_rng(seed)
        self.order = 0
        self.sender.eval().requires_grad_(False)

    def observe(self):
        slot = self.order % self.group_size
        if slot == 0:
            pairs = np.array([1, 2, 3, 5, 6, 7])
            self.pool = np.column_stack((self.rng.random(6), pairs//3, pairs%3, self.rng.integers(3, size=6)))
            self.referent = int(self.rng.integers(6))
        distractors = self.rng.choice([i for i in range(6) if i != self.referent], 3, replace=False)
        indices = self.rng.permutation(np.r_[self.referent, distractors])
        raw = self.pool[indices].copy()
        self._target = int(np.flatnonzero(indices == self.referent)[0])
        with torch.no_grad():
            message = tuple(self.sender.tokens(encode(raw[self._target:self._target+1])).squeeze(0).tolist())
        observation = Observation(f'{self.seed}:{self.order}', self.order//self.group_size,
                                  self.sender_id, self.learner_id, raw, message)
        self.order += 1
        return observation

    def feedback(self, action, condition):
        if action not in range(4):
            raise ValueError('action must identify one of four candidates')
        if condition in ('observation', 'frozen'):
            return {}
        if condition == 'interaction':
            return {'success': bool(action == self._target)}
        if condition == 'teaching':
            return {'target': self._target}
        raise ValueError('unknown acquisition condition')

    def score(self, action):
        """Evaluator only: never passed to the learner or its objective."""
        return {'target': self._target, 'correct': bool(action == self._target)}


class ContextEvidence:
    def __init__(self):
        self.group_id, self.possible = None, set()

    def observe(self, observation):
        current = {tuple(row) for row in observation.candidates}
        self.possible = current if observation.group_id != self.group_id else self.possible & current
        self.group_id = observation.group_id
        return torch.tensor([[tuple(row) in self.possible for row in observation.candidates]])


def identifiability(group_size=3):
    contexts = [set((0,)+s) for s in combinations(range(1, 6), 3)]
    sizes = [len(set.intersection(*sets)) for sets in product(contexts, repeat=group_size)]
    return {'groups_enumerated': len(sizes), 'mean_support': float(np.mean(sizes)),
            'singleton_fraction': sizes.count(1)/len(sizes), 'maximum_support': max(sizes),
            'stable_referent_promise': True}


def logits(receiver, candidates, message, foreign=True):
    if isinstance(receiver, PartnerReceiver):
        identity = torch.zeros(len(candidates), 2)
        identity[:, int(foreign)] = 1
        return receiver(candidates, message, identity)
    return receiver(candidates, message)


def acquisition_loss(scores, action, feedback, condition, support, baseline):
    if condition == 'observation':
        return -(scores.masked_fill(~support, -torch.inf).logsumexp(-1)-scores.logsumexp(-1)).mean()
    if condition == 'interaction':
        logp = scores.log_softmax(-1).gather(1, action[:, None]).squeeze(1)
        return reward_loss(logp, torch.tensor([float(feedback['success'])]), baseline)
    if condition == 'teaching':
        return torch.nn.functional.cross_entropy(scores, torch.tensor([feedback['target']]))
    if condition == 'frozen':
        return None
    raise ValueError('unknown acquisition condition')
