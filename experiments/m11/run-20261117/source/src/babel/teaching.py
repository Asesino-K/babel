"""Visibility-limited example selection, separate from evaluator truth."""
from dataclasses import dataclass
import copy
import numpy as np
import torch
from torch import nn
from babel.acquisition import logits
from babel.contact import fingerprint


@dataclass(frozen=True)
class TeachingObservation:
    uncertainty: torch.Tensor
    frequency: torch.Tensor
    repetition: torch.Tensor
    progress: float
    previous_success: float

    def features(self):
        n = len(self.frequency)
        return torch.stack((self.uncertainty, self.frequency, self.repetition,
                            torch.full((n,), self.progress),
                            torch.full((n,), self.previous_success)), -1).detach()


class TeachingPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(5, 12), nn.Tanh(), nn.Linear(12, 1))

    def forward(self, observation):
        return self.network(observation.features()).squeeze(-1)


class TeachingEnvironment:
    """Contains no evaluation labels. Teacher demonstrations use its own prediction."""
    def __init__(self, teacher, candidates, messages):
        self.teacher = copy.deepcopy(teacher).eval().requires_grad_(False)
        self.candidates = candidates.detach().clone()
        self.messages = messages.detach().clone()
        with torch.no_grad():
            self.demonstrations = logits(self.teacher, self.candidates, self.messages).argmax(-1)
        self.teacher_hash = fingerprint(self.teacher)
        self.counts = torch.zeros(len(messages))
        _, inverse, counts = torch.unique(messages, dim=0, return_inverse=True, return_counts=True)
        self.frequency = counts[inverse].float()/len(messages)
        self.previous_success = 0.

    def observe(self, student, indices, step, budget):
        with torch.no_grad():
            p = student(self.candidates[indices], self.messages[indices]).softmax(-1)
            entropy = -(p*p.clamp_min(1e-12).log()).sum(-1)/np.log(p.shape[-1])
        return TeachingObservation(entropy, self.frequency[indices],
                                   self.counts[indices]/max(1, budget),
                                   step/budget, self.previous_success)

    def present(self, student, index):
        x, m = self.candidates[index:index+1], self.messages[index:index+1]
        scores = student(x, m)
        prediction = int(scores.argmax(-1))
        demonstration = int(self.demonstrations[index])
        self.previous_success = float(prediction == demonstration)
        self.counts[index] += 1
        # Release the teacher's own referent only after the student's decision.
        return scores, demonstration, prediction


def select(strategy, observation, policy, generator):
    if strategy in ('T0', 'T0_information'):
        scores = torch.zeros_like(observation.frequency)
    elif strategy == 'T1':
        scores = observation.frequency.clamp_min(1e-12).log()
    elif strategy == 'T2':
        return int(observation.uncertainty.argmax()), None
    elif strategy.startswith('T3'):
        scores = policy(observation)
    else:
        raise ValueError(strategy)
    probabilities = scores.softmax(-1)
    action = torch.multinomial(probabilities, 1, generator=generator).squeeze()
    return int(action), probabilities[action].clamp_min(1e-12).log()
