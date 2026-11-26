import torch
from torch import nn
from torch.nn import functional as F


class Sender(nn.Module):
    def __init__(self, hidden=64, vocabulary=8, length=3, input_dim=10):
        super().__init__()
        self.vocabulary, self.length = vocabulary, length
        self.object = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU())
        self.cell = nn.GRUCell(hidden, hidden)
        self.embedding = nn.Linear(vocabulary, hidden, bias=False)
        self.head = nn.Linear(hidden, vocabulary)

    def forward(self, target, temperature=1.0):
        h = self.object(target)
        previous = torch.zeros_like(h)
        message = []
        for _ in range(self.length):
            h = self.cell(previous, h)
            logits = self.head(h)
            token = F.gumbel_softmax(logits, tau=temperature, hard=True) if self.training else F.one_hot(logits.argmax(-1), self.vocabulary).float()
            message.append(token)
            previous = self.embedding(token)
        return torch.stack(message, 1)

    def tokens(self, target):
        if self.training:
            raise ValueError('tokens requires eval mode')
        return self(target).argmax(-1)


class Receiver(nn.Module):
    def __init__(self, hidden=64, vocabulary=8, length=3, input_dim=10):
        super().__init__()
        self.embedding = nn.Linear(vocabulary, hidden, bias=False)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.object = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.vocabulary = vocabulary

    def forward(self, candidates, message):
        if message.ndim == 2:
            message = F.one_hot(message.long(), self.vocabulary).float()
        _, h = self.gru(self.embedding(message))
        return (self.object(candidates) * h[-1, :, None]).sum(-1)
