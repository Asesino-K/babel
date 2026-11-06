"""Capacity-controlled partner conditioning; labels never enter forward."""
import copy
import torch
from torch import nn
from torch.nn import functional as F


class PartnerReceiver(nn.Module):
    def __init__(self, receiver):
        super().__init__()
        self.base = copy.deepcopy(receiver)
        self.film = nn.Parameter(torch.zeros(2, 128))
        self.requires_grad_(True)

    def forward(self, candidates, message, identity):
        if message.ndim == 2:
            message = F.one_hot(message.long(), self.base.vocabulary).float()
        _, state = self.base.gru(self.base.embedding(message))
        scale, bias = (identity @ self.film).chunk(2, -1)
        hidden = state[-1]*(1+scale)+bias
        return (self.base.object(candidates)*hidden[:, None]).sum(-1)
