import numpy as np
import torch


@torch.no_grad()
def predict(sender, receiver, target_features, candidates, control='normal', seed=0):
    sender.eval()
    receiver.eval()
    tokens = sender.tokens(target_features)
    if control == 'shuffled':
        order = np.random.default_rng(seed).permutation(len(tokens))
        tokens = tokens[torch.tensor(order, device=tokens.device)]
    elif control == 'constant':
        tokens = torch.zeros_like(tokens)
    return receiver(candidates, tokens).argmax(-1), tokens


def accuracy(prediction, labels):
    return float((prediction == labels).float().mean())
