import numpy as np
import torch
from babel.world import sample_world
from babel.perception import observe


def encode(x):
    x = observe(x.reshape(-1, 4)).reshape(x.shape)
    return torch.tensor(np.concatenate([x[..., :1]] + [np.eye(3)[x[..., i].astype(int)] for i in (1, 2, 3)], axis=-1), dtype=torch.float32)


def dataset(n, seed, split):
    # Namespace IDs are stable, independent of Python hash randomization.
    rng = np.random.default_rng(np.random.SeedSequence([seed, {'train': 1, 'validation': 2, 'test': 3, 'novel': 4}[split]]))
    allowed = [i for i in range(9) if i not in (0, 4, 8)]
    objects, labels = [], []
    for _ in range(n):
        pairs = rng.choice(allowed, 4, replace=False)
        target = int(rng.integers(4))
        if split == 'novel':
            pairs[target] = rng.choice([0, 4, 8])
        x = sample_world(4, rng)
        x[:, 1], x[:, 2] = pairs // 3, pairs % 3
        order = rng.permutation(4)
        objects.append(x[order])
        labels.append(int(np.flatnonzero(order == target)[0]))
    raw = np.array(objects)
    y = torch.tensor(labels)
    candidates = encode(raw)
    sender = candidates[torch.arange(n), y].clone()
    return sender, candidates, y, raw
