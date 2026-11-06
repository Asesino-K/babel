"""Latent objects; category integers are attributes, never message meanings."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WorldDistribution:
    color_low: float = 0.0
    color_high: float = 1.0
    shape_probs: tuple[float, ...] = (1 / 3, 1 / 3, 1 / 3)
    size_probs: tuple[float, ...] = (1 / 3, 1 / 3, 1 / 3)
    texture_probs: tuple[float, ...] = (1 / 3, 1 / 3, 1 / 3)

    def __post_init__(self):
        if not 0 <= self.color_low < self.color_high <= 1:
            raise ValueError("color bounds must satisfy 0 <= low < high <= 1")
        for probs in (self.shape_probs, self.size_probs, self.texture_probs):
            if len(probs) != 3 or not np.all(np.isfinite(probs)) or np.any(np.array(probs) < 0) or not np.isclose(sum(probs), 1):
                raise ValueError("each attribute needs three nonnegative probabilities summing to one")


def sample_world(n: int, rng: np.random.Generator, distribution: WorldDistribution = WorldDistribution()) -> np.ndarray:
    """Return (n, 4) rows: scalar color, shape, size, texture; no IDs."""
    if n < 0:
        raise ValueError("n must be nonnegative")
    return np.column_stack((
        rng.uniform(distribution.color_low, distribution.color_high, n),
        rng.choice(3, n, p=distribution.shape_probs),
        rng.choice(3, n, p=distribution.size_probs),
        rng.choice(3, n, p=distribution.texture_probs),
    ))
