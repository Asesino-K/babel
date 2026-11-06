"""Pure observation projection; target labels never enter this interface."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObservationMask:
    color: bool = True
    shape: bool = True
    size: bool = True
    texture: bool = True


def observe(objects: np.ndarray, mask: ObservationMask = ObservationMask()) -> np.ndarray:
    """Drop inaccessible columns and copy, preventing latent-array aliasing.

    Network encoders in M1 will one-hot encode categorical columns. This
    foundation deliberately has no target, reward, metadata, or concept input.
    """
    if objects.ndim != 2 or objects.shape[1] != 4:
        raise ValueError("expected objects with shape (n, 4)")
    return objects[:, [mask.color, mask.shape, mask.size, mask.texture]].copy()
