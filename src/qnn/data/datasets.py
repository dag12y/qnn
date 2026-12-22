"""Small, balanced two-dimensional binary classification problems."""

from typing import Literal

import numpy as np

from qnn._numeric import FloatArray, scalar

from ._validation import Labels, integer


def make_dataset(
    name: Literal["linear", "xor", "circles"],
    n_samples: int = 80,
    *,
    noise: float = 0.15,
    seed: int = 7,
) -> tuple[FloatArray, Labels]:
    """Return shuffled (N, 2) features and (N,) labels with bounded uniform jitter.

    Linear and XOR jitter leaves the sign of each informative coordinate intact.
    Circles use radial jitter and can overlap when noise reaches 0.5.
    """
    n = integer(n_samples, "n_samples", 4 if name == "xor" else 2)
    width = scalar(noise, "noise")
    if not 0 <= width < 1:
        raise ValueError("noise must lie in [0, 1)")
    rng = np.random.default_rng(integer(seed, "seed", 0))
    i = np.arange(n)
    y = i % 2
    signs = 2 * y - 1
    jitter = rng.uniform(-width, width, n)
    if name == "linear":
        x = np.column_stack((signs + jitter, rng.uniform(-1, 1, n)))
    elif name == "xor":
        # Cycle through all four corners, alternating parity.
        first = 2 * ((i // 2) % 2) - 1
        second = -first * signs
        x = np.column_stack((first + jitter, second + rng.uniform(-width, width, n)))
    elif name == "circles":
        angle = rng.uniform(0, 2 * np.pi, n)
        radius = 1 + y + jitter
        x = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
    else:
        raise ValueError("dataset must be linear, xor or circles")
    order = rng.permutation(n)
    return x[order], y[order]
