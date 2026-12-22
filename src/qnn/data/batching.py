"""Paired shuffling and complete minibatch traversal."""

from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike

from ._validation import Labels, dataset, integer


def shuffle_dataset(
    x: ArrayLike, y: ArrayLike, *, rng: np.random.Generator
) -> tuple[np.ndarray, Labels]:
    """Shuffle features and labels together using a caller-owned random stream."""
    x, y = dataset(x, y)
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a NumPy Generator")
    order = rng.permutation(len(y))
    return x[order], y[order]


def iter_minibatches(
    x: ArrayLike,
    y: ArrayLike,
    batch_size: int,
    *,
    rng: np.random.Generator | None = None,
) -> Iterator[tuple[np.ndarray, Labels]]:
    """Yield every row once. Supply a generator to shuffle before slicing."""
    size = integer(batch_size, "batch_size")
    x, y = dataset(x, y) if rng is None else shuffle_dataset(x, y, rng=rng)
    for start in range(0, len(y), size):
        yield x[start : start + size], y[start : start + size]
