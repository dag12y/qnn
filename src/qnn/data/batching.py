"""Paired shuffling and complete minibatch traversal."""

from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray

from ._validation import Labels, Task, dataset, integer


def shuffle_dataset(
    x: ArrayLike,
    y: ArrayLike,
    *,
    rng: np.random.Generator,
    task: Task = "classification",
) -> tuple[np.ndarray, Labels | FloatArray]:
    """Shuffle features and targets together using a caller-owned random stream."""
    x, y = dataset(x, y, task=task)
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
    task: Task = "classification",
) -> Iterator[tuple[np.ndarray, Labels | FloatArray]]:
    """Yield every row once. Use task="regression" for continuous targets."""
    size = integer(batch_size, "batch_size")
    x, y = (
        dataset(x, y, task=task)
        if rng is None
        else shuffle_dataset(x, y, rng=rng, task=task)
    )
    for start in range(0, len(y), size):
        yield x[start : start + size], y[start : start + size]
