"""Stratification without replacement for two classes."""

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qnn._numeric import real_array

from ._validation import binary, integer


class Split(NamedTuple):
    """Disjoint index vectors for use on both features and labels."""

    train: NDArray[np.int64]
    validation: NDArray[np.int64]
    test: NDArray[np.int64]


def stratified_split(
    y: ArrayLike, ratios: ArrayLike = (0.7, 0.15, 0.15), *, seed: int = 7
) -> Split:
    """Round split totals by largest remainder, keeping both classes in each."""
    y = binary(y)
    ratios = real_array(ratios, "ratios")
    if (
        ratios.shape != (3,)
        or np.any(ratios <= 0)
        or not np.isclose(ratios.sum(), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("three positive split ratios must sum to one")
    expected = len(y) * ratios
    sizes = np.floor(expected).astype(int)
    order = np.argsort(sizes - expected, stable=True)
    sizes[order[: len(y) - sizes.sum()]] += 1
    if sizes.min() < 2 or np.bincount(y, minlength=2).min() < 3:
        raise ValueError("need room for both classes in every split")

    # Reserve one slot per class. Assign remaining positives where the
    # proportional quota is most underfilled, respecting split capacity.
    quota = sizes * y.mean()
    positives = np.clip(np.floor(quota).astype(int), 1, sizes - 1)
    while positives.sum() < y.sum():
        positives[
            np.argmax(np.where(positives < sizes - 1, quota - positives, -np.inf))
        ] += 1
    while positives.sum() > y.sum():
        positives[np.argmax(np.where(positives > 1, positives - quota, -np.inf))] -= 1

    rng = np.random.default_rng(integer(seed, "seed", 0))
    groups = []
    for label, counts in enumerate((sizes - positives, positives)):
        indices = rng.permutation(np.flatnonzero(y == label))
        groups.append(np.split(indices, counts.cumsum()[:-1]))
    return Split(
        *(rng.permutation(np.concatenate(pair)) for pair in zip(*groups, strict=True))
    )
