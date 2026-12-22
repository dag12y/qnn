"""Splitting without replacement, with optional binary stratification."""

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


def _split_sizes(n: int, ratios: ArrayLike) -> NDArray[np.int64]:
    """Assign leftover rows to splits with the largest fractional remainders."""
    ratios = real_array(ratios, "ratios")
    if (
        ratios.shape != (3,)
        or np.any(ratios <= 0)
        or not np.isclose(ratios.sum(), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("three positive split ratios must sum to one")
    expected = n * ratios
    sizes = np.floor(expected).astype(int)
    order = np.argsort(sizes - expected, stable=True)
    sizes[order[: n - sizes.sum()]] += 1
    return sizes


def random_split(
    n_samples: int, ratios: ArrayLike = (0.7, 0.15, 0.15), *, seed: int = 7
) -> Split:
    """Partition a local permutation independently of the regression targets."""
    sizes = _split_sizes(integer(n_samples, "n_samples"), ratios)
    if sizes.min() < 1:
        raise ValueError("each split must contain at least one sample")
    rng = np.random.default_rng(integer(seed, "seed", 0))
    return Split(*np.split(rng.permutation(n_samples), sizes.cumsum()[:-1]))


def stratified_split(
    y: ArrayLike, ratios: ArrayLike = (0.7, 0.15, 0.15), *, seed: int = 7
) -> Split:
    """Round split totals by largest remainder, keeping both classes in each."""
    y = binary(y)
    sizes = _split_sizes(len(y), ratios)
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
