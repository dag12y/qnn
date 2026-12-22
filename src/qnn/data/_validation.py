"""Checks shared by data preparation, training and evaluation."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qnn._numeric import real_array

type Labels = NDArray[np.int64]


def integer(value: int, name: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def binary(values: ArrayLike) -> Labels:
    y = real_array(values, "labels")
    if y.ndim != 1 or not np.all((y == 0) | (y == 1)):
        raise ValueError("expected a vector of binary labels")
    return y.astype(np.int64)


def features(values: ArrayLike, ndim: int = 2) -> np.ndarray:
    """Keep complex amplitudes and binary inputs intact for M2."""
    x = np.asarray(values)
    if x.ndim != ndim or not x.size or x.dtype.kind not in "biufc":
        raise ValueError(f"expected nonempty numeric features of rank {ndim}")
    if not np.isfinite(x).all():
        raise ValueError("features must be finite")
    return x


def dataset(x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, Labels]:
    matrix, labels = features(x), binary(y)
    if len(matrix) != len(labels):
        raise ValueError("expected one label per sample")
    return matrix, labels
