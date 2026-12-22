"""Checks shared by data preparation, training and evaluation."""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qnn._numeric import FloatArray, real_array

type Task = Literal["classification", "regression"]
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


def continuous(values: ArrayLike) -> FloatArray:
    """One real, finite target per row, without clipping or broadcasting."""
    y = real_array(values, "targets")
    if y.ndim != 1:
        raise ValueError("expected a vector of regression targets")
    return y


def dataset(
    x: ArrayLike, y: ArrayLike, *, task: Task = "classification"
) -> tuple[np.ndarray, Labels | FloatArray]:
    if task not in ("classification", "regression"):
        raise ValueError("task must be classification or regression")
    matrix = features(x)
    targets = continuous(y) if task == "regression" else binary(y)
    if len(matrix) != len(targets):
        raise ValueError("expected one target per sample")
    return matrix, targets
