"""Shared NumPy validation for differentiation and learning."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

type FloatArray = NDArray[np.float64]


def real_array(values: ArrayLike, name: str) -> FloatArray:
    """Accept finite, nonempty real numeric data without flattening dimensions."""
    array = np.asarray(values)
    if array.size == 0:
        raise ValueError(f"{name} must be nonempty")
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numbers")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def scalar(value: float, name: str) -> float:
    """Validate a real scalar before converting it to a Python float."""
    array = real_array(value, name)
    if array.ndim != 0:
        raise TypeError(f"{name} must be a scalar")
    return float(array)
