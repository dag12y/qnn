"""Explicit, reproducible initialization of variational angles in radians."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray


def _finite_scalar(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise TypeError(f"{name} must be a real scalar")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def initialize_parameters(
    shape: tuple[int, int, int],
    strategy: Literal["zeros", "uniform", "normal", "small"] = "zeros",
    *,
    seed: int | None = None,
    low: float = -np.pi,
    high: float = np.pi,
    std: float | None = None,
) -> NDArray[np.float64]:
    """Create (layers, wires, rotations) angles with a local NumPy generator.

    Uniform draws use [low, high). Both Gaussian strategies have mean zero.
    Normal defaults to unit standard deviation and small defaults to 0.01.
    """
    if (
        not isinstance(shape, tuple)
        or len(shape) != 3
        or any(
            isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1
            for n in shape
        )
    ):
        raise ValueError("shape must be a tuple of three positive integers")
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int | np.integer) or seed < 0
    ):
        raise ValueError("seed must be a nonnegative integer or None")
    if not isinstance(strategy, str) or strategy not in (
        "zeros",
        "uniform",
        "normal",
        "small",
    ):
        raise ValueError("strategy must be zeros, uniform, normal or small")
    low = _finite_scalar(low, "low")
    high = _finite_scalar(high, "high")
    if low >= high or not np.isfinite(high - low):
        raise ValueError("uniform range must have finite positive width")
    if std is None:
        std = 0.01 if strategy == "small" else 1.0
    std = _finite_scalar(std, "std")
    if std <= 0:
        raise ValueError("std must be positive")

    if strategy == "zeros":
        return np.zeros(shape)
    rng = np.random.default_rng(seed)
    if strategy == "uniform":
        return rng.uniform(low, high, size=shape)
    angles = rng.normal(0.0, std, size=shape)
    if not np.isfinite(angles).all():
        raise ValueError("std produced non-finite angles")
    return angles
