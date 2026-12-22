"""Numerical derivatives of scalar and vector functions."""

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import scalar

from ._common import DerivativeResult, Function, two_point_jacobian

DEFAULT_STEP = 1e-5


def _validate_step(step: float) -> float:
    h = scalar(step, "step")
    if h <= 0 or not np.isfinite(2 * h):
        raise ValueError("step must be positive with finite 2 * step")
    return h


def finite_difference(
    function: Function, parameters: ArrayLike, *, step: float = DEFAULT_STEP
) -> DerivativeResult:
    """Approximate each column by [f(x + h e_j) - f(x - h e_j)] / (2h).

    The callback receives a fresh float64 array in the original shape. It must
    consistently return a real scalar or a real vector. Smaller steps reduce
    truncation error until subtraction starts losing significant digits.
    """
    h = _validate_step(step)
    return two_point_jacobian(function, parameters, shift=h, divisor=2 * h)
