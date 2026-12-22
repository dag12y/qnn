"""Classical chain rule for a scalar expression of measured outputs."""

from math import prod

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray, real_array


def vector_jacobian_product(
    jacobian: ArrayLike, upstream: ArrayLike, parameter_shape: tuple[int, ...]
) -> FloatArray:
    """Compute J.T @ upstream and restore the original C-order parameter axes.

    J has shape (M, P). Supply one upstream derivative per output, or a scalar
    for M = 1. The product of the parameter dimensions must equal P.
    """
    matrix = real_array(jacobian, "jacobian")
    weights = real_array(upstream, "upstream")
    if matrix.ndim != 2:
        raise ValueError("jacobian must have shape (outputs, parameters)")
    if weights.ndim == 0:
        weights = weights.reshape(1)
    if weights.shape != (matrix.shape[0],):
        raise ValueError("upstream must have one entry per output")
    if not isinstance(parameter_shape, tuple) or any(
        isinstance(d, bool) or not isinstance(d, int | np.integer) or d <= 0
        for d in parameter_shape
    ):
        raise ValueError("parameter_shape must be a tuple of positive dimensions")
    if prod(parameter_shape) != matrix.shape[1]:
        raise ValueError("parameter_shape must match the Jacobian column count")
    with np.errstate(over="ignore", invalid="ignore"):
        gradient = matrix.T @ weights
    return real_array(gradient, "parameter gradient").reshape(parameter_shape)
