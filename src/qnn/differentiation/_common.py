"""Shared numerical checks and evaluation bookkeeping for two-point rules."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

type FloatArray = NDArray[np.float64]
type Function = Callable[[FloatArray], ArrayLike]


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


@dataclass(frozen=True)
class DerivativeResult:
    """One row per output and one C-order column per parameter."""

    jacobian: FloatArray
    parameter_shape: tuple[int, ...]
    evaluations: int

    @property
    def gradient(self) -> FloatArray:
        """Return the single output's derivative in the original parameter shape."""
        if self.jacobian.shape[0] != 1:
            raise ValueError("gradient requires a single output")
        return self.jacobian[0].reshape(self.parameter_shape)

    def as_tensor(self) -> FloatArray:
        """Restore parameter axes after the leading output axis."""
        return self.jacobian.reshape((self.jacobian.shape[0], *self.parameter_shape))


def two_point_jacobian(
    function: Function, parameters: ArrayLike, *, shift: float, divisor: float
) -> DerivativeResult:
    """Evaluate both offsets for each coordinate without a baseline call."""
    if not callable(function):
        raise TypeError("function must be callable")
    point = real_array(parameters, "parameters")
    output_shape = None
    evaluations = 0

    def evaluate(index: tuple[int, ...], offset: float) -> FloatArray:
        nonlocal evaluations, output_shape
        shifted = point.copy()
        with np.errstate(over="ignore"):
            shifted[index] += offset
        if not np.isfinite(shifted[index]) or shifted[index] == point[index]:
            raise ValueError(f"shift at parameter {index} is not representable")
        value = function(shifted)
        evaluations += 1
        output = real_array(value, "function output")
        if output.ndim > 1:
            raise ValueError("function output must be a scalar or vector")
        if output_shape is None:
            output_shape = output.shape
        elif output.shape != output_shape:
            raise ValueError("inconsistent function output shape")
        # Keep the first result even if the callback reuses an output buffer.
        return output.reshape(-1).copy()

    columns = []
    for index in np.ndindex(point.shape):
        plus = evaluate(index, shift)
        minus = evaluate(index, -shift)
        with np.errstate(over="ignore", invalid="ignore"):
            column = (plus - minus) / divisor
        if not np.isfinite(column).all():
            raise ValueError(f"non-finite derivative at parameter {index}")
        columns.append(column)
    return DerivativeResult(np.column_stack(columns), point.shape, evaluations)
