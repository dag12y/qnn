"""Cross-check expectation derivatives at a fixed input and parameter point."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray, scalar
from qnn.quantum import VariationalCircuit
from qnn.quantum.backend import Pauli

from .finite_difference import DEFAULT_STEP, _validate_step, finite_difference
from .parameter_shift import parameter_shift


@dataclass(frozen=True)
class GradientCheck:
    """Mismatch indices are (output, layer, wire position, rotation slot)."""

    max_absolute_error: float
    mean_absolute_error: float
    max_relative_error: float
    mismatches: tuple[tuple[int, ...], ...]
    shift_evaluations: int
    finite_difference_evaluations: int

    @property
    def passed(self) -> bool:
        """Whether every entry satisfied the combined tolerance."""
        return not self.mismatches


def check_gradients(
    model: VariationalCircuit,
    parameters: ArrayLike,
    observables: Sequence[tuple[Pauli, int]],
    features: ArrayLike | None = None,
    *,
    step: float = DEFAULT_STEP,
    atol: float = 1e-7,
    rtol: float = 1e-5,
) -> GradientCheck:
    """Compare both methods using |a-b| <= atol + rtol * max(|a|, |b|).

    The relative error statistic uses a floor of max(atol, float64 epsilon)
    so that two zero derivatives have zero error.
    """
    # Reject invalid settings before spending any circuit evaluations.
    step = _validate_step(step)
    atol = scalar(atol, "atol")
    rtol = scalar(rtol, "rtol")
    if atol < 0 or rtol < 0:
        raise ValueError("tolerances must be nonnegative")

    def expectations(angles: FloatArray) -> FloatArray:
        return model.expectations(angles, observables, features)

    shifted = parameter_shift(model, parameters, observables, features)
    numerical = finite_difference(expectations, parameters, step=step)
    a, b = shifted.as_tensor(), numerical.as_tensor()
    error = np.abs(a - b)
    scale = np.maximum(np.abs(a), np.abs(b))
    relative = error / np.maximum(scale, max(atol, np.finfo(float).eps))
    failed = np.argwhere(error > atol + rtol * scale)
    return GradientCheck(
        max_absolute_error=float(error.max()),
        mean_absolute_error=float(error.mean()),
        max_relative_error=float(relative.max()),
        mismatches=tuple(tuple(map(int, index)) for index in failed),
        shift_evaluations=shifted.evaluations,
        finite_difference_evaluations=numerical.evaluations,
    )
