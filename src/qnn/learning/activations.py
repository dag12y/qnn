"""Elementwise output transformations and derivatives with respect to the input."""

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray, real_array


def sigmoid(x: ArrayLike) -> FloatArray:
    """Evaluate 1 / (1 + exp(-x)) using only nonpositive exponents."""
    x = real_array(x, "input")
    with np.errstate(under="ignore"):
        tail = np.exp(-np.abs(x))
    return np.where(x >= 0, 1 / (1 + tail), tail / (1 + tail))


def sigmoid_derivative(x: ArrayLike) -> FloatArray:
    """Evaluate sigmoid(x) * sigmoid(-x) without subtracting nearly equal values."""
    with np.errstate(under="ignore"):
        tail = np.exp(-np.abs(real_array(x, "input")))
        return np.asarray(tail / (1 + tail) ** 2)


def tanh(x: ArrayLike) -> FloatArray:
    """Map each real input to its hyperbolic tangent."""
    return np.asarray(np.tanh(real_array(x, "input")))


def tanh_derivative(x: ArrayLike) -> FloatArray:
    """Return 1 - tanh(x)²."""
    return np.asarray(1 - tanh(x) ** 2)


def identity(x: ArrayLike) -> FloatArray:
    """Return a linear readout with unit slope."""
    return real_array(x, "input").copy()


def identity_derivative(x: ArrayLike) -> FloatArray:
    """Return one for every input."""
    return np.ones_like(real_array(x, "input"))


def _pauli_input(z: ArrayLike) -> FloatArray:
    values = real_array(z, "expectation")
    if np.any(np.abs(values) > 1 + 1e-12):
        raise ValueError("Pauli expectations must lie in [-1, 1] within 1e-12")
    return np.clip(values, -1, 1)


def expectation_to_probability(z: ArrayLike) -> FloatArray:
    """Return P(outcome = -1) = (1 - z) / 2, correcting roundoff up to 1e-12."""
    return np.asarray((1 - _pauli_input(z)) / 2)


def expectation_to_probability_derivative(z: ArrayLike) -> FloatArray:
    """Use the physical slope -1/2, including at roundoff-corrected endpoints."""
    return np.full_like(_pauli_input(z), -0.5)
