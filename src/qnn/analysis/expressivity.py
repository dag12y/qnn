"""Uniform-sphere error identities and controls for the restricted M8 models."""

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray, real_array
from qnn.data import real_harmonics


def _matrix(value: ArrayLike) -> FloatArray:
    q = real_array(value, "quadratic form")
    if q.shape != (3, 3) or not np.allclose(q, q.T, atol=1e-12, rtol=0):
        raise ValueError("expected a symmetric 3 by 3 matrix")
    return q


def quadratic_mse(difference: ArrayLike) -> float:
    """Uniform average of (r.T D r)² from the isotropic fourth moment."""
    d = _matrix(difference)
    return float((np.trace(d) ** 2 + 2 * np.trace(d @ d)) / 15)


def single_copy_mse(target: ArrayLike) -> float:
    """Unit-gain Pauli readout is odd and every quadratic target is even."""
    return 1 / 3 + quadratic_mse(target)


class Optimum(NamedTuple):
    """Two independently rotated local Z directions and their attainable MSE."""

    a: FloatArray
    b: FloatArray
    mse: float


def optimal_directions(target: ArrayLike) -> Optimum:
    """Minimize error for one local layer, CNOT and target Z on identical copies."""
    q = _matrix(target)
    if abs(np.trace(q)) > 1e-12:
        raise ValueError("expected a traceless harmonic target")
    values, axes = np.linalg.eigh(q)
    # Align the positive and negative eigenspaces of S with Q's extremes.
    # The derivative of 15*MSE in their common frame is 4t - 2(h+l).
    t = np.clip((values[-1] + values[0]) / 2, -1, 1)
    plus = np.sqrt((1 + t) / 2) * axes[:, -1]
    minus = np.sqrt((1 - t) / 2) * axes[:, 0]
    a, b = plus + minus, plus - minus
    s = (np.outer(a, b) + np.outer(b, a)) / 2
    return Optimum(a, b, quadratic_mse(s - q))


def direction_angles(direction: ArrayLike) -> FloatArray:
    """RX, RY, RZ angles realizing the requested effective local Z axis."""
    v = real_array(direction, "direction")
    if v.shape != (3,) or abs(np.linalg.norm(v) - 1) > 1e-12:
        raise ValueError("expected a unit direction")
    x, y, z = v
    # Third row of Ry(beta) Rx(alpha) is (-sin beta, cos beta sin alpha,
    # cos beta cos alpha). The trailing Rz does not affect this row.
    return np.array([np.arctan2(y, z), np.arctan2(-x, np.hypot(y, z)), 0.0])


def fit_harmonics(train_points: ArrayLike, train_values: ArrayLike) -> FloatArray:
    """Fit only the five degree-two coefficients, using training rows exclusively."""
    basis = real_harmonics(train_points)[..., 4:]
    y = real_array(train_values, "training targets")
    if basis.ndim != 2 or y.shape != (len(basis),):
        raise ValueError("expected one scalar per training point")
    coefficients, _, rank, _ = np.linalg.lstsq(basis, y, rcond=None)
    if rank != 5:
        raise ValueError("training design must span the five degree-two modes")
    return coefficients
