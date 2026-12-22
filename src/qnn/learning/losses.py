"""Mean-reduced losses and analytical derivatives with respect to predictions."""

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray, real_array, scalar

from .activations import sigmoid


class LossResult(NamedTuple):
    """Scalar mean loss and gradient with the prediction's original shape."""

    value: float
    gradient: FloatArray


def _inputs(
    prediction: ArrayLike, target: ArrayLike, *, binary: bool = False
) -> tuple[FloatArray, FloatArray]:
    p = real_array(prediction, "prediction")
    y = real_array(target, "target")
    if p.shape != y.shape:
        raise ValueError("prediction and target shapes must match")
    if binary and np.any((y < 0) | (y > 1)):
        raise ValueError("binary targets must lie in [0, 1]")
    return p, y


def _mean(terms: FloatArray, slopes: FloatArray) -> LossResult:
    # Each output contributes 1/N, including each element of a multidimensional array.
    value = np.sum(terms / terms.size)
    return LossResult(
        scalar(value, "loss"), real_array(slopes / terms.size, "gradient")
    )


def mse(prediction: ArrayLike, target: ArrayLike) -> LossResult:
    """Mean squared error and 2 * (prediction - target) / N."""
    p, y = _inputs(prediction, target)
    with np.errstate(over="ignore"):
        residual = p - y
        return _mean(residual**2, 2 * residual)


def mae(prediction: ArrayLike, target: ArrayLike) -> LossResult:
    """Mean absolute error with zero subgradient at equality."""
    p, y = _inputs(prediction, target)
    with np.errstate(over="ignore"):
        residual = p - y
        return _mean(np.abs(residual), np.sign(residual))


def binary_cross_entropy(
    prediction: ArrayLike, target: ArrayLike, *, epsilon: float = 1e-12
) -> LossResult:
    """Mean BCE for probabilities, with clipping included in the derivative.

    The slope is zero in the constant tails and chosen as zero at both kinks.
    Both hard labels and soft binary targets in [0, 1] are supported.
    """
    p, y = _inputs(prediction, target, binary=True)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must lie in [0, 1]")
    eps = scalar(epsilon, "epsilon")
    if not 0 < eps < 0.5 or 1 - eps == 1:
        raise ValueError("epsilon must give representable bounds inside (0, 1)")
    q = np.clip(p, eps, 1 - eps)
    terms = -y * np.log(q) - (1 - y) * np.log1p(-q)
    interior = (p > eps) & (p < 1 - eps)
    slopes = np.where(interior, (q - y) / (q * (1 - q)), 0.0)
    return _mean(terms, slopes)


def binary_cross_entropy_with_logits(
    prediction: ArrayLike, target: ArrayLike
) -> LossResult:
    """Mean BCE for logits z using a stable softplus and sigmoid(z) - target."""
    z, y = _inputs(prediction, target, binary=True)
    # Exponential tails below float64 range safely round to zero.
    with np.errstate(under="ignore"):
        terms = np.maximum(z, 0) - y * z + np.log1p(np.exp(-np.abs(z)))
        # This difference retains tiny gradients when y=1 and z is large.
        slopes = (1 - y) * sigmoid(z) - y * sigmoid(-z)
        return _mean(terms, slopes)
