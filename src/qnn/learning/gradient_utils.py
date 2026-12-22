"""Global Euclidean norms and explicit direction-preserving clipping."""

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray, real_array, scalar


def gradient_norm(gradient: ArrayLike) -> float:
    """Compute the L2 norm over all axes without squaring large entries directly."""
    g = real_array(gradient, "gradient")
    with np.errstate(over="ignore"):
        norm = np.hypot.reduce(g.ravel(), initial=0.0)
    return scalar(norm, "gradient norm")


def clip_gradient(gradient: ArrayLike, max_norm: float) -> FloatArray:
    """Rescale the entire gradient to max_norm only when it exceeds that limit."""
    limit = scalar(max_norm, "max_norm")
    if limit <= 0:
        raise ValueError("max_norm must be positive")
    g = real_array(gradient, "gradient")
    norm = gradient_norm(g)
    if norm <= limit:
        return g.copy()
    return np.asarray((g / norm) * limit)


def update_norm(before: ArrayLike, after: ArrayLike) -> float:
    """Measure the L2 distance between two equal-shaped parameter arrays."""
    old = real_array(before, "before")
    new = real_array(after, "after")
    if old.shape != new.shape:
        raise ValueError("parameter shapes must match")
    with np.errstate(over="ignore"):
        return gradient_norm(new - old)
