"""Surface integrals using explicit quadrature or uniform-area Monte Carlo."""

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray, real_array
from qnn.data.harmonics import real_harmonics


def _basis_and_weights(
    points: ArrayLike, weights: ArrayLike | None, max_degree: int
) -> tuple[FloatArray, FloatArray]:
    basis = real_harmonics(points, max_degree)
    if basis.ndim != 2:
        raise ValueError("expected an (N, 3) array of Cartesian nodes")
    n = len(basis)
    if weights is None:
        return basis, np.full(n, 4 * np.pi / n)
    w = real_array(weights, "weights")
    if (
        w.shape != (n,)
        or np.any(w < 0)
        or not np.isclose(w.sum(), 4 * np.pi, atol=1e-12, rtol=1e-12)
    ):
        raise ValueError("expected one nonnegative area weight per node, summing to 4π")
    return basis, w


def project_harmonics(
    points: ArrayLike,
    values: ArrayLike,
    weights: ArrayLike | None = None,
    *,
    max_degree: int = 2,
) -> FloatArray:
    """Estimate ∫Y f dΩ. Omit weights only for uniform-area samples."""
    basis, w = _basis_and_weights(points, weights, max_degree)
    f = real_array(values, "sampled values")
    if f.shape != w.shape:
        raise ValueError("expected one scalar value per node")
    return basis.T @ (w * f)


def harmonic_gram(
    points: ArrayLike, weights: ArrayLike | None = None, *, max_degree: int = 2
) -> FloatArray:
    """Estimate ∫Y_i Y_j dΩ. Omitted weights mean uniform-area samples."""
    basis, w = _basis_and_weights(points, weights, max_degree)
    return basis.T @ (w[:, None] * basis)
