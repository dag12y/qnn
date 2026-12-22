"""Real Cartesian harmonics orthonormal under surface area dΩ."""

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray, real_array

from .sphere import Coordinates, _cartesian, spherical_to_cartesian

HARMONIC_ORDER = tuple(
    (degree, m) for degree in range(3) for m in range(-degree, degree + 1)
)
_CONSTANT = 1 / np.sqrt(4 * np.pi)
_LINEAR = np.sqrt(3 / (4 * np.pi))
_CROSS = np.sqrt(15 / (4 * np.pi))
_ZONAL = np.sqrt(5 / (16 * np.pi))
_SECTORAL = np.sqrt(15 / (16 * np.pi))


def _index(degree: int, order: int) -> int:
    for value in (degree, order):
        if isinstance(value, bool) or not isinstance(value, int | np.integer):
            raise TypeError("degree and order must be integers")
    if not 0 <= degree <= 2 or abs(int(order)) > degree:
        raise ValueError("require degree 0, 1 or 2 and |order| <= degree")
    return int(degree) ** 2 + int(degree) + int(order)


def real_harmonics(
    points: ArrayLike, max_degree: int = 2, *, coordinates: Coordinates = "cartesian"
) -> FloatArray:
    """Return (..., (max_degree+1)²) values in ascending degree then order."""
    _index(max_degree, 0)
    if coordinates == "cartesian":
        xyz = _cartesian(points)
    elif coordinates == "spherical":
        xyz = spherical_to_cartesian(points)
    else:
        raise ValueError("coordinates must be cartesian or spherical")
    x, y, z = np.moveaxis(xyz, -1, 0)
    columns = [np.full_like(z, _CONSTANT)]
    if max_degree >= 1:
        columns.extend((_LINEAR * y, _LINEAR * z, _LINEAR * x))
    if max_degree == 2:
        columns.extend(
            (
                _CROSS * x * y,
                _CROSS * y * z,
                _ZONAL * (3 * z * z - 1),
                _CROSS * x * z,
                _SECTORAL * (x * x - y * y),
            )
        )
    return np.stack(columns, axis=-1)


def real_harmonic(
    points: ArrayLike,
    degree: int,
    order: int,
    *,
    coordinates: Coordinates = "cartesian",
) -> FloatArray:
    """Evaluate one real Y(degree, order), preserving the point axes."""
    i = _index(degree, order)
    return real_harmonics(points, degree, coordinates=coordinates)[..., i]


def harmonic_combination(
    points: ArrayLike,
    coefficients: ArrayLike,
    *,
    coordinates: Coordinates = "cartesian",
) -> FloatArray:
    """Evaluate a dense expansion with 1, 4 or 9 coefficients in HARMONIC_ORDER."""
    c = real_array(coefficients, "coefficients")
    if c.ndim != 1 or c.size not in (1, 4, 9):
        raise ValueError("expected a coefficient vector of length 1, 4 or 9")
    degree = (1, 4, 9).index(c.size)
    return real_harmonics(points, degree, coordinates=coordinates) @ c
