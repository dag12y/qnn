"""Reproducible regression targets specified in a normalized harmonic basis."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray, real_array, scalar

from .harmonics import (
    _CONSTANT,
    _CROSS,
    _LINEAR,
    _SECTORAL,
    _ZONAL,
    harmonic_combination,
)
from .sphere import cartesian_to_spherical, sample_sphere

type Target = Literal["Y00", "Y10", "Y20", "Y22", "zonal", "non_zonal", "combination"]


@dataclass(frozen=True)
class SphericalDataset:
    """Coefficients and analytical range describe the returned, scaled targets."""

    points: FloatArray
    angles: FloatArray
    targets: FloatArray
    coefficients: FloatArray
    target: Target
    seed: int
    target_scale: float
    target_range: tuple[float, float]


def degree_two_matrix(coefficients: ArrayLike) -> FloatArray:
    """Return Q for r.T @ Q @ r in M7 order m = -2 through 2."""
    c = real_array(coefficients, "coefficients")
    if c.shape != (5,):
        raise ValueError("expected five degree-two coefficients")
    # Write 3z² - 1 as 2z² - x² - y² on the sphere. The extrema of
    # r.T @ A @ r on unit vectors are the extreme eigenvalues of A.
    xy, yz, zonal, xz, diff = c * [
        _CROSS / 2,
        _CROSS / 2,
        _ZONAL,
        _CROSS / 2,
        _SECTORAL,
    ]
    matrix = [[diff - zonal, xy, xz], [xy, -diff - zonal, yz], [xz, yz, 2 * zonal]]
    return np.asarray(matrix)


def _quadratic_range(c: FloatArray) -> tuple[float, float]:
    eigenvalues = np.linalg.eigvalsh(degree_two_matrix(c))
    return float(eigenvalues[0]), float(eigenvalues[-1])


def make_spherical_dataset(
    target: Target = "zonal",
    n_samples: int = 80,
    *,
    coefficients: ArrayLike | None = None,
    seed: int = 7,
    target_scale: float = 1.0,
) -> SphericalDataset:
    """Sample a target divided by a positive, explicit scale independent of data.

    For "combination" supply five normalized degree-two coefficients in order
    -2, -1, 0, 1, 2. Other targets have fixed coefficients.
    """
    scale = scalar(target_scale, "target_scale")
    if scale <= 0:
        raise ValueError("target_scale must be positive")
    c = np.zeros(9)
    if target == "combination":
        if coefficients is None:
            raise ValueError("combination requires five coefficients")
        values = real_array(coefficients, "coefficients")
        if values.shape != (5,):
            raise ValueError("expected five degree-two coefficients")
        c[4:] = values
    else:
        if coefficients is not None:
            raise ValueError("only combination accepts coefficients")
        presets = {
            "Y00": (0, 1.0),
            "Y10": (2, 1.0),
            "Y20": (6, 1.0),
            "Y22": (8, 1.0),
            "zonal": (6, 1 / (2 * _ZONAL)),
            "non_zonal": (8, 1 / _SECTORAL),
        }
        if target not in presets:
            raise ValueError("unsupported spherical target")
        index, c_value = presets[target]
        c[index] = c_value

    with np.errstate(over="ignore"):
        c = real_array(c / scale, "scaled coefficients")
    if target == "Y00":
        bounds = (float(_CONSTANT / scale),) * 2
    elif target == "Y10":
        bounds = (-float(_LINEAR / scale), float(_LINEAR / scale))
    else:
        bounds = _quadratic_range(c[4:])
    points = sample_sphere(n_samples, seed=seed)
    y = harmonic_combination(points, c)
    return SphericalDataset(
        points, cartesian_to_spherical(points), y, c, target, seed, scale, bounds
    )
