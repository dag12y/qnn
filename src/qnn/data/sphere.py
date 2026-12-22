"""Unit-sphere coordinates in radians, with coordinates on the last axis."""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray, real_array

from ._validation import integer

type Coordinates = Literal["cartesian", "spherical"]
TAU = 2 * np.pi


def _azimuth(phi: FloatArray) -> FloatArray:
    wrapped = np.remainder(phi, TAU)
    # Rounding a tiny negative angle modulo 2π can give the upper endpoint.
    return np.where(wrapped == TAU, 0.0, wrapped)


def spherical_angles(points: ArrayLike) -> FloatArray:
    """Validate (..., 2) polar/azimuth pairs and wrap azimuth to [0, 2π)."""
    a = real_array(points, "angles")
    if a.shape[-1:] != (2,):
        raise ValueError("expected (..., 2) pairs of theta and phi")
    theta = a[..., 0]
    if np.any((theta < 0) | (theta > np.pi)):
        raise ValueError("theta must lie in [0, π]")
    return np.stack((theta, _azimuth(a[..., 1])), axis=-1)


def spherical_to_cartesian(angles: ArrayLike) -> FloatArray:
    """Map (..., 2) angles to (..., 3) unit vectors with polar axis +Z."""
    a = spherical_angles(angles)
    theta, phi = a[..., 0], a[..., 1]
    radius = np.where(theta == np.pi, 0.0, np.sin(theta))
    return np.stack(
        (radius * np.cos(phi), radius * np.sin(phi), np.cos(theta)), axis=-1
    )


def _cartesian(points: ArrayLike, *, normalize: bool = False) -> FloatArray:
    xyz = real_array(points, "Cartesian points")
    if xyz.shape[-1:] != (3,):
        raise ValueError("expected (..., 3) Cartesian coordinates")
    if type(normalize) is not bool:
        raise TypeError("normalize must be boolean")
    if normalize:
        # Scale first so very large and very small nonzero vectors work too.
        peak = np.max(np.abs(xyz), axis=-1, keepdims=True)
        if np.any(peak == 0):
            raise ValueError("cannot normalize a zero vector")
        xyz = xyz / peak
    elif np.any(np.abs(xyz) > 1 + 1e-12):
        raise ValueError("expected unit vectors")
    length = np.linalg.norm(xyz, axis=-1, keepdims=True)
    if not normalize and np.any(np.abs(length - 1) > 1e-12):
        raise ValueError("expected unit vectors")
    return xyz / length


def cartesian_to_spherical(points: ArrayLike, *, normalize: bool = False) -> FloatArray:
    """Require unit length within 1e-12 or normalize explicitly. Poles use φ=0."""
    x, y, z = np.moveaxis(_cartesian(points, normalize=normalize), -1, 0)
    theta = np.arccos(np.clip(z, -1, 1))
    # Near a pole cos(theta) can round to ±1 despite a nonzero transverse radius.
    radial = np.hypot(x, y)
    theta = np.where(radial < 1e-6, np.arctan2(radial, z), theta)
    phi = np.where(radial == 0, 0.0, _azimuth(np.arctan2(y, x)))
    return np.stack((theta, phi), axis=-1)


def sample_sphere(n_samples: int, *, seed: int = 7) -> FloatArray:
    """Draw (N, 3) Cartesian points uniformly in area using u=cos(theta)."""
    n = integer(n_samples, "n_samples")
    rng = np.random.default_rng(integer(seed, "seed", 0))
    theta = np.arccos(rng.uniform(-1, 1, n))
    phi = rng.uniform(0, TAU, n)
    return spherical_to_cartesian(np.column_stack((theta, phi)))


def angular_grid(n_theta: int = 65, n_phi: int = 128) -> FloatArray:
    """Return (n_theta, n_phi, 2) display angles including poles, omitting 2π."""
    theta = np.linspace(0, np.pi, integer(n_theta, "n_theta", 2))
    phi = np.linspace(0, TAU, integer(n_phi, "n_phi"), endpoint=False)
    return np.stack(np.meshgrid(theta, phi, indexing="ij"), axis=-1)


def sphere_quadrature(n_z: int = 6, n_phi: int = 12) -> tuple[FloatArray, FloatArray]:
    """Return Cartesian nodes and dΩ weights for Gauss–Legendre × periodic sums."""
    z, w = np.polynomial.legendre.leggauss(integer(n_z, "n_z"))
    phi = np.linspace(0, TAU, integer(n_phi, "n_phi"), endpoint=False)
    angles = np.column_stack((np.repeat(np.arccos(z), n_phi), np.tile(phi, n_z)))
    return spherical_to_cartesian(angles), np.repeat(w, n_phi) * (TAU / n_phi)
