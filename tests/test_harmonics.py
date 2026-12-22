"""Independent references for all nine signs, normalizations and mode labels."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.data import (
    HARMONIC_ORDER,
    angular_grid,
    harmonic_combination,
    real_harmonic,
    real_harmonics,
    sample_sphere,
    spherical_to_cartesian,
)


def test_axes_and_poles():
    a, b, c, d = np.sqrt([1, 3, 5, 15]) / np.sqrt(4 * np.pi)
    expected = [
        [a, 0, 0, b, 0, 0, -c / 2, 0, d / 2],
        [a, b, 0, 0, 0, 0, -c / 2, 0, -d / 2],
        [a, 0, b, 0, 0, 0, c, 0, 0],
        [a, 0, -b, 0, 0, 0, c, 0, 0],
    ]
    assert_allclose(real_harmonics([*np.eye(3), [0, 0, -1]]), expected, atol=1e-14)


def test_known_mixed_direction_and_order():
    p = np.array([2, -3, 6]) / 7
    a, b, c, d = np.sqrt([1, 3, 5, 15]) / np.sqrt(4 * np.pi)
    expected = [
        a,
        -3 * b / 7,
        6 * b / 7,
        2 * b / 7,
        -6 * d / 49,
        -18 * d / 49,
        59 * c / 98,
        12 * d / 49,
        -5 * d / 98,
    ]
    assert HARMONIC_ORDER == (
        (0, 0),
        (1, -1),
        (1, 0),
        (1, 1),
        (2, -2),
        (2, -1),
        (2, 0),
        (2, 1),
        (2, 2),
    )
    for i, (degree, order) in enumerate(HARMONIC_ORDER):
        assert_allclose(real_harmonic(p, degree, order), expected[i], atol=1e-14)
    assert_allclose(real_harmonics(p), expected, atol=1e-14)


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_grid_equality_and_parity(degree):
    grid = angular_grid(10, 13)
    xyz = spherical_to_cartesian(grid)
    a = real_harmonics(grid, degree, coordinates="spherical")
    assert a.shape == (10, 13, (degree + 1) ** 2)
    assert_allclose(a, real_harmonics(xyz, degree), atol=1e-14)
    p = sample_sphere(61)
    signs = [(-1) ** d for d, _ in HARMONIC_ORDER[: (degree + 1) ** 2]]
    assert_allclose(real_harmonics(-p, degree), real_harmonics(p, degree) * signs)
    c = np.arange(len(signs))
    original = c.copy()
    assert_allclose(
        harmonic_combination(grid, c, coordinates="spherical"), a @ c, atol=1e-14
    )
    assert_array_equal(original, c)


@pytest.mark.parametrize(
    "degree,order",
    [
        (1, 2),
        (2, -3),
        (0, 1),
        (3, 0),
        (-1, 0),
        (True, 0),
        (1, False),
        (1.0, 1),
        (2, 0.5),
    ],
)
def test_invalid_mode(degree, order):
    with pytest.raises((ValueError, TypeError)):
        real_harmonic([0, 1, 0], degree, order)


@pytest.mark.parametrize(
    "coefficients", [[], [1, 2], np.zeros(5), np.eye(3), [np.nan], [1j]]
)
def test_invalid_expansion(coefficients):
    with pytest.raises((ValueError, TypeError)):
        harmonic_combination([1, 0, 0], coefficients)


def test_explicit_coordinate_requirements():
    with pytest.raises(ValueError):
        real_harmonics([0, 0, 2])
    with pytest.raises(ValueError):
        real_harmonics([0, 0, 1], coordinates="unknown")
