"""Geometry and surface moments, independent of the quantum backend."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.data import (
    angular_grid,
    cartesian_to_spherical,
    sample_sphere,
    sphere_quadrature,
    spherical_to_cartesian,
)


@pytest.mark.parametrize(
    "angles, xyz",
    [
        ([0, 1.8], [0, 0, 1]),
        ([np.pi, 3.7], [0, 0, -1]),
        ([np.pi / 2, 0], [1, 0, 0]),
        ([np.pi / 2, np.pi / 2], [0, 1, 0]),
        ([np.pi / 2, np.pi], [-1, 0, 0]),
        ([np.pi / 2, -np.pi / 2], [0, -1, 0]),
        ([np.pi / 4, 4 * np.pi], [2**-0.5, 0, 2**-0.5]),
    ],
)
def test_known_directions(angles, xyz):
    assert_allclose(spherical_to_cartesian(angles), xyz, atol=1e-14)
    expected = [angles[0], 0 if abs(xyz[2]) == 1 else angles[1] % (2 * np.pi)]
    assert_allclose(cartesian_to_spherical(xyz), expected, atol=1e-14)


def test_round_trip_shapes_periodicity_and_input_preservation():
    grid = angular_grid(9, 11)
    assert grid.shape == (9, 11, 2)
    original = grid.copy()
    xyz = spherical_to_cartesian(grid)
    before = xyz.copy()
    angles = cartesian_to_spherical(xyz)
    assert_allclose(angles[1:-1], grid[1:-1], atol=1e-14)
    assert_array_equal(angles[[0, -1], :, 1], 0)
    assert_allclose(spherical_to_cartesian(grid + [0, 10 * np.pi]), xyz, atol=1e-14)
    assert_allclose(spherical_to_cartesian(angles), xyz, atol=1e-14)
    assert_array_equal(grid, original)
    assert_array_equal(xyz, before)


def test_explicit_normalization_and_near_pole_roundoff():
    xyz = np.array([[1e308, 1e308, 0], [1e-310, 1e-310, 0]])
    angles = cartesian_to_spherical(xyz, normalize=True)
    assert_allclose(angles, [[np.pi / 2, np.pi / 4]] * 2, atol=1e-14)
    assert_allclose(cartesian_to_spherical([0, 0, 1 + 2e-15]), [0, 0], atol=1e-14)
    polar = cartesian_to_spherical([1e-10, -1e-27, 1])
    assert 0 <= polar[1] < 2 * np.pi
    assert_allclose(polar[0], 1e-10, atol=1e-20)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        1,
        [0],
        [[1, 0, 0]],
        [-0.1, 1],
        [np.pi + 0.1, 0],
        [1, np.inf],
        [np.nan, 1],
        [1j, 2],
    ],
)
def test_invalid_angles(bad):
    with pytest.raises((ValueError, TypeError)):
        spherical_to_cartesian(bad)


@pytest.mark.parametrize(
    "bad", [[], [0, 1], [0, 0, 0], [1, 1, 1], [0, 0, np.nan], [1, 0, np.inf]]
)
def test_invalid_cartesian(bad):
    with pytest.raises(ValueError):
        cartesian_to_spherical(bad)
    with pytest.raises(ValueError):
        cartesian_to_spherical([0, 0, 0], normalize=True)


def test_uniform_area_reproducibility_and_moments():
    state = np.random.get_state()
    xyz = sample_sphere(40000, seed=81)
    assert_array_equal(xyz, sample_sphere(40000, seed=81))
    assert not np.array_equal(xyz, sample_sphere(40000, seed=82))
    assert_array_equal(state[1], np.random.get_state()[1])
    assert state[2:] == np.random.get_state()[2:]
    assert_allclose(np.linalg.norm(xyz, axis=1), 1, rtol=0, atol=5e-16)
    assert_allclose(xyz.mean(axis=0), 0, atol=0.012)
    assert_allclose(xyz.T @ xyz / len(xyz), np.eye(3) / 3, atol=0.008)
    assert_allclose((xyz**4).mean(axis=0), 0.2, atol=0.008)
    phi = cartesian_to_spherical(xyz)[:, 1]
    # Equal solid angles have equal probability, including the polar bands.
    counts = np.histogram2d(
        xyz[:, 2], phi, bins=(4, 5), range=[[-1, 1], [0, 2 * np.pi]]
    )[0]
    assert_allclose(counts / len(xyz), 1 / 20, atol=0.004)


def test_quadrature_surface_integrals():
    points, w = sphere_quadrature(3, 5)
    assert points.shape == (15, 3) and w.shape == (15,)
    assert_allclose(w.sum(), 4 * np.pi)
    assert_allclose(w @ (points**4), np.full(3, 4 * np.pi / 5))
    assert_allclose(w @ (points[:, 0] * points[:, 1]) ** 2, 4 * np.pi / 15)


@pytest.mark.parametrize("bad", [0, -1, True, 1.2])
def test_invalid_sampling_sizes(bad):
    for function in (sample_sphere, angular_grid, sphere_quadrature):
        with pytest.raises(ValueError):
            function(bad)
