"""Independent checks of moments, attainable optima and restriction assumptions."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from qnn.analysis.expressivity import (
    direction_angles,
    optimal_directions,
    quadratic_mse,
    single_copy_mse,
)
from qnn.data import degree_two_matrix, real_harmonics, sample_sphere, sphere_quadrature
from qnn.experiments.expressivity_study import optimal_controls


def test_all_second_and_fourth_moments():
    r, w = sphere_quadrature(5, 12)
    w = w / (4 * np.pi)
    identity = np.eye(3)
    second = r.T @ (w[:, None] * r)
    fourth = np.einsum("n,ni,nj,nk,nl->ijkl", w, r, r, r, r)
    pairing = np.einsum("ij,kl->ijkl", identity, identity)
    assert_allclose(second, identity / 3, atol=1e-14)
    assert_allclose(
        fourth,
        (pairing + pairing.swapaxes(1, 2) + pairing.swapaxes(1, 3)) / 15,
        atol=1e-14,
    )


@pytest.mark.parametrize(
    "d",
    [
        np.eye(3),
        np.zeros((3, 3)),
        np.diag([1.0, -1, 0]),
        np.array([[2, 0.7, -0.1], [0.7, -3, 4], [-0.1, 4, 1.0]]),
    ],
)
def test_general_quadratic_error(d):
    r, w = sphere_quadrature(6, 10)
    v = np.sum((r @ d) * r, axis=1)
    assert_allclose(quadratic_mse(d), w @ v**2 / (4 * np.pi), rtol=1e-13)


@pytest.mark.parametrize("c", list(np.eye(5)) + [[0.6, -0.4, 0.7, 0.5, -0.3]])
def test_cartesian_matrix_matches_basis(c):
    q = degree_two_matrix(c)
    r = sample_sphere(27)
    assert_allclose(q, q.T)
    assert_allclose(q.trace(), 0, atol=1e-14)
    assert_allclose(
        np.sum((r @ q) * r, axis=1), real_harmonics(r)[:, 4:] @ c, atol=1e-14
    )


@pytest.mark.parametrize(
    "diag,t,loss",
    [
        ([-0.5, -0.5, 1], 0.25, 7 / 120),
        ([1, -1, 0], 0, 1 / 15),
        ([0.5, -0.5, 0], 0, 0),
        ([0, 0, 0], 0, 1 / 15),
        ([-3, -3, 6], 1, 87 / 15),
        ([3, 3, -6], -1, 87 / 15),
    ],
)
def test_minimum_and_spectrum(diag, t, loss):
    q = np.diag(diag)
    a, b, error = optimal_directions(q)
    s = (np.outer(a, b) + np.outer(b, a)) / 2
    assert_allclose([a @ a, b @ b, a @ b], [1, 1, t], atol=1e-14)
    assert_allclose(np.linalg.eigvalsh(s), [(t - 1) / 2, 0, (t + 1) / 2], atol=1e-14)
    assert_allclose(error, loss, atol=1e-14)


def test_independent_aligned_search_and_unaligned_candidates():
    q = degree_two_matrix([0.6, -0.4, 0.7, 0.5, -0.3])
    a, b, floor = optimal_directions(q)
    # Search a grid of angles without differentiating the closed-form MSE.
    r, w = sphere_quadrature(7, 12)
    truth = np.sum((r @ q) * r, axis=1)
    _, axes = np.linalg.eigh(q)
    u = np.linspace(0, np.pi / 2, 2001)
    pred = np.outer(np.cos(u) ** 2, (r @ axes[:, 2]) ** 2) - np.outer(
        np.sin(u) ** 2, (r @ axes[:, 0]) ** 2
    )
    grid = ((pred - truth) ** 2 @ w) / (4 * np.pi)
    assert floor <= min(grid) + 1e-14 < floor + 1e-6
    directions = sample_sphere(200, seed=77)
    random = (directions[:100] @ r.T) * (directions[100:] @ r.T)
    assert np.all((random - truth) ** 2 @ w / (4 * np.pi) > floor)
    assert_allclose(
        w @ ((r @ a) * (r @ b) - truth) ** 2 / (4 * np.pi), floor, atol=1e-14
    )


def test_optimal_gate_predictions_and_logical_cost():
    controls, cost = optimal_controls(*sphere_quadrature(5, 12))
    assert cost == dict(logical=180, batches=3, observables=180)
    for t, loss in zip(
        ("zonal", "non_zonal", "combination"),
        (8 / 15, 0.6, 1 / 3 + 1.35 / (4 * np.pi)),
        strict=True,
    ):
        entry = controls[t]
        assert_allclose(entry["single"], loss)
        assert_allclose(entry["double_grid"], entry["double"], atol=1e-14)
        assert entry["max_error"] < 2e-14


@pytest.mark.parametrize(
    "bad", [np.ones(3), np.ones((2, 2)), np.tri(3), np.full((3, 3), np.nan)]
)
def test_invalid_forms(bad):
    with pytest.raises(ValueError):
        single_copy_mse(bad)


def test_domain_restrictions():
    with pytest.raises(ValueError):
        optimal_directions(np.eye(3))
    with pytest.raises(ValueError):
        direction_angles([1, 1, 0])
    with pytest.raises(ValueError):
        degree_two_matrix(np.zeros(9))
