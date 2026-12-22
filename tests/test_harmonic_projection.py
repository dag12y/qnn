"""Compare surface integrals and fixed quantum readouts to closed forms."""

from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose

from qnn.analysis import harmonic_gram, project_harmonics
from qnn.data import (
    cartesian_to_spherical,
    harmonic_combination,
    real_harmonics,
    sample_sphere,
    sphere_quadrature,
)
from qnn.learning import QNNRegressor, RegressorConfig
from qnn.quantum import QuantumBackend, parallel_bloch_encode


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_orthonormality_and_zero_means(degree):
    p, w = sphere_quadrature(3, 5)
    gram = harmonic_gram(p, w, max_degree=degree)
    assert_allclose(gram, np.eye((degree + 1) ** 2), atol=3e-15, rtol=0)
    assert_allclose(w @ real_harmonics(p)[:, 1:] / (4 * np.pi), 0, atol=2e-16)


def test_recover_known_mixture_and_reconstruct_elsewhere():
    p, w = sphere_quadrature()
    x, y, z = p.T
    f = 2 - 3 * x + 4 * y * z - 0.5 * (3 * z**2 - 1)
    c = project_harmonics(p, f, w)
    expected = np.zeros(9)
    expected[[0, 3, 5, 6]] = [
        2 * np.sqrt(4 * np.pi),
        -3 * np.sqrt(4 * np.pi / 3),
        4 * np.sqrt(4 * np.pi / 15),
        -np.sqrt(4 * np.pi / 5),
    ]
    assert_allclose(c, expected, atol=1e-14, rtol=0)
    other = sample_sphere(30)
    x, y, z = other.T
    assert_allclose(
        harmonic_combination(other, c),
        2 - 3 * x + 4 * y * z - 0.5 * (3 * z**2 - 1),
        atol=1e-14,
    )
    # Pure degree three is invisible through degree two.
    cubic = (5 * p[:, 2] ** 3 - 3 * p[:, 2]) / 2
    assert np.linalg.norm(cubic) > 1
    assert_allclose(project_harmonics(p, cubic, w), 0, atol=1e-14)


def test_uniform_area_default_uses_integral_instead_of_mean():
    p = sample_sphere(100)
    assert_allclose(
        project_harmonics(p, np.ones(100), max_degree=0), [np.sqrt(4 * np.pi)]
    )


@pytest.mark.parametrize(
    "bad",
    [
        np.ones(15),
        np.ones(14),
        np.ones((15, 1)),
        [np.nan] * 15,
        [-1, 4 * np.pi + 1] + [0] * 13,
    ],
)
def test_weight_validation(bad):
    p, _ = sphere_quadrature(3, 5)
    with pytest.raises(ValueError):
        harmonic_gram(p, bad)


@pytest.mark.parametrize("f", [np.ones((15, 1)), np.zeros(13), [0] * 14 + [np.inf]])
def test_value_validation(f):
    p, w = sphere_quadrature(3, 5)
    with pytest.raises(ValueError):
        project_harmonics(p, f, w)


def test_fixed_single_copy_projection_has_unit_linear_vector():
    p, w = sphere_quadrature(4, 8)
    cfg = RegressorConfig(1, 2, ("RX", "RY", "RZ"), encoding="bloch", observable="Y")
    model = QNNRegressor(
        cfg, np.array([0.3, -0.5, 0.9, 1.2, -1.0, 0.4]).reshape(cfg.parameter_shape)
    )
    measured = model.predict(cartesian_to_spherical(p))
    c = project_harmonics(p, measured, w)
    assert_allclose(c[[0, 4, 5, 6, 7, 8]], 0, atol=1e-14)
    direction = c[[3, 1, 2]] * np.sqrt(3 / (4 * np.pi))
    assert_allclose(np.linalg.norm(direction), 1, atol=1e-14)
    other = sample_sphere(9)
    assert_allclose(
        model.predict(cartesian_to_spherical(other)), other @ direction, atol=1e-14
    )


@pytest.mark.parametrize("wire", [0, 1])
def test_two_copy_control_and_target_spectra(wire):
    p, w = sphere_quadrature(4, 8)
    cfg = RegressorConfig(2, encoding="bloch", wire=wire)
    model = QNNRegressor(cfg, np.zeros(cfg.parameter_shape))
    f = model.predict(cartesian_to_spherical(p))
    expected = np.zeros(9)
    if wire == 0:
        expected[2] = np.sqrt(4 * np.pi / 3)
    else:
        # z² = 1/3 + (2/3) P₂(z)
        expected[0] = np.sqrt(4 * np.pi) / 3
        expected[6] = 2 * np.sqrt(4 * np.pi / 5) / 3
    assert_allclose(project_harmonics(p, f, w), expected, atol=1e-14, rtol=0)


def test_reference_products_reproduce_both_quadratics():
    p, w = sphere_quadrature(4, 8)
    backend = QuantumBackend(2)

    def correlation(axis):
        return np.array(
            [
                backend.pauli_product(
                    partial(
                        parallel_bloch_encode, row, [0, 1], coordinates="cartesian"
                    ),
                    [(axis, 0), (axis, 1)],
                )
                for row in p
            ]
        )

    non_zonal = correlation("X") - correlation("Y")
    zonal = (3 * correlation("Z") - 1) / 2
    x, y, z = p.T
    assert_allclose(non_zonal, x * x - y * y, atol=1e-14)
    assert_allclose(zonal, (3 * z * z - 1) / 2, atol=1e-14)
    for f, index, scale in [
        (non_zonal, 8, np.sqrt(16 * np.pi / 15)),
        (zonal, 6, np.sqrt(4 * np.pi / 5)),
    ]:
        assert_allclose(
            project_harmonics(p, f, w), np.eye(9)[index] * scale, atol=1e-14
        )
