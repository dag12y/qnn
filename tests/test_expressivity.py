"""Verify expressivity by independent predictions and measured feature ranks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from qnn.analysis.expressivity import fit_harmonics
from qnn.data import (
    cartesian_to_spherical,
    real_harmonics,
    sample_sphere,
    sphere_quadrature,
)
from qnn.experiments.expressivity_study import feature_span, measurement_controls
from qnn.experiments.spherical_learning import Settings, make_model
from qnn.learning import Adam, QNNRegressor, RegressorConfig, Trainer
from qnn.quantum import initialize_parameters


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_single_copy_linear_for_any_depth(depth):
    cfg = RegressorConfig(1, depth, encoding="bloch", rotations=Settings.rotations)
    model = QNNRegressor(
        cfg, initialize_parameters(cfg.parameter_shape, "uniform", seed=3)
    )
    a = model.predict(cartesian_to_spherical(np.eye(3)))
    r, w = sphere_quadrature()
    prediction = model.predict(cartesian_to_spherical(r))
    assert_allclose(a @ a, 1, atol=1e-14)
    assert_allclose(prediction, r @ a, atol=1e-14)
    assert_allclose(real_harmonics(r)[:, 4:].T @ (w * prediction), 0, atol=1e-14)


def test_copies_and_measurement_identity():
    xyz, w = sphere_quadrature(6, 12)
    results, cost = measurement_controls(xyz, w)
    assert cost == dict(batches=4, logical=288, observables=504)
    assert max(v["max_error"] for v in results.values()) < 1e-14
    for key in ("Z", "ZII", "control"):
        assert_allclose(results[key]["power"], [0, 4 * np.pi / 3, 0], atol=1e-14)
    for key in ("ZZ", "ZIZ", "target"):
        assert_allclose(
            results[key]["power"], [4 * np.pi / 9, 0, 16 * np.pi / 45], atol=1e-14
        )
    cubic = results["ZZZ"]
    assert_allclose(cubic["power"], [0, 12 * np.pi / 25, 0], atol=1e-14)
    assert_allclose(cubic["residual_energy"], 16 * np.pi / 175, atol=1e-14)
    assert cubic["legendre_error"] < 1e-14


def test_parity_and_legendre():
    r, w = sphere_quadrature()
    z = r[:, 2]
    p3 = (5 * z**3 - 3 * z) / 2
    assert_allclose(z**3, 0.6 * z + 0.4 * p3, atol=1e-14)
    assert_allclose(real_harmonics(r).T @ (w * p3), 0, atol=1e-14)
    assert_allclose(real_harmonics(-r)[:, 4:], real_harmonics(r)[:, 4:])
    assert_allclose((5 * (-z) ** 3 - 3 * (-z)) / 2, -p3)


@pytest.mark.parametrize("axis", ["fixed", "joint"])
def test_complete_span_and_singular_values(axis):
    xyz = sample_sphere(38)
    m = make_model(axis, Settings.rotations, 19)
    info = feature_span(m, xyz)
    assert info["rank"] == info["augmented_rank"] == 6
    assert info["max_error"] < 1e-13
    raw = (xyz[:, :, None] * xyz[:, None, :]).reshape(len(xyz), 9)
    assert_allclose(info["singular"], np.linalg.svd(raw, compute_uv=False), atol=1e-14)
    vals = m.circuit.batch_expectations(
        m.quantum_parameters, m.products, cartesian_to_spherical(xyz)
    )
    if axis == "fixed":
        assert_allclose(vals[:, 3:6], vals[:, 6:], atol=1e-14)
        assert_allclose(vals[:, :3].sum(axis=1), 1, atol=1e-14)
    y = real_harmonics(xyz)[:, 4:] @ [0.2, -0.31, 0.67, -0.59, 0.34]
    weights = np.linalg.lstsq(vals[:20], y[:20], rcond=None)[0]
    assert_allclose(vals[20:] @ weights, y[20:], atol=1e-14)


def test_zero_initialization_equal_gradients_keep_wires_symmetric():
    model = make_model("double", Settings.rotations, 2)
    model.parameters = np.zeros((1, 2, 3))
    r = sample_sphere(16)
    trainer = Trainer(model, Adam(0.05))
    for batch in np.split(r, 2):
        step = trainer.train_batch(
            cartesian_to_spherical(batch), (3 * batch[:, 2] ** 2 - 1) / 2
        )
        assert_allclose(step.gradient[0, 0], step.gradient[0, 1], atol=1e-14)
        assert_allclose(step.gradient[..., 2], 0, atol=1e-14)
        assert np.linalg.norm(step.gradient) > 0.001
        assert_allclose(
            model.parameters[0, 0, :2], model.parameters[0, 1, :2], atol=1e-12
        )


def test_insufficient_or_invalid_training_design():
    for targets in (np.ones(5), np.ones(6), np.ones((6, 1)), np.full(6, np.inf)):
        with pytest.raises(ValueError):
            fit_harmonics(np.tile([0, 0, 1], (6, 1)), targets)
