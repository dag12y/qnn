"""Independent checks for broadcast measurements, affine outputs and the batch VJP."""

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.data import cartesian_to_spherical, sample_sphere
from qnn.differentiation import finite_difference
from qnn.experiments.spherical_learning import make_model
from qnn.learning import (
    Adam,
    GradientDescent,
    LinearReadoutRegressor,
    ReadoutConfig,
    Trainer,
    TrainingConfig,
    load_checkpoint,
    save_checkpoint,
)

X = np.array([[0.45, 1.7], [1.2, 2.8], [2.3, 0.1]])
Y = np.array([0.7, -0.33, 0.27])


def test_product_order_and_wire_direction():
    cfg = ReadoutConfig(products=("XZ", "ZX", "YY"), rotations=("RY",))
    model = LinearReadoutRegressor(cfg, [np.pi / 2, 0, 2, -3, 4, 1.3])
    # Ry(pi/2) on the first wire sends (x,y,z) to (z,y,-x).
    theta, phi = X.T
    x, y, z = np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)
    outputs = model.circuit.batch_expectations(
        model.quantum_parameters, model.products, X
    )
    assert_allclose(outputs, np.column_stack([z * z, -x * x, y * y]), atol=1e-14)
    expected = 2 * z * z + 3 * x * x + 4 * y * y + 1.3
    assert_allclose(model.predict(X), expected)
    assert_allclose(model.forward(X[1]), expected[1])
    assert model.forward(X[0]) > 1


@pytest.mark.parametrize("name", ["single", "double", "angle", "joint", "fixed"])
def test_batch_matches_original_gate_path_and_counts(name):
    model = make_model(name, ("RX", "RY", "RZ"), 19)
    if name == "joint":
        params = model.parameters
        params[6:] = np.linspace(-0.5, 0.7, 10)
        model.parameters = params
    backend = model.circuit.backend
    pred = model.predict(X)
    assert backend.measurement_batches == 1
    assert backend.logical_evaluations == len(X)
    assert backend.observable_evaluations == len(X) * len(model.products)
    if name == "joint":
        for row, actual in zip(X, pred, strict=True):
            circuit = model.circuit.build(model.quantum_parameters, row)
            vals = [backend.pauli_product(circuit, p) for p in model.products]
            assert_allclose(actual, model.weights @ vals + model.bias, atol=1e-14)
    else:
        assert_allclose(pred, [model.forward(x) for x in X], atol=1e-14)


@pytest.mark.parametrize("method", ["parameter_shift", "finite_difference"])
@pytest.mark.parametrize("loss", ["mse", "mae"])
def test_combined_loss_gradient_and_single_update(method, loss):
    config = ReadoutConfig(rotations=("RX", "RY", "RZ"))
    initial = np.linspace(-0.62, 0.81, 16)
    model = LinearReadoutRegressor(config, initial)

    def objective(params):
        err = LinearReadoutRegressor(config, params).predict(X) - Y
        return np.mean(err**2 if loss == "mse" else abs(err))

    expected = finite_difference(objective, initial, step=2e-6).gradient
    assert np.linalg.norm(expected[:6]) > 0.01
    opt = GradientDescent(0.07)
    batch = Trainer(model, opt, TrainingConfig(loss=loss, method=method)).train_batch(
        X, Y
    )
    assert batch.evaluations == 3 * 13 and opt.steps == 1
    assert_allclose(batch.loss, objective(initial))
    assert_allclose(batch.gradient, expected, rtol=0, atol=1e-9)
    assert_allclose(model.parameters, initial - 0.07 * expected, atol=1e-10)
    assert_array_equal(initial, np.linspace(-0.62, 0.81, 16))


@pytest.mark.parametrize("name", ["single", "double", "angle", "joint", "fixed"])
def test_minibatch_is_mean_at_frozen_snapshot(name):
    model = make_model(name, ("RX", "RY"), 27)
    params = model.parameters
    if name == "joint":
        params[-10:] = 0.1
    trainer = Trainer(model, GradientDescent(0.1))
    gradients = []
    for x, y in zip(X, Y, strict=True):
        model.parameters = params
        gradients.append(trainer.train_batch(x[None], [y]).gradient)
    model.parameters = params
    batch = trainer.train_batch(X, Y)
    assert_allclose(batch.gradient, np.mean(gradients, axis=0), atol=1e-14)
    assert trainer.optimizer.steps == 4


def test_fixed_features_fit_exact_quadratic_in_one_controlled_update():
    # On the three axes V contains the identity in its first three columns.
    # The residuals sum to zero, so b stays zero and the diagonal learns (1,-1,0).
    model = make_model("fixed", ("RY",), 17)
    trainer = Trainer(model, GradientDescent(1.5))
    batch = trainer.train_batch(cartesian_to_spherical(np.eye(3)), [1, -1, 0])
    assert_allclose(batch.gradient, [-2 / 3, 2 / 3] + [0] * 8, atol=1e-14)
    assert batch.evaluations == 3 and model.quantum_parameters is None
    assert model.circuit.backend.measurement_batches == 1
    xyz = sample_sphere(31, seed=42)
    assert_allclose(
        model.predict(cartesian_to_spherical(xyz)),
        xyz[:, 0] ** 2 - xyz[:, 1] ** 2,
        atol=1e-14,
    )


@pytest.mark.parametrize("fixed", [True, False])
def test_checkpoint_state_and_next_update(tmp_path, fixed):
    cfg = ReadoutConfig(products=("ZY", "XZ", "XX"), fixed=fixed)
    model = LinearReadoutRegressor(cfg, np.full(cfg.parameter_shape, 0.1))
    trainer = Trainer(model, Adam(0.02))
    trainer.train_batch(X, Y)
    path = tmp_path / "checkpoint.npz"
    save_checkpoint(path, trainer)
    loaded = load_checkpoint(path).trainer
    assert loaded.model.config == cfg
    assert_array_equal(loaded.model.predict(X), model.predict(X))
    for t in [trainer, loaded]:
        t.train_batch(X, Y)
        assert t.optimizer.steps == 2
    assert_array_equal(loaded.model.parameters, model.parameters)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    info = json.loads(arrays["metadata"].item())
    info["architecture"]["fixed"] = not fixed
    arrays["metadata"] = json.dumps(info)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="parameters"):
        load_checkpoint(path)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"products": ()},
        {"products": ("XX", "XX")},
        {"products": ("ZI",)},
        {"products": "XX"},
        {"fixed": 1},
        {"encoding": "angle"},
        {"num_qubits": 3},
        {"entanglement": "linear"},
    ],
)
def test_invalid_architecture(kwargs):
    with pytest.raises(ValueError):
        ReadoutConfig(**kwargs)


@pytest.mark.parametrize("bad", [[0.0], [np.nan] * 12, np.ones((1, 12)), [np.inf] * 12])
def test_strict_parameter_validation(bad):
    with pytest.raises(ValueError):
        LinearReadoutRegressor(ReadoutConfig(), bad)


@pytest.mark.parametrize(
    "values", [np.ones(9), np.ones((3, 8)), np.full((1, 9), np.nan)]
)
def test_invalid_feature_matrix(values):
    with pytest.raises(ValueError):
        make_model("joint", ("RY",), 0).readout(values)
