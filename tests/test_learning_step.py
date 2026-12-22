"""Compare the complete chain rule to analytical and numerical derivatives."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.differentiation import finite_difference
from qnn.learning import (
    Adam,
    GradientDescent,
    Momentum,
    binary_cross_entropy,
    binary_cross_entropy_with_logits,
    expectation_to_probability,
    identity,
    learning_step,
    mae,
    mse,
    sigmoid,
    tanh,
)
from qnn.quantum import VariationalCircuit, angle_encode

Z = [("Z", 0)]
METHODS = ["parameter_shift", "finite_difference"]


@pytest.mark.parametrize("method", METHODS)
def test_ry_with_fixed_feature(method) -> None:
    model = VariationalCircuit(1, rotations=["RY"], encoder=angle_encode)
    features = np.array([0.2])
    params = np.array([[[0.6]]])
    target = np.array([-0.5])
    params.flags.writeable = features.flags.writeable = target.flags.writeable = False
    opt = GradientDescent(0.2)
    result = learning_step(
        model, params, Z, target, opt, features=features, method=method
    )
    prediction = np.cos(0.8)
    expected = -2 * (prediction + 0.5) * np.sin(0.8)
    assert_allclose(result.prediction, [prediction], atol=1e-12, rtol=0)
    assert result.loss == pytest.approx((prediction + 0.5) ** 2)
    assert_allclose(result.gradient, [[[expected]]], atol=1e-9, rtol=0)
    assert_allclose(result.applied_gradient, result.gradient, atol=1e-12)
    assert result.gradient_norm == pytest.approx(abs(expected))
    assert_allclose(
        result.updated_parameters, params - 0.2 * expected, atol=1e-9, rtol=0
    )
    assert result.update_norm == pytest.approx(0.2 * abs(expected))
    assert result.evaluations == 3
    assert opt.steps == 1
    assert_array_equal(params, [[[0.6]]])
    assert_array_equal(features, [0.2])
    assert_array_equal(target, [-0.5])


@pytest.mark.parametrize("method", METHODS)
def test_probability_bce_has_correct_sign(method) -> None:
    # p=sin²(theta/2), L=-log(p), dL/dtheta=-cot(theta/2).
    model = VariationalCircuit(1, rotations=["RY"])
    params = np.array([[[np.pi / 3]]])
    result = learning_step(
        model,
        params,
        Z,
        [1],
        GradientDescent(0.1),
        loss=binary_cross_entropy,
        activation="probability",
        method=method,
    )
    assert result.loss == pytest.approx(np.log(4))
    assert_allclose(result.prediction, [0.25], atol=1e-14, rtol=0)
    assert_allclose(result.gradient, [[[-np.sqrt(3)]]], atol=1e-9, rtol=0)
    assert result.updated_parameters.item() > params.item()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    ("name", "transform", "loss"),
    [
        ("identity", identity, mse),
        ("identity", identity, binary_cross_entropy_with_logits),
        ("sigmoid", sigmoid, binary_cross_entropy),
        ("probability", expectation_to_probability, binary_cross_entropy),
        ("tanh", tanh, mae),
    ],
)
def test_composite_loss_against_m4(method, name, transform, loss, monkeypatch) -> None:
    model = VariationalCircuit(2, 2, rotations=("RX", "RY"), encoder=angle_encode)
    data = np.array([0.25, -0.7])
    params = np.linspace(-0.8, 0.9, 8).reshape(model.parameter_shape)
    obs = [("Z", 1), ("X", 0), ("Y", 1)]
    target = np.array([1.0, 0.0, 1.0])
    calls = 0
    measure = model.backend.expectations

    def count(circuit, observables):
        nonlocal calls
        calls += 1
        return measure(circuit, observables)

    monkeypatch.setattr(model.backend, "expectations", count)
    result = learning_step(
        model,
        params,
        obs,
        target,
        Adam(),
        features=data,
        loss=loss,
        activation=name,
        method=method,
    )
    assert calls == result.evaluations == 17

    def objective(x):
        outputs = model.expectations(x, obs, data)
        return loss(transform(outputs), target).value

    reference = finite_difference(objective, params, step=2e-6)
    assert calls == 17 + reference.evaluations
    assert result.gradient.shape == model.parameter_shape
    assert_allclose(result.gradient, reference.gradient, atol=1e-8, rtol=0)
    assert_array_equal(data, [0.25, -0.7])
    assert_array_equal(params, np.linspace(-0.8, 0.9, 8).reshape(model.parameter_shape))


def test_clipping_changes_only_optimizer_input() -> None:
    model = VariationalCircuit(1, rotations=["RY"])
    params = np.array([[[np.pi / 2]]])
    result = learning_step(model, params, Z, [1.0], Momentum(0.1), max_grad_norm=0.25)
    # At π/2 the residual and the derivative of cos are both -1.
    assert_allclose(result.gradient, [[[2]]], atol=1e-12)
    assert result.gradient_norm == pytest.approx(2)
    assert_allclose(result.applied_gradient, [[[0.25]]], atol=1e-12)
    assert result.update_norm == pytest.approx(0.025)
    assert_allclose(result.updated_parameters, params - 0.025, atol=1e-12)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    ("loss", "activation", "target"),
    [(mse, "identity", -0.5), (binary_cross_entropy, "probability", 1.0)],
)
def test_deterministic_single_sample_improvement(
    method, loss, activation, target
) -> None:
    model = VariationalCircuit(1, rotations=["RY"], encoder=angle_encode)
    opt = GradientDescent(0.2)
    params = np.array([[[0.6]]])
    losses = []
    for _ in range(12):
        result = learning_step(
            model,
            params,
            Z,
            [target],
            opt,
            features=[0.2],
            loss=loss,
            activation=activation,
            method=method,
        )
        losses.append(result.loss)
        params = result.updated_parameters
    assert np.all(np.diff(losses) < 0)
    assert losses[-1] < 0.1 * losses[0]


@pytest.mark.parametrize(
    "options",
    [
        {"method": "unknown"},
        {"activation": "softmax"},
        {"max_grad_norm": 0},
        {"max_grad_norm": np.inf},
        {"method": "finite_difference", "finite_difference_step": 0},
    ],
)
def test_invalid_configuration_leaves_optimizer_untouched(options) -> None:
    opt = Adam()
    model = VariationalCircuit(1, rotations=["RY"])
    with pytest.raises(ValueError):
        learning_step(model, [[[0.5]]], Z, [1], opt, **options)
    assert opt.steps == 0
    assert opt.first_moment is None


def test_invalid_loss_and_target_rejected_before_step() -> None:
    model = VariationalCircuit(1, rotations=["RY"])
    opt = Momentum(0.1)
    for loss in (lambda p, y: (1.0, np.ones(2)), lambda p, y: (np.nan, np.ones(1))):
        with pytest.raises(ValueError):
            learning_step(model, [[[0.4]]], Z, [1], opt, loss=loss)
    with pytest.raises(ValueError, match="shapes"):
        learning_step(model, [[[0.4]]], Z, [0, 1], opt)
    assert opt.steps == 0
