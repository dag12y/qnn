"""Analytical quantum derivatives for independent Pauli rotations."""

from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.differentiation import finite_difference, parameter_shift
from qnn.quantum import (
    VariationalCircuit,
    VariationalLayer,
    amplitude_encode,
    angle_encode,
    basis_encode,
)


@pytest.mark.parametrize("angle", [0.0, 1e-12, -0.73, np.pi / 2, np.pi, 4.7])
def test_ry_z_derivative(angle: float) -> None:
    model = VariationalCircuit(1, rotations=("RY",))
    result = parameter_shift(model, [[[angle]]], [("Z", 0)])
    assert result.jacobian.shape == (1, 1)
    assert result.gradient.shape == (1, 1, 1)
    assert result.evaluations == 2
    assert_allclose(result.gradient, -np.sin(angle), atol=1e-14, rtol=0)


def test_rx_and_duplicate_observables() -> None:
    angle = 0.73
    model = VariationalCircuit(1, rotations=("RX",))
    obs = [("Y", 0), ("Z", 0), ("Y", 0), ("X", 0)]
    result = parameter_shift(model, [[[angle]]], obs)
    expected = [-np.cos(angle), -np.sin(angle), -np.cos(angle), 0.0]
    assert_allclose(result.jacobian[:, 0], expected, atol=1e-12, rtol=0)
    assert result.evaluations == 2


def test_rz_on_superposition() -> None:
    angle = -0.21
    model = VariationalCircuit(1, rotations=("RZ",), encoder=angle_encode)
    result = parameter_shift(
        model, [[[angle]]], [("X", 0), ("Y", 0), ("Z", 0)], [np.pi / 2]
    )
    expected = [-np.sin(angle), np.cos(angle), 0.0]
    assert_allclose(result.jacobian[:, 0], expected, atol=1e-12, rtol=0)


def test_ry_cnot_jacobian_against_closed_form() -> None:
    # In order, outputs are cos(a)cos(b), sin(a)sin(b), cos(a), sin(b).
    a, b = np.pi / 3, np.pi / 4
    model = VariationalCircuit(2, rotations=("RY",))
    obs = [("Z", 1), ("X", 0), ("Z", 0), ("X", 1)]
    result = parameter_shift(model, [[[a], [b]]], obs)
    expected = [
        [-np.sin(a) * np.cos(b), -np.cos(a) * np.sin(b)],
        [np.cos(a) * np.sin(b), np.sin(a) * np.cos(b)],
        [-np.sin(a), 0],
        [0, np.cos(b)],
    ]
    assert result.jacobian.shape == (4, 2)
    assert result.as_tensor().shape == (4, 1, 2, 1)
    assert_allclose(result.jacobian, expected, atol=1e-12, rtol=0)
    assert result.evaluations == 4


def test_repeated_axes_each_use_an_independent_coordinate() -> None:
    model = VariationalCircuit(1, 2, rotations=("RY", "RY"))
    params = np.array([[[0.1, -0.3]], [[0.7, 0.1]]])
    result = parameter_shift(model, params, [("Z", 0)])
    assert result.evaluations == 8
    assert_allclose(
        result.gradient, np.full_like(params, -np.sin(0.6)), atol=1e-12, rtol=0
    )


def test_exact_perturbations_and_counts(monkeypatch) -> None:
    model = VariationalCircuit(
        3, 2, wires=[2, 0], rotations=("RY", "RX"), encoder=angle_encode
    )
    params = np.arange(8).reshape(2, 2, 2) / 10
    features = np.array([0.15, -0.2])
    params.flags.writeable = False
    features.flags.writeable = False
    calls = []
    build = model.build

    def record(parameters, data):
        calls.append((parameters.copy(), data.copy()))
        return build(parameters, data)

    monkeypatch.setattr(model, "build", record)
    result = parameter_shift(model, params, [("Z", 0), ("X", 2)], features)
    assert result.evaluations == len(calls) == 16
    for column, unit in enumerate(np.eye(8)):
        for offset, direction in enumerate((1, -1)):
            angles, data = calls[2 * column + offset]
            expected = params.ravel() + direction * np.pi / 2 * unit
            assert_allclose(angles.ravel(), expected, atol=1e-14, rtol=0)
            assert_array_equal(data, [0.15, -0.2])
    assert_array_equal(params, np.arange(8).reshape(2, 2, 2) / 10)
    assert_array_equal(features, [0.15, -0.2])


@pytest.mark.parametrize(
    ("encoder", "features"),
    [
        (basis_encode, [1, 0]),
        (partial(angle_encode, scale=0.4), [0.2, 1.0]),
        (partial(amplitude_encode, pad=True), [1, -2j, 3]),
    ],
)
def test_fixed_encodings_and_deterministic_calls(encoder, features) -> None:
    model = VariationalCircuit(2, encoder=encoder, entangling_gate="CZ")
    params = np.linspace(-0.6, 0.4, 6).reshape(model.parameter_shape)
    data = np.array(features)
    obs = [("Z", 1), ("Y", 0)]
    shift = parameter_shift(model, params, obs, data)
    again = parameter_shift(model, params, obs, data)
    numerical = finite_difference(lambda p: model.expectations(p, obs, data), params)
    assert_allclose(shift.jacobian, again.jacobian, atol=1e-14, rtol=0)
    assert_allclose(shift.jacobian, numerical.jacobian, atol=1e-9, rtol=0)
    assert_array_equal(data, features)


@pytest.mark.parametrize("shape", [(6,), (2, 3), (1, 3, 2), (2, 2, 3)])
def test_incorrect_parameter_shape(shape) -> None:
    with pytest.raises(ValueError, match="shape"):
        parameter_shift(VariationalCircuit(2), np.zeros(shape), [("Z", 0)])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_data(value) -> None:
    model = VariationalCircuit(1, rotations=["RY"], encoder=angle_encode)
    with pytest.raises(ValueError, match="finite"):
        parameter_shift(model, [[[value]]], [("Z", 0)], [0])
    with pytest.raises(ValueError, match="finite"):
        parameter_shift(model, [[[0]]], [("Z", 0)], [value])


def test_reject_general_callable_and_custom_parameterizations() -> None:
    class SharedAngle(VariationalCircuit):
        def build(self, parameters, features=None):
            return super().build(
                np.full(self.parameter_shape, parameters.flat[0]), features
            )

    class CustomLayer(VariationalLayer):
        def _queue(self, angles):
            super()._queue(2 * angles)

    changed = VariationalCircuit(1)
    changed.layer = CustomLayer([0])
    for unsupported in (np.sin, SharedAngle(1), changed):
        with pytest.raises(TypeError, match="standard M3"):
            parameter_shift(unsupported, np.zeros((1, 1, 3)), [("Z", 0)])


def test_reject_unrecognized_gate() -> None:
    model = VariationalCircuit(1)
    model.layer.rotations = ("U3",)
    with pytest.raises(ValueError, match="independent"):
        parameter_shift(model, [[[0.2]]], [("Z", 0)])
