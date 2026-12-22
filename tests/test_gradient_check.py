"""Numerical agreement, near-zero handling and deliberate mismatches."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from qnn.differentiation import check_gradients
from qnn.quantum import VariationalCircuit, angle_encode, initialize_parameters


@pytest.mark.parametrize("pattern", ["none", "linear", "ring", "full"])
@pytest.mark.parametrize("gate", ["CNOT", "CZ"])
def test_multilayer_architectures(pattern, gate) -> None:
    model = VariationalCircuit(
        3,
        2,
        wires=[1, 2, 0],
        encoder=angle_encode,
        rotations=("RX", "RY", "RZ"),
        entanglement=pattern,
        entangling_gate=gate,
    )
    params = initialize_parameters(model.parameter_shape, "uniform", seed=27)
    report = check_gradients(
        model, params, [("X", 2), ("Y", 0), ("Z", 1)], [0.7, 0.1, -0.2]
    )
    assert report.passed
    assert report.mismatches == ()
    assert 0 <= report.mean_absolute_error <= report.max_absolute_error < 1e-8
    assert np.isfinite(report.max_relative_error)
    assert report.shift_evaluations == report.finite_difference_evaluations == 36


def test_real_backend_call_counts(monkeypatch) -> None:
    model = VariationalCircuit(2, rotations=("RY", "RX"))
    count = 0
    measure = model.backend.expectations

    def record(circuit, observables):
        nonlocal count
        count += 1
        return measure(circuit, observables)

    monkeypatch.setattr(model.backend, "expectations", record)
    report = check_gradients(
        model, np.zeros(model.parameter_shape), [("Z", 1), ("Z", 0)]
    )
    assert (
        count == report.shift_evaluations + report.finite_difference_evaluations == 16
    )


@pytest.mark.parametrize("theta", [0.0, 1e-14, -1e-11])
def test_zero_and_near_zero(theta) -> None:
    model = VariationalCircuit(1, rotations=("RY",))
    report = check_gradients(model, [[[theta]]], [("Z", 0)])
    assert report.passed
    assert np.isfinite(report.max_relative_error)
    assert report.max_absolute_error < 1e-9


def test_zero_tolerances_on_constant_output() -> None:
    model = VariationalCircuit(1, rotations=("RZ",))
    report = check_gradients(model, [[[0.0]]], [("X", 0)], atol=0, rtol=0)
    assert report.passed
    assert_allclose(report.max_relative_error, 0, atol=1e-14, rtol=0)


def test_deliberately_coarse_step_identifies_the_failing_entry() -> None:
    model = VariationalCircuit(2, rotations=["RY"], entanglement=None)
    params = [[[0.0], [np.pi / 2]]]
    outputs = [("Z", 0), ("Z", 1)]
    # At π/2 the central quotient is -sin(h)/h, while the derivative is -1.
    report = check_gradients(model, params, outputs, step=1.0, atol=1e-9, rtol=0)
    assert not report.passed
    assert report.mismatches == ((1, 0, 1, 0),)
    error = 1 - np.sin(1.0)
    assert_allclose(report.max_absolute_error, error, atol=1e-12, rtol=0)
    assert_allclose(report.mean_absolute_error, error / 4, atol=1e-12, rtol=0)
    assert_allclose(report.max_relative_error, error, atol=1e-12, rtol=0)
    assert check_gradients(model, params, outputs, step=1, atol=1e-12, rtol=0.2).passed


@pytest.mark.parametrize(
    "options",
    [{"atol": -1}, {"rtol": np.inf}, {"atol": np.nan}, {"rtol": -1}, {"step": 0}],
)
def test_invalid_options(options) -> None:
    with pytest.raises(ValueError):
        check_gradients(
            VariationalCircuit(1), np.zeros((1, 1, 3)), [("Z", 0)], **options
        )
