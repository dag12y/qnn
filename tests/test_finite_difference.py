"""Independent derivative formulas and finite-difference input contracts."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.differentiation import finite_difference


@pytest.mark.parametrize(
    ("function", "expected"),
    [
        (lambda x: 7.0, 0.0),
        (lambda x: 4 * x - 2, 4.0),
        (lambda x: 3 * x**2 - x, 6 * 0.7 - 1),
        (np.sin, np.cos(0.7)),
        (np.cos, -np.sin(0.7)),
    ],
)
def test_scalar_derivatives(function, expected) -> None:
    result = finite_difference(function, 0.7)
    assert result.evaluations == 2
    assert result.gradient.shape == ()
    assert result.jacobian.shape == (1, 1)
    assert_allclose(result.gradient, expected, atol=1e-9, rtol=0)


def test_scalar_function_of_multiple_parameters() -> None:
    def polynomial(x):
        a, b, c = x
        return a**2 * b + 3 * b * c - c**2

    result = finite_difference(polynomial, [2, -3, 4])
    assert_allclose(result.gradient, [-12, 16, -17], atol=1e-8, rtol=0)
    assert result.evaluations == 6


def test_vector_function_c_order_and_call_count() -> None:
    params = np.asfortranarray(np.arange(8.0).reshape(2, 2, 2))
    params.flags.writeable = False
    original = params.copy()
    calls = []

    def outputs(x):
        calls.append(x.copy())
        return [x.sum(), (x**2).sum(), x[1, 0, 1]]

    result = finite_difference(outputs, params)
    expected = np.array([np.ones(8), np.arange(8) * 2, np.eye(8)[5]])
    assert result.evaluations == len(calls) == 16
    assert result.jacobian.shape == (3, 8)
    assert_allclose(result.jacobian, expected, atol=1e-8, rtol=0)
    assert result.as_tensor().shape == (3, 2, 2, 2)
    assert_allclose(result.as_tensor()[1], 2 * params, atol=1e-8, rtol=0)
    assert_array_equal(params, original)
    with pytest.raises(ValueError, match="single output"):
        _ = result.gradient


def test_callback_may_reuse_output_or_mutate_workspace() -> None:
    buffer = np.zeros(1)
    original = np.array([2.0, 3.0])

    def evaluate(x):
        buffer[0] = x.prod()
        x.fill(0)
        return buffer

    result = finite_difference(evaluate, original)
    assert_allclose(result.gradient, [3, 2], atol=1e-9, rtol=0)
    assert_array_equal(original, [2, 3])


def test_second_order_error_for_cubic() -> None:
    # The central quotient of x³ is 3x² + h² exactly in real arithmetic.
    for step in (0.1, 0.05):
        result = finite_difference(lambda x: x**3, 1.0, step=step)
        assert_allclose(result.gradient, 3 + step**2, atol=1e-12, rtol=0)


@pytest.mark.parametrize("step", [0, -1, np.inf, -np.inf, np.nan])
def test_invalid_step(step) -> None:
    with pytest.raises(ValueError, match="step"):
        finite_difference(np.sin, [0.5], step=step)


@pytest.mark.parametrize("step", [True, 1j, "1", [0.1]])
def test_invalid_step_type(step) -> None:
    with pytest.raises(TypeError, match="step"):
        finite_difference(np.sin, [0.5], step=step)


def test_unrepresentable_step() -> None:
    with pytest.raises(ValueError, match="representable"):
        finite_difference(np.sin, 1.0, step=1e-30)


@pytest.mark.parametrize("parameters", [[], [[]], [np.nan], [np.inf], [-np.inf]])
def test_invalid_parameter_values(parameters) -> None:
    with pytest.raises(ValueError, match="parameters"):
        finite_difference(np.sin, parameters)


@pytest.mark.parametrize("parameters", [[True], ["1"], [1j]])
def test_invalid_parameter_type(parameters) -> None:
    with pytest.raises(TypeError, match="parameters"):
        finite_difference(np.sin, parameters)


@pytest.mark.parametrize("value", [[], [[1.0]], np.nan, [np.inf], [-np.inf, 0]])
def test_invalid_output_values(value) -> None:
    with pytest.raises(ValueError, match="output"):
        finite_difference(lambda x: value, [0])


@pytest.mark.parametrize("value", [None, "0", 1j, True])
def test_invalid_output_types(value) -> None:
    with pytest.raises(TypeError, match="output"):
        finite_difference(lambda x: value, [0])


@pytest.mark.parametrize("changed", [1.0, [1, 2]])
def test_changed_output_shape_across_columns(changed) -> None:
    def inconsistent(x):
        return [1.0] if x[1] == 0 else changed

    with pytest.raises(ValueError, match="inconsistent"):
        finite_difference(inconsistent, [0, 0])


def test_nonfinite_derivative_and_noncallable() -> None:
    with pytest.raises(ValueError, match="derivative"):
        finite_difference(lambda x: np.copysign(1e308, x), 0.0)
    with pytest.raises(TypeError, match="callable"):
        finite_difference(None, [0.0])
