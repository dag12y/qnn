"""Test explicit chain products and nonlinear classical postprocessing."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from qnn.differentiation import (
    finite_difference,
    parameter_shift,
    vector_jacobian_product,
)
from qnn.quantum import VariationalCircuit


def test_vector_jacobian_product_restores_c_order() -> None:
    matrix = np.array([[1, 2, 3, 4], [0, -1, 2, 1]])
    result = vector_jacobian_product(matrix, [2, -3], (1, 2, 2))
    assert_allclose(result, [[[2, 7], [0, 5]]], atol=1e-12, rtol=0)


@pytest.mark.parametrize("upstream", [2.0, [2.0]])
def test_single_measurement(upstream) -> None:
    result = vector_jacobian_product([[1, -3]], upstream, (2, 1))
    assert_allclose(result, [[2], [-6]], atol=1e-12, rtol=0)


def test_nonlinear_scalar_expression_requires_chain_rule() -> None:
    # y = cos(theta). Squaring before applying the two shifts would give zero.
    model = VariationalCircuit(1, rotations=("RY",))
    theta = np.array([[[np.pi / 4]]])
    obs = [("Z", 0)]
    y = model.expectations(theta, obs)
    result = parameter_shift(model, theta, obs)
    gradient = vector_jacobian_product(result.jacobian, 2 * y, theta.shape)
    assert_allclose(gradient, -np.sin(2 * theta), atol=1e-12, rtol=0)
    incorrect = (
        model.expectations(theta + np.pi / 2, obs) ** 2
        - model.expectations(theta - np.pi / 2, obs) ** 2
    ) / 2
    assert_allclose(incorrect, 0, atol=1e-12, rtol=0)


def test_complete_two_output_expression() -> None:
    # Z0 = cos(a), Z1 = cos(a)cos(b) after the CNOT.
    model = VariationalCircuit(2, rotations=("RY",))
    obs = [("Z", 0), ("Z", 1)]
    a, b = 0.63, -0.49
    params = np.array([[[a], [b]]])

    def expression(x):
        u, v = model.expectations(x, obs)
        return u**2 + 3 * v

    y = model.expectations(params, obs)
    result = parameter_shift(model, params, obs)
    gradient = vector_jacobian_product(result.jacobian, [2 * y[0], 3], params.shape)
    expected = np.array(
        [
            -np.sin(2 * a) - 3 * np.sin(a) * np.cos(b),
            -3 * np.cos(a) * np.sin(b),
        ]
    ).reshape(params.shape)
    assert_allclose(gradient, expected, atol=1e-12, rtol=0)
    numerical = finite_difference(expression, params)
    assert_allclose(gradient, numerical.gradient, atol=1e-8, rtol=0)
    assert numerical.evaluations == 4


@pytest.mark.parametrize("upstream", [1, [], [1], [1, 2, 3], [[1, 2]], [[1], [2]]])
def test_mismatched_upstream(upstream) -> None:
    with pytest.raises(ValueError, match="upstream"):
        vector_jacobian_product(np.ones((2, 3)), upstream, (3,))


@pytest.mark.parametrize("shape", [(2, 2), (0,), (-1, -2), (True, 2), (2.0,)])
def test_bad_parameter_shape(shape) -> None:
    with pytest.raises(ValueError, match="parameter_shape"):
        vector_jacobian_product([[1, 2]], 1, shape)


@pytest.mark.parametrize("matrix", [[1], [[[1]]], [[]], [[np.nan]], [[np.inf]]])
def test_invalid_jacobian(matrix) -> None:
    with pytest.raises(ValueError, match="jacobian"):
        vector_jacobian_product(matrix, 1, (1,))


@pytest.mark.parametrize("upstream", [np.inf, np.nan])
def test_nonfinite_upstream(upstream) -> None:
    with pytest.raises(ValueError, match="upstream"):
        vector_jacobian_product([[1]], upstream, (1,))
