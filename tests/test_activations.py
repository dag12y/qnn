"""Stable classical transforms, their slopes and the Pauli readout convention."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.differentiation import finite_difference
from qnn.learning import (
    expectation_to_probability,
    expectation_to_probability_derivative,
    identity,
    identity_derivative,
    sigmoid,
    sigmoid_derivative,
    tanh,
    tanh_derivative,
)

TRANSFORMS = [
    (identity, identity_derivative),
    (sigmoid, sigmoid_derivative),
    (tanh, tanh_derivative),
    (expectation_to_probability, expectation_to_probability_derivative),
]


@pytest.mark.parametrize("transform,derivative", TRANSFORMS)
def test_elementwise_derivative(transform, derivative) -> None:
    values = np.array([[-0.84, 0.0], [0.25, 0.9]])
    original = values.copy()
    values.flags.writeable = False
    result = finite_difference(lambda x: transform(x).ravel(), values)
    slopes = derivative(values)
    assert slopes.shape == values.shape
    assert transform(0.5).shape == derivative(0.5).shape == ()
    assert_allclose(result.jacobian, np.diag(slopes.ravel()), atol=1e-9, rtol=0)
    assert_array_equal(values, original)


def test_known_values() -> None:
    x = np.log(3)
    assert_allclose(sigmoid(x), 0.75, atol=1e-14)
    assert_allclose(sigmoid_derivative(x), 3 / 16, atol=1e-14)
    assert_allclose(tanh(x), 0.8, atol=1e-14)
    assert_allclose(tanh_derivative(x), 0.36, atol=1e-14)
    assert_allclose(identity(x), x, atol=1e-14)
    assert_allclose(identity_derivative(x), 1, atol=1e-14)


def test_extreme_sigmoid() -> None:
    with np.errstate(all="raise"):
        values = [-1000, 0, 1000]
        assert_allclose(sigmoid(values), [0, 0.5, 1], atol=1e-14)
        assert_allclose(sigmoid_derivative(values), [0, 0.25, 0], atol=1e-14)
        assert_allclose(sigmoid_derivative(50), np.exp(-50), atol=0, rtol=1e-14)


def test_pauli_minus_one_probability_and_roundoff() -> None:
    z = [-1 - 1e-14, -1, 0, 0.5, 1, 1 + 1e-14]
    assert_allclose(expectation_to_probability(z), [1, 1, 0.5, 0.25, 0, 0], atol=1e-15)
    assert_allclose(expectation_to_probability_derivative(z), -0.5, atol=1e-15)
    for bad in (-1.001, 1.001):
        with pytest.raises(ValueError):
            expectation_to_probability(bad)
        with pytest.raises(ValueError):
            expectation_to_probability_derivative(bad)


@pytest.mark.parametrize("transform,derivative", TRANSFORMS)
def test_invalid_transform_inputs(transform, derivative) -> None:
    for bad in ([], [np.nan], np.inf, -np.inf):
        for func in (transform, derivative):
            with pytest.raises(ValueError):
                func(bad)
