"""Check NumPy initialization, reproducibility and validation."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.quantum import initialize_parameters

SHAPE = (2, 4, 3)


@pytest.mark.parametrize("strategy", ["zeros", "uniform", "normal", "small"])
def test_seeded_initialization(strategy: str) -> None:
    first = initialize_parameters(SHAPE, strategy, seed=7)
    second = initialize_parameters(SHAPE, strategy, seed=7)
    assert first.shape == SHAPE
    assert first.dtype == np.float64
    assert_allclose(first, second, atol=1e-12, rtol=0)
    assert not np.shares_memory(first, second)
    if strategy == "zeros":
        assert_allclose(first, 0.0, atol=1e-12, rtol=0)
    else:
        other = initialize_parameters(SHAPE, strategy, seed=8)
        assert not np.allclose(first, other)


def test_uniform_limits() -> None:
    sample = initialize_parameters((20, 10, 3), "uniform", low=-2.0, high=-1.5, seed=4)
    assert np.all((-2.0 <= sample) & (sample < -1.5))
    assert sample.min() < -1.95
    assert sample.max() > -1.55


def test_normal_and_small_default_spreads() -> None:
    normal = initialize_parameters(SHAPE, "normal", seed=11)
    small = initialize_parameters(SHAPE, "small", seed=11)
    custom = initialize_parameters(SHAPE, "normal", seed=11, std=0.4)
    assert_allclose(small, normal * 0.01, atol=1e-12, rtol=0)
    assert_allclose(custom, normal * 0.4, atol=1e-12, rtol=0)
    assert np.any(normal < 0) and np.any(normal > 0)


def test_legacy_global_random_state_is_unchanged() -> None:
    before = np.random.get_state()
    initialize_parameters(SHAPE, "normal", seed=9)
    initialize_parameters(SHAPE, "uniform")
    after = np.random.get_state()
    assert_array_equal(before[1], after[1])
    assert before[0] == after[0] and before[2:] == after[2:]


@pytest.mark.parametrize(
    "shape", [(1, 2), (1, 0, 2), (-1, 1, 1), (1, 1, True), (1.5, 1, 1)]
)
def test_invalid_shape(shape) -> None:
    with pytest.raises(ValueError, match="shape"):
        initialize_parameters(shape)


@pytest.mark.parametrize("low,high", [(1, 1), (2, 1), (np.nan, 2), (0, np.inf)])
def test_invalid_range(low, high) -> None:
    with pytest.raises(ValueError):
        initialize_parameters(SHAPE, "uniform", low=low, high=high)


@pytest.mark.parametrize("std", [0, -1, np.nan, np.inf])
def test_invalid_standard_deviation(std) -> None:
    with pytest.raises(ValueError, match="std"):
        initialize_parameters(SHAPE, "normal", std=std)


def test_invalid_strategy_and_arguments() -> None:
    with pytest.raises(ValueError, match="strategy"):
        initialize_parameters(SHAPE, "random")
    for seed in (-1, 1.2, True):
        with pytest.raises(ValueError, match="seed"):
            initialize_parameters(SHAPE, seed=seed)
    with pytest.raises(TypeError, match="std"):
        initialize_parameters(SHAPE, "normal", std=True)
