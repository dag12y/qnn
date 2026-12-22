"""Independent values and M4 finite-difference checks for classical losses."""

from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.differentiation import finite_difference
from qnn.learning import binary_cross_entropy as bce
from qnn.learning import binary_cross_entropy_with_logits as logits_bce
from qnn.learning import mae, mse

LOSSES = [mse, mae, bce, logits_bce]


@pytest.mark.parametrize(
    ("loss", "value", "slope"),
    [
        (mse, 0.25, -1),
        (mae, 0.5, -1),
        (bce, np.log(2), -2),
        (logits_bce, np.log(1 + np.exp(-0.5)), -1 / (1 + np.exp(0.5))),
    ],
)
def test_scalar_loss_and_gradient(loss, value, slope) -> None:
    result = loss(0.5, 1.0)
    assert isinstance(result.value, float)
    assert result.gradient.shape == ()
    assert result.value == pytest.approx(value, abs=1e-14)
    assert_allclose(result.gradient, slope, atol=1e-14, rtol=0)


def test_mean_over_all_dimensions_and_mae_subgradient() -> None:
    p = [[1, 0], [3, -1]]
    y = [[1, 2], [0, 0]]
    squared = mse(p, y)
    absolute = mae(p, y)
    assert squared.value == pytest.approx(14 / 4)
    assert absolute.value == pytest.approx(6 / 4)
    assert_allclose(squared.gradient, [[0, -1], [1.5, -0.5]], atol=1e-14)
    assert_allclose(absolute.gradient, [[0, -0.25], [0.25, -0.25]], atol=1e-14)


@pytest.mark.parametrize("loss", LOSSES)
def test_loss_gradient_by_finite_differences(loss) -> None:
    p = np.array([[0.2, 0.6], [0.75, 0.4]])
    y = np.array([[1.0, 0.0], [0.5, 1.0]])
    originals = p.copy(), y.copy()
    p.flags.writeable = y.flags.writeable = False
    actual = loss(p, y)
    numerical = finite_difference(lambda x: loss(x, y).value, p)
    assert actual.gradient.shape == p.shape
    assert_allclose(actual.gradient, numerical.gradient, atol=2e-9, rtol=0)
    assert_array_equal(p, originals[0])
    assert_array_equal(y, originals[1])


def test_probability_clipping_kinks_and_constant_regions() -> None:
    p = np.array([0, 0.04, 0.1, 0.9, 0.96, 1])
    y = np.array([1, 1, 1, 0, 0, 0])
    result = bce(p, y, epsilon=0.1)
    assert result.value == pytest.approx(-np.log(0.1))
    assert_allclose(result.gradient, np.zeros_like(p), atol=1e-14)
    clipped = partial(bce, epsilon=0.1)
    interior = np.array([0.03, 0.4, 0.97])
    targets = [1, 0, 0]
    fd = finite_difference(lambda x: clipped(x, targets).value, interior)
    assert_allclose(clipped(interior, targets).gradient, fd.gradient, atol=1e-9, rtol=0)


def test_probability_bce_known_values() -> None:
    result = bce([0.2, 0.75], [0, 1])
    assert result.value == pytest.approx(-np.log(0.8 * 0.75) / 2)
    assert_allclose(result.gradient, [0.625, -2 / 3], atol=1e-14, rtol=0)
    boundary = bce([0, 1, 1, 0], [0, 1, 0, 1])
    assert np.isfinite(boundary.value)
    assert_allclose(boundary.gradient, 0.0, atol=1e-14)


def test_extreme_logits_and_small_residuals() -> None:
    with np.errstate(all="raise"):
        result = logits_bce([-1000, 1000, -1000, 1000], [0, 1, 1, 0])
        confident = logits_bce(50.0, 1.0)
    assert result.value == pytest.approx(500.0)
    assert_allclose(result.gradient, [0, 0, -0.25, 0.25], atol=1e-14)
    assert_allclose(confident.value, np.exp(-50), atol=0, rtol=1e-14)
    assert_allclose(confident.gradient, -np.exp(-50), atol=0, rtol=1e-14)


@pytest.mark.parametrize("loss", LOSSES)
def test_reject_shape_mismatch_and_empty_arrays(loss) -> None:
    for p, y in [([0.5], 1), ([[0.1, 0.2]], [0, 1]), ([], [])]:
        with pytest.raises(ValueError):
            loss(p, y)


@pytest.mark.parametrize("loss", LOSSES)
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_values(loss, bad) -> None:
    with pytest.raises(ValueError, match="finite"):
        loss([bad], [0])
    with pytest.raises(ValueError, match="finite"):
        loss([0.5], [bad])


@pytest.mark.parametrize("loss", [bce, logits_bce])
@pytest.mark.parametrize("bad", [-0.1, 1.01])
def test_invalid_targets(loss, bad) -> None:
    with pytest.raises(ValueError, match="target"):
        loss(0.5, bad)


@pytest.mark.parametrize("bad", [-1e-14, 1 + 1e-14])
def test_invalid_probabilities(bad) -> None:
    with pytest.raises(ValueError, match="probabilities"):
        bce(bad, 0)


@pytest.mark.parametrize("eps", [-1, 0, 1e-40, 0.5, 1, np.inf, np.nan])
def test_invalid_clipping(eps) -> None:
    with pytest.raises(ValueError, match="epsilon"):
        bce(0.5, 1, epsilon=eps)
