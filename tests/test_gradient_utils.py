"""Global clipping preserves direction and keeps zero gradients finite."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.learning import clip_gradient, gradient_norm, update_norm


def test_whole_tensor_norm_and_clipping() -> None:
    g = np.array([[[3.0, 0]], [[0, -4.0]]])
    original = g.copy()
    assert gradient_norm(g) == pytest.approx(5)
    assert_allclose(clip_gradient(g, 2), g * 0.4, atol=1e-14, rtol=0)
    assert_allclose(clip_gradient(g, 7), g, atol=1e-14, rtol=0)
    assert update_norm(g, clip_gradient(g, 2)) == pytest.approx(3)
    assert_array_equal(g, original)


def test_zero_gradient_and_large_values() -> None:
    assert_allclose(clip_gradient(np.zeros(4), 1), 0, atol=1e-14)
    assert gradient_norm(0.0) == pytest.approx(0)
    assert gradient_norm([3e200, 4e200]) == pytest.approx(5e200)
    assert_allclose(clip_gradient([3e200, 4e200], 1), [0.6, 0.8], atol=1e-14)


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf, -np.inf])
def test_invalid_max_norm(bad) -> None:
    with pytest.raises(ValueError):
        clip_gradient([0], bad)


def test_invalid_norm_inputs() -> None:
    with pytest.raises(ValueError, match="shapes"):
        update_norm([1], [[1]])
    for bad in ([], [np.inf], [np.nan]):
        with pytest.raises(ValueError):
            gradient_norm(bad)
        with pytest.raises(ValueError):
            clip_gradient(bad, 1)
    with pytest.raises(TypeError):
        clip_gradient([1], True)
