import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.data import Preprocessor


def test_training_statistics_and_constant_column():
    train = np.array([[1.0, 0.1], [3.0, 0.1], [5.0, 0.1]])
    original = train.copy()
    fitted = Preprocessor.fit(train, scale=2)
    assert_allclose(fitted.mean, [3, 0.1])
    assert_allclose(fitted.std, [np.sqrt(8 / 3), 1])
    assert_array_equal(fitted.transform(train)[:, 1], 0)
    for other in (np.array([30.0, 1.1]), np.array([[30.0, 1.1]])):
        transformed = fitted.transform(other)
        assert transformed.shape == other.shape
        assert_allclose(transformed.ravel(), [54 / np.sqrt(8 / 3), 2])
    assert_array_equal(train, original)
    assert_allclose(fitted.mean, [3, 0.1])


def test_scaling_without_standardization_or_clipping():
    prep = Preprocessor.fit([[5]], standardize=False, scale=np.pi)
    assert_allclose(prep.transform([20]), [20 * np.pi])


@pytest.mark.parametrize("bad", [[], [1], [[np.inf]], [[1j]]])
def test_invalid_fit(bad):
    with pytest.raises((TypeError, ValueError)):
        Preprocessor.fit(bad)


def test_invalid_transform_or_stats():
    with pytest.raises(ValueError):
        Preprocessor.fit([[1]], scale=np.nan)
    with pytest.raises(ValueError):
        Preprocessor([0], [0])
    with pytest.raises(ValueError):
        Preprocessor.fit([[1]]).transform([[1, 2]])
