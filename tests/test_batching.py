import numpy as np
import pytest
from numpy.testing import assert_array_equal

from qnn.data import iter_minibatches, shuffle_dataset


def test_paired_shuffle_and_partial_batch():
    x = np.arange(11)[:, None]
    y = np.arange(11) % 2
    rng = np.random.default_rng(9)
    expected, labels = shuffle_dataset(x, y, rng=np.random.default_rng(9))
    batches = list(iter_minibatches(x, y, 4, rng=rng))
    assert [len(rows) for rows, _ in batches] == [4, 4, 3]
    assert_array_equal(np.vstack([rows for rows, _ in batches]), expected)
    assert_array_equal(np.concatenate([part for _, part in batches]), labels)
    assert_array_equal(expected[:, 0] % 2, labels)
    assert_array_equal(np.sort(expected[:, 0]), x[:, 0])
    assert not np.array_equal(expected, shuffle_dataset(x, y, rng=rng)[0])
    assert_array_equal(x[:, 0], np.arange(11))
    assert_array_equal(y, np.arange(11) % 2)


@pytest.mark.parametrize("size", [1, 2, 8])
def test_unshuffled_batches(size):
    batches = list(iter_minibatches([[1], [2], [3]], [0, 1, 0], size))
    assert_array_equal(np.vstack([x for x, _ in batches]), [[1], [2], [3]])


@pytest.mark.parametrize(
    ("x", "y", "size"),
    [
        ([[1]], [0], 0),
        ([[1]], [0], True),
        ([[1], [2]], [0], 2),
        ([1], [0], 2),
        ([[np.nan]], [1], 2),
        ([[1]], [0.5], 2),
        ([], [], 2),
    ],
)
def test_invalid_batches(x, y, size):
    with pytest.raises(ValueError):
        list(iter_minibatches(x, y, size))
