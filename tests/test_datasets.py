"""Independent geometry, label and index checks."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from qnn.data import make_dataset, stratified_split


@pytest.mark.parametrize("name", ["linear", "xor", "circles"])
def test_seeded_geometry(name):
    state = np.random.get_state()
    x, y = make_dataset(name, 41, seed=17)
    other_x, other_y = make_dataset(name, 41, seed=17)
    assert x.shape == (41, 2) and y.shape == (41,)
    assert_array_equal(x, other_x)
    assert_array_equal(y, other_y)
    assert_array_equal(np.bincount(y), [21, 20])
    assert not np.array_equal(x, make_dataset(name, 41, seed=18)[0])
    if name == "linear":
        expected = x[:, 0] > 0
    elif name == "xor":
        expected = x[:, 0] * x[:, 1] < 0
        assert len(np.unique(np.sign(x), axis=0)) == 4
    else:
        expected = np.linalg.norm(x, axis=1) > 1.5
    assert_array_equal(y, expected)
    after = np.random.get_state()
    assert_array_equal(state[1], after[1])
    assert state[2:] == after[2:]


@pytest.mark.parametrize(
    "options",
    [
        dict(name="other"),
        dict(n_samples=1),
        dict(n_samples=True),
        dict(n_samples=3, name="xor"),
        dict(noise=-0.1),
        dict(noise=1),
        dict(noise=np.nan),
        dict(seed=-1),
    ],
)
def test_invalid_generation(options):
    with pytest.raises(ValueError):
        make_dataset(**{"name": "linear", **options})


@pytest.mark.parametrize(
    ("counts", "ratios", "sizes"),
    [
        ((50, 50), (0.7, 0.15, 0.15), (70, 15, 15)),
        ((3, 57), (0.5, 0.3, 0.2), (30, 18, 12)),
        ((57, 3), (0.5, 0.3, 0.2), (30, 18, 12)),
        ((20, 21), (0.6, 0.2, 0.2), (25, 8, 8)),
    ],
)
def test_stratification(counts, ratios, sizes):
    y = np.repeat([0, 1], counts)
    original = y.copy()
    parts = stratified_split(y, ratios, seed=31)
    assert tuple(map(len, parts)) == sizes
    assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(y)))
    for a, b in zip(parts, stratified_split(y, ratios, seed=31), strict=True):
        assert_array_equal(a, b)
        assert set(y[a]) == {0, 1}
        assert abs(y[a].sum() - len(a) * y.mean()) <= 1
    assert not np.array_equal(parts.train, stratified_split(y, ratios, seed=32).train)
    assert_array_equal(original, y)


@pytest.mark.parametrize(
    "y",
    [[0, 1] * 3, [0] * 20, [0] * 18 + [1] * 2, [1, 2] * 10, [[0], [1]], [], [np.nan]],
)
def test_invalid_labels_or_insufficient_split(y):
    with pytest.raises(ValueError):
        stratified_split(y)


@pytest.mark.parametrize(
    "ratios",
    [(1, 0, 0), (0.8, 0.2), (0.5, 0.5, 0.5), (-0.1, 0.8, 0.3), (0.8, np.inf, 0.2)],
)
def test_invalid_ratios(ratios):
    with pytest.raises(ValueError):
        stratified_split([0, 1] * 20, ratios)
