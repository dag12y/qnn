import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.data import (
    harmonic_combination,
    make_spherical_dataset,
    random_split,
    spherical_to_cartesian,
)
from qnn.learning import GradientDescent, QNNRegressor, RegressorConfig, Trainer


@pytest.mark.parametrize("target", ["Y00", "Y10", "Y20", "Y22", "zonal", "non_zonal"])
def test_named_targets_and_metadata(target):
    data = make_spherical_dataset(target, 60, seed=13)
    assert data.points.shape == (60, 3) and data.angles.shape == (60, 2)
    assert data.targets.shape == (60,) and data.coefficients.shape == (9,)
    assert data.target == target and data.seed == 13
    x, y, z = data.points.T
    expected = dict(
        Y00=1 / np.sqrt(4 * np.pi),
        Y10=z * np.sqrt(3 / (4 * np.pi)),
        Y20=(3 * z * z - 1) * np.sqrt(5 / (16 * np.pi)),
        Y22=(x * x - y * y) * np.sqrt(15 / (16 * np.pi)),
        zonal=(3 * z * z - 1) / 2,
        non_zonal=x * x - y * y,
    )
    assert_allclose(data.targets, expected[target], atol=1e-14)
    assert_allclose(data.points, spherical_to_cartesian(data.angles), atol=1e-14)
    assert_array_equal(
        make_spherical_dataset(target, 60, seed=13).targets, data.targets
    )
    assert_allclose(
        data.targets, harmonic_combination(data.points, data.coefficients), atol=1e-14
    )
    lo, hi = data.target_range
    assert lo <= data.targets.min() + 1e-14 and hi >= data.targets.max() - 1e-14


def test_explicit_scaling_and_analytical_bounds():
    # 4xy has extrema ±2 at the unit diagonals, independent of random points.
    c = np.array([4 * np.sqrt(4 * np.pi / 15), 0, 0, 0, 0])
    before = c.copy()
    for seed in (1, 9):
        data = make_spherical_dataset(
            "combination", 20, coefficients=c, seed=seed, target_scale=1.5
        )
        assert data.target_scale == 1.5
        assert_allclose(data.target_range, [-2 / 1.5, 2 / 1.5])
        assert_allclose(data.coefficients[4:], c / 1.5)
        assert_allclose(
            data.targets, 4 * data.points[:, 0] * data.points[:, 1] / 1.5, atol=1e-14
        )
    assert_array_equal(c, before)
    assert_allclose(make_spherical_dataset("zonal").target_range, [-0.5, 1])
    assert_allclose(make_spherical_dataset("non_zonal").target_range, [-1, 1])


def test_regression_split_and_fixed_evaluation():
    data = make_spherical_dataset("Y10", 40)
    idx = random_split(len(data.targets)).validation
    model = QNNRegressor(RegressorConfig(1, encoding="bloch"), [[[0.0]]])
    trainer = Trainer(model, GradientDescent(0.1))
    report = trainer.evaluate(data.angles[idx], data.targets[idx])
    residual = data.points[idx, 2] * (1 - np.sqrt(3 / (4 * np.pi)))
    assert_allclose(report.loss, np.mean(residual**2))
    assert report.evaluations == len(idx) and trainer.optimizer.steps == 0


@pytest.mark.parametrize(
    "options",
    [
        dict(target="unknown"),
        dict(target="combination"),
        dict(target="combination", coefficients=[1, 2]),
        dict(target="combination", coefficients=[0, 1, np.nan, 0, 1]),
        dict(coefficients=np.zeros(5)),
        dict(target_scale=0),
        dict(target_scale=np.inf),
        dict(target_scale=-1),
        dict(n_samples=0),
    ],
)
def test_invalid_target_configuration(options):
    with pytest.raises(ValueError):
        make_spherical_dataset(**options)
