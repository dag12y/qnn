"""Scalar regression data, inference, metrics and independent circuit checks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.data import (
    Preprocessor,
    TargetScaler,
    iter_minibatches,
    random_split,
    shuffle_dataset,
)
from qnn.learning import (
    Adam,
    ClassifierConfig,
    GradientDescent,
    Momentum,
    QNNClassifier,
    QNNRegressor,
    RegressionMetrics,
    RegressorConfig,
    Trainer,
    TrainingConfig,
    regression_metrics,
)


def regressor(angle=0.3, **options):
    return QNNRegressor(RegressorConfig(1), [[[angle]]], **options)


def test_random_partition_reproducible_disjoint_and_complete():
    parts = random_split(60, seed=21)
    assert tuple(map(len, parts)) == (42, 9, 9)
    indices = np.concatenate(parts)
    assert_array_equal(np.sort(indices), np.arange(60))
    assert_array_equal(indices, np.concatenate(random_split(60, seed=21)))
    assert not np.array_equal(parts.train, random_split(60, seed=22).train)
    assert tuple(map(len, random_split(7, (0.4, 0.3, 0.3)))) == (3, 2, 2)


@pytest.mark.parametrize(
    "n,ratios",
    [
        (3, (0.7, 0.15, 0.15)),
        (20, (0.6, 0.2, 0.3)),
        (0, (0.4, 0.3, 0.3)),
        (8, (0.2, 0.8, 0)),
    ],
)
def test_invalid_splits(n, ratios):
    with pytest.raises(ValueError):
        random_split(n, ratios)


def test_regression_shuffle_and_partial_batch():
    x = np.arange(5)[:, None]
    y = np.linspace(-2.3, 2.3, 5)
    expected = shuffle_dataset(x, y, task="regression", rng=np.random.default_rng(3))
    batches = list(
        iter_minibatches(x, y, 2, task="regression", rng=np.random.default_rng(3))
    )
    assert [len(b) for _, b in batches] == [2, 2, 1]
    shuffled = np.vstack([a for a, _ in batches])
    targets = np.concatenate([b for _, b in batches])
    assert_array_equal(shuffled, expected[0])
    assert_array_equal(targets, expected[1])
    assert_array_equal(targets, y[shuffled.ravel()])
    with pytest.raises(ValueError):
        list(iter_minibatches(x, y, 2))


def test_prediction_is_identity_with_correct_shape_and_preserves_inputs():
    x = np.array([[-1.2], [0.2], [3.1]])
    original = x.copy()
    model = regressor()
    expected = np.cos(x[:, 0] + 0.3)
    assert model.predict(x).shape == (3,)
    assert model.predict(x[-1:]).shape == (1,)
    assert isinstance(model.forward(x[0]), float)
    assert_allclose(model.predict(x), expected, atol=1e-12)
    assert_allclose([model.forward(row) for row in x], expected, atol=1e-12)
    assert model.forward(x[-1]) < 0
    assert_array_equal(x, original)
    params = model.parameters
    params.fill(1)
    assert_allclose(model.parameters, 0.3)
    model.parameters = params
    assert_allclose(model.predict(x), np.cos(x[:, 0] + 1), atol=1e-12)


@pytest.mark.parametrize(
    "config, sample, expected",
    [
        (RegressorConfig(1, encoding="basis"), [1], -1),
        (RegressorConfig(1, encoding="amplitude", observable="Y"), [1, 1j], 1),
        (RegressorConfig(1, observable="X"), [0.4], np.sin(0.4)),
        (
            RegressorConfig(2, 2, ("RX", "RZ"), "full", "CZ", wire=1),
            [0.4, -0.6],
            np.cos(0.6),
        ),
    ],
)
def test_existing_encoders_and_architectures(config, sample, expected):
    model = QNNRegressor(config, np.zeros(config.parameter_shape))
    assert model.forward(sample) == pytest.approx(expected, abs=1e-12)


def test_metrics_by_hand_and_input_preservation():
    y = np.array([-2.0, 0.0, 2.0])
    pred = np.array([-1.0, 0.0, 0.0])
    m = regression_metrics(y, pred)
    # SSE = 5, sum of absolute residuals = 3, total sum of squares = 8.
    assert m.mse == pytest.approx(5 / 3)
    assert m.rmse == pytest.approx(np.sqrt(5 / 3))
    assert m.mae == pytest.approx(1)
    assert m.r2 == pytest.approx(3 / 8)
    assert regression_metrics(y, -y).r2 == pytest.approx(-3)
    assert_array_equal(y, [-2, 0, 2])
    assert_array_equal(pred, [-1, 0, 0])


@pytest.mark.parametrize("pred", [[0.1] * 3, [0.0, 0.5, 1.0]])
def test_constant_target_has_no_r2(pred):
    assert regression_metrics([0.1] * 3, pred).r2 is None
    assert regression_metrics([1], [1]).r2 is None


@pytest.mark.parametrize(
    "bad",
    [[], [[1], [2]], 0.3, [0, 1, 2], [0.2, np.nan], [1, np.inf], [1j, 0], ["1", "2"]],
)
def test_invalid_targets_and_predictions(bad):
    trainer = Trainer(regressor(), Adam())
    x = [[0], [0.3]]
    for operation in (trainer.evaluate, trainer.train_batch):
        with pytest.raises((TypeError, ValueError)):
            operation(x, bad)
    with pytest.raises((TypeError, ValueError)):
        trainer.fit(x, [0, 0.4], x, bad)
    for args in ((bad, [0, 0.4]), ([0, 0.4], bad)):
        with pytest.raises((ValueError, TypeError)):
            regression_metrics(*args)
    assert trainer.optimizer.steps == 0


def test_separate_task_defaults_and_loss_restrictions():
    assert Trainer(regressor(), Adam()).config.loss == "mse"
    classifier = QNNClassifier(ClassifierConfig(1), [[[0.3]]])
    assert Trainer(classifier, Adam()).config.loss == "bce"
    for loss in ("bce", "bce_logits"):
        with pytest.raises(ValueError):
            Trainer(regressor(), Adam(), TrainingConfig(loss=loss))
    with pytest.raises(ValueError):
        RegressorConfig(output="probability")
    with pytest.raises(TypeError):
        QNNRegressor(ClassifierConfig(1), [[[0]]])


def test_training_only_scaling_and_original_units():
    x, y = np.array([[1.0], [3.0]]), np.array([-2.0, 4.0])
    prep = Preprocessor.fit(x)
    scaler = TargetScaler.fit(y)
    assert_array_equal(scaler.transform([-8.0, 12.0]), [-2, 3])
    assert_array_equal(scaler.inverse_transform(scaler.transform(y)), y)
    assert_array_equal(TargetScaler.fit([0, 0]).transform([2]), [2])
    model = regressor(0, preprocessing=prep, target_scaler=scaler)
    trainer = Trainer(model, GradientDescent(0.1), TrainingConfig(epochs=1, loss="mse"))
    result = trainer.fit(x, y, [[2], [2]], [-8, 12])
    initial = result.history[0].validation
    # Raw expectation 1 maps to 4. Validation targets remain outside [-4, 4].
    assert initial.loss == pytest.approx((3**2 + 2**2) / 2)
    assert initial.metrics.mse == pytest.approx((12**2 + 8**2) / 2)
    assert initial.metrics.mae == pytest.approx(10)
    assert_allclose(
        model.predict([[2], [10]]),
        4 * np.cos(model.parameters.item() + np.array([0, 8])),
    )
    assert scaler.scale == 4 and prep.mean[0] == 2 and prep.std[0] == 1
    assert_array_equal(y, [-2, 4])


@pytest.mark.parametrize("loss", ["mse", "mae"])
@pytest.mark.parametrize("method", ["parameter_shift", "finite_difference"])
def test_product_gradient_against_independent_full_loss(loss, method):
    theta = np.array([0.15, -0.3])
    x = np.array([[-0.8, 0.2], [0.6, 0.7], [1.1, -0.4]])
    y = np.array([0.85, -0.6, 1.3])
    model = QNNRegressor(RegressorConfig(2, wire=1), theta.reshape(1, 2, 1))
    opt = Momentum(0.12)
    trainer = Trainer(model, opt, TrainingConfig(loss=loss, method=method))

    def objective(angles):
        residual = np.prod(np.cos(x + angles), axis=1) - y
        return np.mean(residual**2 if loss == "mse" else np.abs(residual))

    h = 2e-6
    expected = np.array(
        [(objective(theta + d) - objective(theta - d)) / (2 * h) for d in h * np.eye(2)]
    )
    batch = trainer.train_batch(x, y)
    assert batch.loss == pytest.approx(objective(theta))
    assert_allclose(batch.gradient.ravel(), expected, atol=1e-9)
    assert_allclose(model.parameters.ravel(), theta - 0.12 * expected, atol=1e-9)
    assert opt.steps == 1 and batch.evaluations == 15


@pytest.mark.parametrize("loss", ["mse", "mae"])
def test_gradient_mean_in_scaled_units(loss):
    trainer = Trainer(
        regressor(target_scaler=TargetScaler(4)), Adam(), TrainingConfig(loss=loss)
    )
    x = np.array([0.1, -1.0, 2.0])
    y = np.array([1.0, -2.0, 5.0])
    residual = np.cos(x + 0.3) - y / 4
    slope = 2 * residual if loss == "mse" else np.sign(residual)
    batch = trainer.train_batch(x[:, None], y)
    assert_allclose(batch.gradient, np.mean(-slope * np.sin(x + 0.3)), atol=1e-12)
    assert trainer.optimizer.steps == 1


def test_training_history_counts_and_known_phase_fit(monkeypatch):
    x = np.array([[-1.7], [-0.4], [0.8], [1.4], [2.0]])
    val = np.array([[-1.2], [0.5]])
    model = regressor(0)
    calls = 0
    measure = model.circuit.backend.expectations

    def count(*args, **kwargs):
        nonlocal calls
        calls += 1
        return measure(*args, **kwargs)

    monkeypatch.setattr(model.circuit.backend, "expectations", count)
    trainer = Trainer(
        model,
        GradientDescent(0.3),
        TrainingConfig(epochs=4, batch_size=3, seed=10, loss="mse"),
    )
    result = trainer.fit(x, np.cos(x[:, 0] + 0.7), val, np.cos(val[:, 0] + 0.7))
    assert len(result.history) == 5
    assert calls == 4 * 5 * 3 + 5 * (5 + 2)
    for row in result.history[1:]:
        assert row.training_evaluations == 15 and row.updates == 2
        assert row.mean_gradient_norm > 0
        for split in (row.train, row.validation):
            assert isinstance(split.metrics, RegressionMetrics)
            assert split.metrics.rmse**2 == pytest.approx(split.loss)
            assert split.metrics.mae <= split.metrics.rmse
            assert not hasattr(split.metrics, "accuracy")
    assert result.selected.validation.loss < 0.02 * result.history[0].validation.loss
    assert abs(model.parameters.item() - 0.7) < 0.06


def test_selection_uses_only_validation_and_restores_momentum():
    trainer = Trainer(
        regressor(0), Momentum(0.1), TrainingConfig(epochs=5, loss="mae", patience=1)
    )
    # Validation starts at its exact minimum. Training wants a larger angle.
    result = trainer.fit([[np.pi / 2]], [-0.7], [[0.0]], [1.0])
    assert len(result.history) == 2 and result.selected_epoch == 0
    assert result.history[1].train.loss < result.selected.train.loss
    assert trainer.optimizer.steps == 0 and trainer.optimizer.velocity is None
    assert_allclose(trainer.model.parameters, 0)


def test_small_nonconstant_targets_keep_relative_score():
    y = np.array([-1e-180, 0.0, 1e-180])
    assert regression_metrics(y, -y).r2 == pytest.approx(-3)


@pytest.mark.parametrize("bad", [[], [[1.2]], [1, np.nan], [1, np.inf]])
def test_scaler_rejects_invalid_target_vectors(bad):
    with pytest.raises(ValueError):
        TargetScaler.fit(bad)
    with pytest.raises(ValueError):
        TargetScaler(1).transform(bad)
