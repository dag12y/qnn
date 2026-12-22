"""Check updates against closed-form RY models and observed circuit calls."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.learning import (
    Adam,
    ClassifierConfig,
    GradientDescent,
    Momentum,
    QNNClassifier,
    Trainer,
    TrainingConfig,
    binary_cross_entropy,
    learning_step,
)


def one_angle(theta=0.4, **options):
    return QNNClassifier(ClassifierConfig(1, **options), [[[theta]]])


@pytest.mark.parametrize("method", ["parameter_shift", "finite_difference"])
def test_fixed_point_gradients_and_single_update(method):
    x = np.array([[-0.9], [0.2], [1.3]])
    y = np.array([0, 1, 1])
    angles = x[:, 0] + 0.4
    p = (1 - np.cos(angles)) / 2
    expected = np.mean((p - y) * np.sin(angles))
    trainer = Trainer(
        one_angle(), Momentum(0.3), TrainingConfig(loss="mse", method=method)
    )
    batch = trainer.train_batch(x, y)
    assert batch.loss == pytest.approx(np.mean((p - y) ** 2))
    assert_allclose(batch.gradient, [[[expected]]], atol=1e-9)
    assert_allclose(trainer.model.parameters, [[[0.4 - 0.3 * expected]]], atol=1e-9)
    assert_array_equal(x, [[-0.9], [0.2], [1.3]])
    assert_array_equal(y, [0, 1, 1])
    assert trainer.optimizer.steps == 1 and batch.evaluations == 9


def test_m5_step_equals_batch_of_one():
    model = one_angle()
    single = learning_step(
        model.circuit,
        model.parameters,
        model.observables,
        [1],
        Adam(),
        features=[0.8],
        activation="probability",
        loss=binary_cross_entropy,
    )
    batch = Trainer(model, Adam()).train_batch([[0.8]], [1])
    assert_allclose(batch.gradient, single.gradient)
    assert_allclose(batch.loss, single.loss)
    assert_allclose(model.parameters, single.updated_parameters)
    assert batch.evaluations == single.evaluations


def test_clip_only_after_averaging_opposing_gradients():
    # d BCE/d theta equals tan(a/2) for y=0, -cot(a/2) for y=1.
    angles = np.array([2 * np.arctan(3), np.pi / 2])
    trainer = Trainer(
        one_angle(0), GradientDescent(0.3), TrainingConfig(max_grad_norm=0.5)
    )
    batch = trainer.train_batch(angles[:, None], [0, 1])
    assert_allclose(batch.gradient, 1)
    # Individual clipping would average +0.5 and -0.5 to zero.
    assert_allclose(batch.applied_gradient, 0.5)
    assert_allclose(trainer.model.parameters, -0.15)


@pytest.mark.parametrize("method", ["parameter_shift", "finite_difference"])
def test_actual_calls_epoch_passes_and_partial_batch(monkeypatch, method):
    cfg = TrainingConfig(
        epochs=1,
        batch_size=2,
        shuffle=False,
        restore_best=False,
        method=method,
        loss="mse",
    )
    trainer = Trainer(one_angle(), GradientDescent(0.2), cfg)
    backend = trainer.model.circuit.backend
    original = backend.expectations
    calls = 0

    def count(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(backend, "expectations", count)
    x, y = np.array([-0.75, 0.45, 1.3]), np.array([0, 1, 1])
    records = []
    result = trainer.fit(
        x[:, None], y, [[0.5], [-0.5]], [1, 0], progress=records.append
    )
    assert tuple(records) == result.history
    initial, last = records
    assert initial.updates == initial.training_evaluations == 0
    assert last.updates == trainer.optimizer.steps == 2
    assert last.training_evaluations == 9
    assert (
        calls
        == sum(
            r.training_evaluations + r.train.evaluations + r.validation.evaluations
            for r in records
        )
        == 19
    )
    theta = 0.4
    norms = []
    for ix in ([0, 1], [2]):
        a = x[ix] + theta
        g = np.mean(((1 - np.cos(a)) / 2 - y[ix]) * np.sin(a))
        theta -= 0.2 * g
        norms.append(abs(g))
    assert_allclose(trainer.model.parameters, theta, atol=1e-10)
    assert last.mean_gradient_norm == pytest.approx(np.mean(norms))
    assert last.train.loss == pytest.approx(
        np.mean(((1 - np.cos(x + theta)) / 2 - y) ** 2)
    )


def test_logits_consistently_use_raw_expectation():
    cfg = TrainingConfig(loss="bce_logits")
    with pytest.raises(ValueError):
        Trainer(one_angle(), Adam(), cfg)
    trainer = Trainer(one_angle(output="sigmoid"), GradientDescent(0.1), cfg)
    a = 0.8
    z = np.cos(a)
    result = trainer.evaluate([[0.4]], [1])
    batch = trainer.train_batch([[0.4]], [1])
    assert result.loss == pytest.approx(np.log1p(np.exp(-z)))
    assert batch.loss == pytest.approx(result.loss)
    assert_allclose(batch.gradient, np.sin(a) / (1 + np.exp(z)))


def test_two_angle_product_rule():
    params = np.array([[[0.1], [0.2]]])
    trainer = Trainer(
        QNNClassifier(ClassifierConfig(wire=1), params),
        Adam(),
        TrainingConfig(loss="mae"),
    )
    x = np.array([[0.3, 0.5], [0.8, 0.9]])
    a, b = (x + params.ravel()).T
    da = np.sin(a) * np.cos(b) / 2
    db = np.cos(a) * np.sin(b) / 2
    batch = trainer.train_batch(x, [0, 1])
    assert_allclose(batch.gradient.ravel(), [(da[0] - da[1]) / 2, (db[0] - db[1]) / 2])
    assert batch.evaluations == 10


def test_per_epoch_reproducibility_and_improvement():
    def fit(seed):
        t = Trainer(
            one_angle(0.1), Adam(0.2), TrainingConfig(epochs=3, batch_size=2, seed=seed)
        )
        result = t.fit(
            [[-1.1], [-0.9], [1.1], [0.9]], [0, 0, 1, 1], [[-1], [1]], [0, 1]
        )
        return result, t.model.parameters

    result, params = fit(3)
    repeated, same = fit(3)
    assert_array_equal(params, same)
    assert [r.train for r in result.history] == [r.train for r in repeated.history]
    assert not np.allclose(params, fit(4)[1])
    for split in ("train", "validation"):
        initial = getattr(result.history[0], split)
        selected = getattr(result.selected, split)
        assert selected.loss < initial.loss / 3
        assert initial.metrics.accuracy == 0.5 and selected.metrics.accuracy == 1


def test_validation_selects_earlier_epoch_and_restores_adam():
    # Training wants a larger angle. Validation has minimum MSE at theta=0.6.
    cfg = TrainingConfig(epochs=7, patience=2, loss="mse")
    opt = Adam(0.2)
    trainer = Trainer(one_angle(), opt, cfg)
    result = trainer.fit([[0.5]], [1], [[-0.6]], [0])
    assert result.best_epoch == result.selected_epoch == opt.steps == 1
    assert len(result.history) == 4
    assert result.history[-1].train.loss < result.selected.train.loss
    reference = Trainer(one_angle(), Adam(0.2), cfg)
    reference.train_batch([[0.5]], [1])
    assert_array_equal(opt.first_moment, reference.optimizer.first_moment)
    assert_array_equal(opt.second_moment, reference.optimizer.second_moment)
    assert_array_equal(trainer.model.parameters, reference.model.parameters)


def test_initial_checkpoint_can_win_even_when_training_improves():
    trainer = Trainer(one_angle(), Momentum(0.1), TrainingConfig(patience=1))
    result = trainer.fit([[0.4]], [1], [[0.4]], [0])
    assert result.selected_epoch == trainer.optimizer.steps == 0
    assert trainer.optimizer.velocity is None
    assert_allclose(trainer.model.parameters, 0.4)
    assert result.history[1].train.loss < result.history[0].train.loss


def test_evaluation_and_failed_batch_leave_state_untouched():
    trainer = Trainer(one_angle(encoding="basis"), Momentum(0.1))
    trainer.train_batch([[0]], [1])
    params = trainer.model.parameters
    velocity = trainer.optimizer.velocity
    trainer.evaluate([[1], [0]], [1, 0])
    with pytest.raises(ValueError):
        trainer.train_batch([[0], [0.2]], [0, 1])
    assert trainer.optimizer.steps == 1
    assert_array_equal(trainer.model.parameters, params)
    assert_array_equal(trainer.optimizer.velocity, velocity)


@pytest.mark.parametrize(
    "options",
    [
        dict(batch_size=0),
        dict(epochs=True),
        dict(seed=-1),
        dict(shuffle=1),
        dict(restore_best="yes"),
        dict(patience=0),
        dict(method="autodiff"),
        dict(loss="bad"),
        dict(finite_difference_step=0),
        dict(max_grad_norm=np.inf),
    ],
)
def test_invalid_training_config(options):
    with pytest.raises(ValueError):
        TrainingConfig(**options)


@pytest.mark.parametrize(
    ("encoding", "x"), [("basis", [[0], [1]]), ("amplitude", [[1, 0], [0, 1j]])]
)
def test_m2_preparations_with_known_bce_gradient(encoding, x):
    trainer = Trainer(one_angle(encoding=encoding), GradientDescent(0.1))
    # Both correct-class probabilities are cos²(theta/2).
    batch = trainer.train_batch(x, [0, 1])
    assert batch.loss == pytest.approx(-2 * np.log(np.cos(0.2)))
    assert_allclose(batch.gradient, np.tan(0.2))
