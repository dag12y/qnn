"""Round trips, optimizer continuity and rejection of incompatible archives."""

import json

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from qnn.data import Preprocessor
from qnn.learning import (
    Adam,
    ClassifierConfig,
    GradientDescent,
    Momentum,
    QNNClassifier,
    Trainer,
    TrainingConfig,
    load_checkpoint,
    save_checkpoint,
)


@pytest.mark.parametrize(
    "opt", [GradientDescent(0.03), Momentum(0.2, 0.6), Adam(0.02, 0.7, 0.8, 1e-6)]
)
def test_restore_optimizer_and_same_next_batch(tmp_path, opt):
    x = np.array([[1, 2], [3, 1], [1, 0]])
    y = [0, 1, 0]
    cfg = ClassifierConfig(
        2,
        2,
        ("RX", "RY"),
        "ring",
        "CZ",
        observable="X",
        wire=1,
        output="sigmoid",
        threshold=0.45,
    )
    model = QNNClassifier(
        cfg,
        np.full(cfg.parameter_shape, 0.35),
        preprocessing=Preprocessor.fit(x, scale=0.4),
    )
    options = TrainingConfig(
        epochs=2, batch_size=2, loss="bce_logits", restore_best=False
    )
    trainer = Trainer(model, opt, options)
    result = trainer.fit(x, y, [[1, 1]], [0])
    path = tmp_path / "model.npz"
    save_checkpoint(path, trainer, result)
    checkpoint = load_checkpoint(path)
    loaded = checkpoint.trainer
    assert checkpoint.progress["selected_epoch"] == 2
    assert loaded.config == options and loaded.model.config == cfg
    assert type(loaded.optimizer) is type(opt)
    assert loaded.optimizer.steps == opt.steps == 4
    assert_array_equal(model.predict_proba(x), loaded.model.predict_proba(x))
    for a, b in zip(opt.snapshot()[1], loaded.optimizer.snapshot()[1], strict=True):
        assert_array_equal(a, b)
    loaded.train_batch(x, y)
    trainer.train_batch(x, y)
    assert_array_equal(model.parameters, loaded.model.parameters)


@pytest.mark.parametrize(
    ("encoding", "sample"), [("basis", [1, 0]), ("amplitude", [1, 2j, 0, 0])]
)
def test_untrained_checkpoint(tmp_path, encoding, sample):
    model = QNNClassifier(ClassifierConfig(encoding=encoding), np.ones((1, 2, 1)))
    path = tmp_path / "example.npz"
    save_checkpoint(path, Trainer(model, Adam()))
    loaded = load_checkpoint(path)
    assert loaded.progress is None and loaded.trainer.optimizer.steps == 0
    assert loaded.trainer.model.forward(sample) == model.forward(sample)


@pytest.mark.parametrize(
    "change",
    [
        "shape",
        "dtype",
        "nan",
        "object",
        "version",
        "model",
        "optimizer",
        "encoding",
        "wire",
        "second_moment",
        "missing",
        "negative_steps",
        "selection",
        "invalid_scale",
    ],
)
def test_reject_incompatible_checkpoint(tmp_path, change):
    path = tmp_path / "bad.npz"
    model = QNNClassifier(
        ClassifierConfig(1), [[[0.5]]], preprocessing=Preprocessor.fit([[0], [1]])
    )
    trainer = Trainer(model, Adam(), TrainingConfig(epochs=1, restore_best=False))
    result = trainer.fit([[0]], [1], [[1]], [1])
    save_checkpoint(path, trainer, result)
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    meta = json.loads(data["metadata"].item())
    match change:
        case "shape":
            data["parameters"] = np.ones(1)
        case "dtype":
            data["parameters"] = data["parameters"].astype(np.float32)
        case "object":
            data["parameters"] = np.array([[[{}]]], dtype=object)
        case "nan":
            data["parameters"].fill(np.nan)
        case "version" | "model" | "optimizer":
            meta[change] = "unsupported"
        case "encoding":
            meta["architecture"]["encoding"] = "unknown"
        case "wire":
            meta["architecture"]["wire"] = 2
        case "second_moment":
            data["second_moment"].fill(-1)
        case "missing":
            del data["first_moment"]
        case "negative_steps":
            meta["steps"] = -1
        case "selection":
            meta["progress"]["selected_epoch"] = 70
        case "invalid_scale":
            data["std"].fill(0)
    data["metadata"] = json.dumps(meta)
    np.savez(path, **data)
    with pytest.raises(ValueError, match="invalid checkpoint"):
        load_checkpoint(path)


def test_stale_history_rejected_after_another_update(tmp_path):
    model = QNNClassifier(ClassifierConfig(1), [[[0.2]]])
    trainer = Trainer(model, Momentum(0.1), TrainingConfig(epochs=1))
    trainer.train_batch([[0.5]], [1])
    result = trainer.fit([[0.5]], [1], [[0.4]], [1])
    path = tmp_path / "latest.npz"
    save_checkpoint(path, trainer, result)
    assert load_checkpoint(path).trainer.optimizer.steps == 2
    trainer.train_batch([[0.5]], [1])
    with pytest.raises(ValueError, match="step count"):
        save_checkpoint(path, trainer, result)
    assert load_checkpoint(path).trainer.optimizer.steps == 2
