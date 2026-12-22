"""Regression state restoration and independent M6 format fixture."""

import json

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from qnn.data import Preprocessor, TargetScaler
from qnn.learning import (
    Adam,
    QNNClassifier,
    QNNRegressor,
    RegressorConfig,
    Trainer,
    TrainingConfig,
    load_checkpoint,
    save_checkpoint,
)


@pytest.mark.parametrize("scaled", [True, False])
def test_regression_checkpoint_predictions_and_next_update(tmp_path, scaled):
    path = tmp_path / "regression.npz"
    x = np.array([[1, 2], [2, 3], [4, 5]])
    y = np.array([-2.0, 1.0, 0.5])
    config = RegressorConfig(2, 2, ("RX", "RY"), "ring", "CZ", observable="X", wire=1)
    model = QNNRegressor(
        config,
        np.full(config.parameter_shape, 0.2),
        preprocessing=Preprocessor.fit(x, scale=0.6),
        target_scaler=TargetScaler.fit(y) if scaled else None,
    )
    trainer = Trainer(
        model, Adam(0.04), TrainingConfig(epochs=1, loss="mae", restore_best=False)
    )
    result = trainer.fit(x, y, [[3, 2]], [1.2])
    save_checkpoint(path, trainer, result)
    checkpoint = load_checkpoint(path)
    restored = checkpoint.trainer
    assert restored.config == trainer.config
    assert isinstance(restored.model, QNNRegressor)
    assert restored.model.config == config
    assert restored.model.target_scaler == model.target_scaler
    assert_array_equal(restored.model.parameters, model.parameters)
    assert_array_equal(restored.model.predict(x), model.predict(x))
    assert restored.evaluate(x, y) == trainer.evaluate(x, y)
    assert restored.optimizer.steps == trainer.optimizer.steps == 1
    assert_array_equal(restored.optimizer.first_moment, trainer.optimizer.first_moment)
    assert_array_equal(
        restored.optimizer.second_moment, trainer.optimizer.second_moment
    )
    epoch = checkpoint.progress["history"][-1]
    assert epoch["train"]["metrics"]["rmse"] == result.selected.train.metrics.rmse
    assert epoch["validation"]["metrics"]["r2"] is None
    trainer.train_batch(x, y)
    restored.train_batch(x, y)
    assert_array_equal(restored.model.parameters, trainer.model.parameters)


def test_load_original_classifier_format_without_current_writer(tmp_path):
    # Spell out the old JSON keys so simultaneous writer/reader changes cannot
    # silently break an archive produced by M6.
    info = dict(
        version=1,
        model="binary_qnn",
        architecture=dict(
            num_qubits=1,
            num_layers=1,
            rotations=["RY"],
            entanglement="linear",
            entangling_gate="CNOT",
            encoding="angle",
            angle_axis="RY",
            pad=False,
            observable="Z",
            wire=0,
            output="probability",
            threshold=0.5,
        ),
        scale=None,
        optimizer="gd",
        hyperparameters=dict(learning_rate=0.1),
        steps=1,
        training=dict(
            epochs=8,
            batch_size=8,
            seed=7,
            shuffle=True,
            loss="bce",
            method="parameter_shift",
            finite_difference_step=1e-5,
            max_grad_norm=None,
            patience=None,
            restore_best=True,
        ),
        progress=None,
    )
    path = tmp_path / "legacy.npz"
    np.savez(path, metadata=json.dumps(info), parameters=np.zeros((1, 1, 1)))
    saved = load_checkpoint(path)
    assert isinstance(saved.trainer.model, QNNClassifier)
    assert saved.trainer.optimizer.steps == 1
    assert_array_equal(saved.trainer.model.predict([[0], [np.pi]]), [0, 1])
    save_checkpoint(path, saved.trainer)
    with np.load(path, allow_pickle=False) as archive:
        assert json.loads(archive["metadata"].item()) == info


@pytest.mark.parametrize(
    "changes",
    [
        {"version": 1},
        {"model": "binary_qnn"},
        {"target_scale": -2},
        {"target_scale": 0},
        {"target_scale": float("inf")},
        {"target_scale": "2"},
    ],
)
def test_reject_invalid_regression_metadata(tmp_path, changes):
    path = tmp_path / "model.npz"
    trainer = Trainer(QNNRegressor(RegressorConfig(1), [[[0.4]]]), Adam())
    save_checkpoint(path, trainer)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    info = json.loads(arrays["metadata"].item())
    assert info["version"] == 2 and info["model"] == "regression_qnn"
    arrays["metadata"] = json.dumps({**info, **changes})
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="invalid checkpoint"):
        load_checkpoint(path)
