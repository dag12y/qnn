"""Versioned, non-executable checkpoints with JSON and float64 arrays in one NPZ."""

import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import NamedTuple
from zipfile import BadZipFile

import numpy as np

from qnn._numeric import FloatArray
from qnn.data import Preprocessor, TargetScaler

from .model import ClassifierConfig, QNNClassifier, QNNRegressor, RegressorConfig
from .optimizers import Adam, GradientDescent, Momentum
from .readout import LinearReadoutRegressor, ReadoutConfig
from .trainer import Trainer, TrainingConfig, TrainingResult

_OPTIMIZERS = {
    "gd": (GradientDescent, ("learning_rate",)),
    "momentum": (Momentum, ("learning_rate", "beta")),
    "adam": (Adam, ("learning_rate", "beta1", "beta2", "epsilon")),
}


class Checkpoint(NamedTuple):
    """An inference-ready trainer and a record of the original fit, if supplied."""

    trainer: Trainer
    progress: dict | None


def save_checkpoint(
    path: str | Path, trainer: Trainer, result: TrainingResult | None = None
) -> None:
    """Save the current model and matching optimizer. No shuffle stream is saved."""
    model, opt = trainer.model, trainer.optimizer
    for identifier, (cls, fields_to_save) in _OPTIMIZERS.items():
        if type(opt) is cls:
            name, keys = identifier, fields_to_save
            break
    else:
        raise ValueError("unsupported optimizer")
    steps, state = opt.snapshot()
    arrays = {"parameters": model.parameters}
    if any(value.shape != arrays["parameters"].shape for value in state):
        raise ValueError("optimizer state does not match model parameters")
    if steps:
        arrays.update(zip(opt.state_names, state, strict=True))
    prep = model.preprocessing
    if prep is not None:
        arrays.update(mean=prep.mean, std=prep.std)
    metadata = {
        "version": 1,
        "model": "binary_qnn",
        "architecture": asdict(model.config),
        "scale": None if prep is None else prep.scale,
        "optimizer": name,
        "hyperparameters": {key: getattr(opt, key) for key in keys},
        "steps": steps,
        "training": asdict(trainer.config),
        "progress": None if result is None else asdict(result),
    }
    # Keep the M6 binary schema unchanged.
    if isinstance(model, QNNRegressor):
        metadata.update(
            version=2,
            model="regression_qnn",
            target_scale=model.target_scaler.scale if model.target_scaler else None,
        )
    if isinstance(model, LinearReadoutRegressor):
        metadata.update(version=3, model="linear_readout")
    if result is not None:
        _check_progress(metadata["progress"], trainer.config, steps)
    encoded = json.dumps(metadata, allow_nan=False)
    with Path(path).open("wb") as file:
        np.savez(file, metadata=encoded, **arrays)


def _check_progress(progress: dict, training: TrainingConfig, steps: int) -> None:
    """Ensure that the stored counter belongs to the selected epoch."""
    history = progress["history"]
    if (
        not isinstance(history, list | tuple)
        or not 1 < len(history) <= training.epochs + 1
    ):
        raise ValueError("invalid epoch history")
    for i, record in enumerate(history):
        if record["epoch"] != i:
            raise ValueError("invalid epoch order")
    best = min(range(len(history)), key=lambda i: history[i]["validation"]["loss"])
    selected = best if training.restore_best else len(history) - 1
    if progress["best_epoch"] != best or progress["selected_epoch"] != selected:
        raise ValueError("inconsistent epoch selection")
    expected = progress["initial_steps"] + sum(
        r["updates"] for r in history[: selected + 1]
    )
    if steps != expected:
        raise ValueError("optimizer step count differs from selected epoch")


def _read(archive: np.lib.npyio.NpzFile) -> Checkpoint:
    header = archive["metadata"]
    if header.shape != () or header.dtype.kind != "U":
        raise ValueError("expected a JSON string")
    info = json.loads(header.item())
    # Reject non-finite metadata, including overflowing JSON numbers.
    json.dumps(info, allow_nan=False)
    kind = (info["version"], info["model"])
    if type(info["version"]) is not int:
        raise ValueError("expected a checkpoint version number")
    if kind == (1, "binary_qnn") and "target_scale" not in info:
        architecture = ClassifierConfig
    elif kind == (3, "linear_readout"):
        architecture = ReadoutConfig
    elif kind == (2, "regression_qnn"):
        architecture = RegressorConfig
    else:
        raise ValueError("unsupported checkpoint format")
    for key, cls in (("architecture", architecture), ("training", TrainingConfig)):
        if set(info[key]) != {field.name for field in fields(cls)}:
            raise ValueError(f"incomplete {key}")
    config = architecture(**info["architecture"])
    training = TrainingConfig(**info["training"])
    opt_class, keys = _OPTIMIZERS[info["optimizer"]]
    if set(keys) != set(info["hyperparameters"]):
        raise ValueError("incompatible optimizer settings")
    opt = opt_class(**info["hyperparameters"])
    steps = info["steps"]
    names = opt.state_names if steps else ()
    required = {"metadata", "parameters", *names}
    if info["scale"] is not None:
        required.update(("mean", "std"))
    if sorted(archive.files) != sorted(required):
        raise ValueError("incompatible array names")

    def array(name: str, shape: tuple[int, ...]) -> FloatArray:
        value = archive[name]
        if (
            value.dtype != np.float64
            or value.shape != shape
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"invalid {name} tensor")
        return value

    params = array("parameters", config.parameter_shape)
    state = tuple(array(name, params.shape) for name in names)
    opt.restore(steps, state, params.shape)
    prep = None
    if info["scale"] is not None:
        shape = (config.num_qubits,)
        prep = Preprocessor(array("mean", shape), array("std", shape), info["scale"])
    if isinstance(config, ReadoutConfig):
        if prep is not None or info["target_scale"] is not None:
            raise ValueError("readout uses original coordinates and target units")
        model = LinearReadoutRegressor(config, params)
    elif isinstance(config, RegressorConfig):
        scale = info["target_scale"]
        scaler = TargetScaler(scale) if scale is not None else None
        model = QNNRegressor(config, params, preprocessing=prep, target_scaler=scaler)
    else:
        model = QNNClassifier(config, params, preprocessing=prep)
    progress = info["progress"]
    if progress is not None:
        _check_progress(progress, training, steps)
    return Checkpoint(Trainer(model, opt, training), progress)


def load_checkpoint(path: str | Path) -> Checkpoint:
    """Load only supported identifiers, array names, dtypes and parameter layouts."""
    try:
        archive = np.load(path, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("expected an NPZ archive")
        with archive:
            return _read(archive)
    except (
        BadZipFile,
        EOFError,
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        OverflowError,
    ) as error:
        raise ValueError(f"invalid checkpoint: {error}") from error
