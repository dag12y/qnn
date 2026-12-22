"""Explicit sample gradients, minibatch updates and validation-only selection."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray, scalar
from qnn.data import iter_minibatches
from qnn.data._validation import dataset, integer
from qnn.differentiation.finite_difference import DEFAULT_STEP, _validate_step

from .gradient_utils import clip_gradient, gradient_norm
from .losses import binary_cross_entropy, binary_cross_entropy_with_logits, mae, mse
from .metrics import (
    BinaryMetrics,
    RegressionMetrics,
    binary_metrics,
    regression_metrics,
)
from .model import QNNClassifier, QNNRegressor
from .optimizers import Optimizer
from .readout import spherical_gradient
from .step import _sample_gradient

_LOSSES = {
    "bce": binary_cross_entropy,
    "mse": mse,
    "mae": mae,
    "bce_logits": binary_cross_entropy_with_logits,
}


@dataclass(frozen=True)
class TrainingConfig:
    """The optimizer owns its learning rate. Patience counts stale epochs."""

    epochs: int = 8
    batch_size: int = 8
    seed: int = 7
    shuffle: bool = True
    loss: Literal["bce", "mse", "mae", "bce_logits"] = "bce"
    method: Literal["parameter_shift", "finite_difference"] = "parameter_shift"
    finite_difference_step: float = DEFAULT_STEP
    max_grad_norm: float | None = None
    patience: int | None = None
    restore_best: bool = True

    def __post_init__(self) -> None:
        integer(self.epochs, "epochs")
        integer(self.batch_size, "batch_size")
        integer(self.seed, "seed", 0)
        if self.patience is not None:
            integer(self.patience, "patience")
        if type(self.shuffle) is not bool or type(self.restore_best) is not bool:
            raise ValueError("shuffle and restore_best must be boolean")
        if self.loss not in _LOSSES or self.method not in (
            "parameter_shift",
            "finite_difference",
        ):
            raise ValueError("unknown loss or differentiation method")
        step = _validate_step(self.finite_difference_step)
        object.__setattr__(self, "finite_difference_step", step)
        if self.max_grad_norm is not None:
            limit = scalar(self.max_grad_norm, "max_grad_norm")
            if limit <= 0:
                raise ValueError("max_grad_norm must be positive")
            object.__setattr__(self, "max_grad_norm", limit)


@dataclass(frozen=True)
class BatchResult:
    """Pre-update batch mean loss, unclipped gradient, optimizer input and cost."""

    loss: float
    gradient: FloatArray
    applied_gradient: FloatArray
    evaluations: int


@dataclass(frozen=True)
class Evaluation:
    """Loss in optimization units and metrics in original target units."""

    loss: float
    metrics: BinaryMetrics | RegressionMetrics
    evaluations: int


@dataclass(frozen=True)
class EpochResult:
    """Full split measurements at a single parameter point. Epoch zero is initial."""

    epoch: int
    train: Evaluation
    validation: Evaluation
    mean_gradient_norm: float
    updates: int
    training_evaluations: int
    elapsed_seconds: float


@dataclass(frozen=True)
class TrainingResult:
    history: tuple[EpochResult, ...]
    best_epoch: int
    selected_epoch: int
    initial_steps: int

    @property
    def selected(self) -> EpochResult:
        return self.history[self.selected_epoch]


class Trainer:
    """Fit a classifier or regressor and select by validation loss alone."""

    def __init__(
        self,
        model: QNNClassifier | QNNRegressor,
        optimizer: Optimizer,
        config: TrainingConfig | None = None,
    ) -> None:
        if config is None:
            config = TrainingConfig(loss="mse" if model.task == "regression" else "bce")
        if model.task == "regression" and config.loss not in ("mse", "mae"):
            raise ValueError("regression requires mse or mae")
        if config.loss == "bce_logits" and model.config.output != "sigmoid":
            raise ValueError("BCE with logits requires sigmoid inference")
        self.model = model
        self.optimizer = optimizer
        self.config = config

    def evaluate(self, x: ArrayLike, y: ArrayLike) -> Evaluation:
        """Make one forward call per row without changing parameters or moments."""
        x, y = dataset(x, y, task=self.model.task)
        if isinstance(self.model, QNNRegressor):
            z = self.model.raw_predictions(x)
            # Optimize in model units and report all metrics in original units.
            scaler = self.model.target_scaler
            predictions = scaler.inverse_transform(z) if scaler else z
            metrics = regression_metrics(y, predictions)
            if scaler:
                loss = _LOSSES[self.config.loss](z, scaler.transform(y)).value
            else:
                loss = metrics.mse if self.config.loss == "mse" else metrics.mae
            return Evaluation(loss, metrics, len(z))
        z = np.array([self.model.expectation(row) for row in x])
        p = self.model.probabilities(z)
        scores = z if self.config.loss == "bce_logits" else p
        loss = _LOSSES[self.config.loss](scores, y).value
        labels = (p >= self.model.config.threshold).astype(np.int64)
        return Evaluation(loss, binary_metrics(y, labels), len(z))

    def train_batch(self, x: ArrayLike, y: ArrayLike) -> BatchResult:
        """Differentiate all examples at the same angles, then update exactly once."""
        x, y = dataset(x, y, task=self.model.task)
        model, cfg = self.model, self.config
        if isinstance(model, QNNRegressor) and model.target_scaler is not None:
            y = model.target_scaler.transform(y)
        params = model.parameters
        if isinstance(model, QNNRegressor) and model.config.encoding in (
            "bloch",
            "spherical_angle",
        ):
            loss, gradient, evaluations = spherical_gradient(
                model, x, y, _LOSSES[cfg.loss], cfg.method, cfg.finite_difference_step
            )
        else:
            loss, gradient, evaluations = self._sample_mean(x, y, params)
        applied = (
            gradient
            if cfg.max_grad_norm is None
            else clip_gradient(gradient, cfg.max_grad_norm)
        )
        model.parameters = self.optimizer.step(params, applied)
        return BatchResult(loss, gradient, applied, evaluations)

    def _sample_mean(
        self, x: np.ndarray, y: np.ndarray, params: FloatArray
    ) -> tuple[float, FloatArray, int]:
        model, cfg = self.model, self.config
        activation = "identity" if cfg.loss == "bce_logits" else model.config.output
        gradient = np.zeros_like(params)
        loss, evaluations = 0.0, 0
        for row, target in zip(model.prepare(x), y, strict=True):
            _, value, g, calls = _sample_gradient(
                model.circuit,
                params,
                model.observables,
                [target],
                features=row,
                loss=_LOSSES[cfg.loss],
                activation=activation,
                method=cfg.method,
                finite_difference_step=cfg.finite_difference_step,
            )
            loss += value
            gradient += g
            evaluations += calls
        gradient /= len(y)
        return loss / len(y), gradient, evaluations

    def fit(
        self,
        train_x: ArrayLike,
        train_y: ArrayLike,
        validation_x: ArrayLike,
        validation_y: ArrayLike,
        *,
        progress: Callable[[EpochResult], None] | None = None,
    ) -> TrainingResult:
        """Shuffle locally and monitor validation loss, including epoch 0."""
        train_x, train_y = dataset(train_x, train_y, task=self.model.task)
        validation_x, validation_y = dataset(
            validation_x, validation_y, task=self.model.task
        )
        if train_x.shape[1] != validation_x.shape[1]:
            raise ValueError("training and validation feature widths differ")
        cfg = self.config
        rng = np.random.default_rng(cfg.seed) if cfg.shuffle else None
        history: list[EpochResult] = []
        initial_steps = self.optimizer.steps
        best = 0
        for epoch in range(cfg.epochs + 1):
            start = perf_counter()
            norms = []
            calls = 0
            if epoch:
                for x, y in iter_minibatches(
                    train_x, train_y, cfg.batch_size, rng=rng, task=self.model.task
                ):
                    batch = self.train_batch(x, y)
                    norms.append(gradient_norm(batch.gradient))
                    calls += batch.evaluations
            train = self.evaluate(train_x, train_y)
            validation = self.evaluate(validation_x, validation_y)
            record = EpochResult(
                epoch,
                train,
                validation,
                float(np.mean(norms)) if norms else 0.0,
                len(norms),
                calls,
                perf_counter() - start,
            )
            history.append(record)
            if epoch == 0 or validation.loss < history[best].validation.loss:
                best = epoch
                best_parameters = self.model.parameters
                best_state = self.optimizer.snapshot()
            if progress is not None:
                progress(record)
            if cfg.patience is not None and epoch - best >= cfg.patience:
                break

        if cfg.restore_best:
            self.optimizer.restore(*best_state, best_parameters.shape)
            self.model.parameters = best_parameters
        return TrainingResult(
            tuple(history), best, best if cfg.restore_best else epoch, initial_steps
        )
