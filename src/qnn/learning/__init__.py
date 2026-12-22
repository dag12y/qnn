"""NumPy learning operations and quantum classification and regression."""

from .activations import (
    expectation_to_probability,
    expectation_to_probability_derivative,
    identity,
    identity_derivative,
    sigmoid,
    sigmoid_derivative,
    tanh,
    tanh_derivative,
)
from .checkpoint import Checkpoint, load_checkpoint, save_checkpoint
from .gradient_utils import clip_gradient, gradient_norm, update_norm
from .losses import (
    LossResult,
    binary_cross_entropy,
    binary_cross_entropy_with_logits,
    mae,
    mse,
)
from .metrics import (
    BinaryMetrics,
    RegressionMetrics,
    binary_metrics,
    regression_metrics,
)
from .model import ClassifierConfig, QNNClassifier, QNNRegressor, RegressorConfig
from .optimizers import Adam, GradientDescent, Momentum, Optimizer
from .readout import LinearReadoutRegressor, ReadoutConfig
from .step import StepResult, learning_step
from .trainer import (
    BatchResult,
    EpochResult,
    Evaluation,
    Trainer,
    TrainingConfig,
    TrainingResult,
)

__all__ = [
    "Adam",
    "BatchResult",
    "BinaryMetrics",
    "Checkpoint",
    "ClassifierConfig",
    "EpochResult",
    "Evaluation",
    "GradientDescent",
    "LinearReadoutRegressor",
    "LossResult",
    "Momentum",
    "Optimizer",
    "QNNClassifier",
    "QNNRegressor",
    "ReadoutConfig",
    "RegressionMetrics",
    "RegressorConfig",
    "StepResult",
    "Trainer",
    "TrainingConfig",
    "TrainingResult",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "binary_metrics",
    "clip_gradient",
    "expectation_to_probability",
    "expectation_to_probability_derivative",
    "gradient_norm",
    "identity",
    "identity_derivative",
    "learning_step",
    "load_checkpoint",
    "mae",
    "mse",
    "regression_metrics",
    "save_checkpoint",
    "sigmoid",
    "sigmoid_derivative",
    "tanh",
    "tanh_derivative",
    "update_norm",
]
