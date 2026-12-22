"""Classical NumPy learning operations and a single-sample quantum update."""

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
from .gradient_utils import clip_gradient, gradient_norm, update_norm
from .losses import (
    LossResult,
    binary_cross_entropy,
    binary_cross_entropy_with_logits,
    mae,
    mse,
)
from .optimizers import Adam, GradientDescent, Momentum, Optimizer
from .step import StepResult, learning_step

__all__ = [
    "Adam",
    "GradientDescent",
    "LossResult",
    "Momentum",
    "Optimizer",
    "StepResult",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "clip_gradient",
    "expectation_to_probability",
    "expectation_to_probability_derivative",
    "gradient_norm",
    "identity",
    "identity_derivative",
    "learning_step",
    "mae",
    "mse",
    "sigmoid",
    "sigmoid_derivative",
    "tanh",
    "tanh_derivative",
    "update_norm",
]
