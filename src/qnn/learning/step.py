"""One explicit quantum forward pass, classical chain rule and parameter update."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from numpy.typing import ArrayLike

from qnn._numeric import FloatArray, real_array, scalar
from qnn.differentiation import (
    finite_difference,
    parameter_shift,
    vector_jacobian_product,
)
from qnn.differentiation.finite_difference import DEFAULT_STEP
from qnn.quantum import VariationalCircuit
from qnn.quantum.backend import Pauli

from . import activations
from .gradient_utils import clip_gradient, gradient_norm, update_norm
from .losses import LossResult, mse
from .optimizers import Optimizer

_TRANSFORMS = {
    "identity": (activations.identity, activations.identity_derivative),
    "sigmoid": (activations.sigmoid, activations.sigmoid_derivative),
    "tanh": (activations.tanh, activations.tanh_derivative),
    "probability": (
        activations.expectation_to_probability,
        activations.expectation_to_probability_derivative,
    ),
}


@dataclass(frozen=True)
class StepResult:
    """Pre-update diagnostics and the new parameters for a single sample."""

    prediction: FloatArray
    loss: float
    gradient: FloatArray
    gradient_norm: float
    applied_gradient: FloatArray
    updated_parameters: FloatArray
    update_norm: float
    evaluations: int


def _sample_gradient(
    model: VariationalCircuit,
    parameters: ArrayLike,
    observables: Sequence[tuple[Pauli, int]],
    target: ArrayLike,
    *,
    features: ArrayLike | None = None,
    loss: Callable[[ArrayLike, ArrayLike], LossResult] = mse,
    activation: Literal["identity", "sigmoid", "tanh", "probability"] = "identity",
    method: Literal["parameter_shift", "finite_difference"] = "parameter_shift",
    finite_difference_step: float = DEFAULT_STEP,
) -> tuple[FloatArray, float, FloatArray, int]:
    """Measure and differentiate at fixed parameters without updating state."""
    if not isinstance(activation, str) or activation not in _TRANSFORMS:
        raise ValueError("activation must be identity, sigmoid, tanh or probability")
    if method not in ("parameter_shift", "finite_difference"):
        raise ValueError("method must be parameter_shift or finite_difference")
    if not callable(loss):
        raise TypeError("loss must be callable")

    def measure(angles: FloatArray) -> FloatArray:
        return model.expectations(angles, observables, features)

    params = real_array(parameters, "parameters")
    outputs = measure(params)
    transform, derivative = _TRANSFORMS[activation]
    prediction = transform(outputs)
    value, slope = loss(prediction, target)
    value = scalar(value, "loss")
    slope = real_array(slope, "loss gradient")
    if slope.shape != prediction.shape:
        raise ValueError("loss gradient shape must match prediction shape")
    upstream = slope * derivative(outputs)

    # Only the measured expectations are shifted. The nonlinear classical
    # computation above supplies dL/doutputs for the vector-Jacobian product.
    if method == "parameter_shift":
        result = parameter_shift(model, params, observables, features)
    else:
        result = finite_difference(measure, params, step=finite_difference_step)
    gradient = vector_jacobian_product(result.jacobian, upstream, params.shape)
    return prediction, value, gradient, 1 + result.evaluations


def learning_step(
    model: VariationalCircuit,
    parameters: ArrayLike,
    observables: Sequence[tuple[Pauli, int]],
    target: ArrayLike,
    optimizer: Optimizer,
    *,
    features: ArrayLike | None = None,
    loss: Callable[[ArrayLike, ArrayLike], LossResult] = mse,
    activation: Literal["identity", "sigmoid", "tanh", "probability"] = "identity",
    method: Literal["parameter_shift", "finite_difference"] = "parameter_shift",
    finite_difference_step: float = DEFAULT_STEP,
    max_grad_norm: float | None = None,
) -> StepResult:
    """Update one sample using an ordered vector of Pauli expectations.

    Provide one target per observable. The raw gradient and its norm precede
    optional clipping. Only the optimizer retains state between calls.
    """
    if max_grad_norm is not None and scalar(max_grad_norm, "max_grad_norm") <= 0:
        raise ValueError("max_grad_norm must be positive")

    params = real_array(parameters, "parameters")
    prediction, value, gradient, evaluations = _sample_gradient(
        model,
        params,
        observables,
        target,
        features=features,
        loss=loss,
        activation=activation,
        method=method,
        finite_difference_step=finite_difference_step,
    )
    norm = gradient_norm(gradient)
    applied = (
        gradient if max_grad_norm is None else clip_gradient(gradient, max_grad_norm)
    )
    updated = optimizer.step(params, applied)
    return StepResult(
        prediction=prediction,
        loss=value,
        gradient=gradient,
        gradient_norm=norm,
        applied_gradient=applied,
        updated_parameters=updated,
        update_norm=update_norm(params, updated),
        evaluations=evaluations,
    )
