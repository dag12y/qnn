"""Linear combinations of ordered two-copy Pauli products and their derivatives."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray, real_array
from qnn.data._validation import features
from qnn.differentiation import (
    finite_difference,
    parameter_shift,
    vector_jacobian_product,
)
from qnn.quantum.backend import Product

from .losses import LossResult
from .model import QNNRegressor, RegressorConfig

PRODUCTS = ("XX", "YY", "ZZ", "XY", "XZ", "YZ", "YX", "ZX", "ZY")


@dataclass(frozen=True)
class ReadoutConfig(RegressorConfig):
    """Two local frames. Letters refer to wires 0 and 1, respectively."""

    encoding: str = "bloch"
    entanglement: str = "none"
    products: tuple[str, ...] = PRODUCTS
    fixed: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            self.num_qubits != 2
            or self.encoding != "bloch"
            or self.entanglement != "none"
        ):
            raise ValueError("readout requires two locally rotated Bloch copies")
        if type(self.fixed) is not bool:
            raise ValueError("fixed must be boolean")
        if (
            not isinstance(self.products, (list, tuple))
            or not self.products
            or any(p not in PRODUCTS for p in self.products)
            or len(set(self.products)) != len(self.products)
        ):
            raise ValueError("expected distinct two-wire Pauli products")
        object.__setattr__(self, "products", tuple(self.products))

    @property
    def quantum_count(self) -> int:
        return 0 if self.fixed else self.num_layers * 2 * len(self.rotations)

    @property
    def parameter_shape(self) -> tuple[int]:
        """Packed C-order angles (if trained), then weights and a final bias."""
        return (self.quantum_count + len(self.products) + 1,)


class LinearReadoutRegressor(QNNRegressor):
    """An unrestricted scalar prediction from two-copy correlation features."""

    config_type = ReadoutConfig
    config: ReadoutConfig

    def __init__(self, config: ReadoutConfig, parameters: ArrayLike) -> None:
        super().__init__(config, parameters)

    @property
    def products(self) -> tuple[Product, ...]:
        return tuple(((a, 0), (b, 1)) for a, b in self.config.products)

    @property
    def quantum_parameters(self) -> FloatArray | None:
        """The fixed-feature control executes only the encoder."""
        if self.config.fixed:
            return None
        return self.parameters[: self.config.quantum_count].reshape(
            self.circuit.parameter_shape
        )

    @property
    def weights(self) -> FloatArray:
        return self.parameters[self.config.quantum_count : -1]

    @property
    def bias(self) -> float:
        return float(self._parameters[-1])

    def readout(self, values: ArrayLike) -> FloatArray:
        """Apply the same affine map to each row. Predictions are unbounded."""
        v = real_array(values, "expectations")
        if v.ndim != 2 or v.shape[1] != len(self.config.products):
            raise ValueError("expected one column per product")
        return real_array(v @ self.weights + self.bias, "predictions")

    def expectation(self, x: ArrayLike) -> float:
        """Return the expectation of b I + sum_j w_j P_j for one sample."""
        return float(self.raw_predictions(features(x, ndim=1)[None])[0])


def spherical_gradient(
    model: QNNRegressor,
    x: FloatArray,
    y: FloatArray,
    loss: Callable[[ArrayLike, ArrayLike], LossResult],
    method: str,
    step: float,
) -> tuple[float, FloatArray, int]:
    """Differentiate one mean loss, keeping every row at the same parameters."""
    angles = model.quantum_parameters
    products = model.products

    def measure(params: FloatArray | None) -> FloatArray:
        return model.circuit.batch_expectations(params, products, x).ravel()

    values = measure(angles).reshape(len(y), -1)
    value, slope = loss(model.readout(values), y)
    # M5 already divides each slope by the actual batch length.
    if isinstance(model, LinearReadoutRegressor):
        classical = np.append(values.T @ slope, slope.sum())
        if angles is None:
            return value, classical, len(y)
        upstream = np.outer(slope, model.weights).ravel()
    else:
        upstream = slope

    if method == "parameter_shift":
        result = parameter_shift(model.circuit, angles, products, x, batched=True)
    else:
        result = finite_difference(measure, angles, step=step)
    gradient = vector_jacobian_product(result.jacobian, upstream, angles.shape)
    if isinstance(model, LinearReadoutRegressor):
        gradient = np.concatenate((gradient.ravel(), classical))
    return value, gradient, len(y) * (1 + result.evaluations)
