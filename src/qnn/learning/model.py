"""Classification and regression with one explicitly selected Pauli measurement."""

from dataclasses import dataclass
from functools import partial
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray, scalar
from qnn.data import Preprocessor, TargetScaler
from qnn.data._validation import Labels, Task, features, integer
from qnn.quantum import (
    VariationalCircuit,
    amplitude_encode,
    angle_encode,
    basis_encode,
    parallel_bloch_encode,
    spherical_angle_encode,
)
from qnn.quantum.backend import Pauli, Product
from qnn.quantum.layers import Entangler, Pattern, _parameters

from .activations import expectation_to_probability, sigmoid


@dataclass(frozen=True)
class _CircuitConfig:
    """Serializable architecture. Encoding always precedes the first layer."""

    num_qubits: int = 2
    num_layers: int = 1
    rotations: tuple[str, ...] = ("RY",)
    entanglement: Pattern = "linear"
    entangling_gate: Entangler = "CNOT"
    encoding: Literal[
        "angle", "basis", "amplitude", "bloch", "bloch_cartesian", "spherical_angle"
    ] = "angle"
    angle_axis: Literal["RX", "RY", "RZ"] = "RY"
    pad: bool = False
    observable: Pauli = "Z"
    wire: int = 0

    def __post_init__(self) -> None:
        integer(self.num_qubits, "num_qubits")
        integer(self.num_layers, "num_layers")
        if integer(self.wire, "wire", 0) >= self.num_qubits or self.observable not in (
            "X",
            "Y",
            "Z",
        ):
            raise ValueError("invalid Pauli measurement")
        if self.encoding not in (
            "angle",
            "basis",
            "amplitude",
            "bloch",
            "bloch_cartesian",
            "spherical_angle",
        ) or self.angle_axis not in ("RX", "RY", "RZ"):
            raise ValueError("invalid encoding or angle axis")
        if self.encoding == "spherical_angle" and self.num_qubits != 2:
            raise ValueError("separate spherical angles require two qubits")
        if (
            self.encoding in ("bloch", "bloch_cartesian", "spherical_angle")
            and self.angle_axis != "RY"
        ):
            raise ValueError("spherical encoders have fixed rotation axes")
        if type(self.pad) is not bool or (self.pad and self.encoding != "amplitude"):
            raise ValueError("padding is only available for amplitude encoding")
        if not isinstance(self.rotations, (tuple, list)) or not self.rotations:
            raise ValueError("expected a nonempty rotation sequence")
        object.__setattr__(self, "rotations", tuple(self.rotations))

    @property
    def parameter_shape(self) -> tuple[int, int, int]:
        """M3 layout for explicit initialization before constructing a model."""
        return self.num_layers, self.num_qubits, len(self.rotations)


@dataclass(frozen=True)
class ClassifierConfig(_CircuitConfig):
    """Binary classifier readout and inclusive decision threshold."""

    output: Literal["probability", "sigmoid"] = "probability"
    threshold: float = 0.5

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            self.output not in ("probability", "sigmoid")
            or not 0 <= scalar(self.threshold, "threshold") <= 1
        ):
            raise ValueError("invalid output transformation or threshold")
        object.__setattr__(self, "threshold", float(self.threshold))


@dataclass(frozen=True)
class RegressorConfig(_CircuitConfig):
    """One continuous output from the chosen Pauli expectation."""

    output: Literal["identity"] = "identity"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.output != "identity":
            raise ValueError("regression requires an identity readout")


class _PauliModel[Config: _CircuitConfig]:
    """Share M3 circuit construction, input preparation and parameter snapshots."""

    task: Task
    config_type: type[Config]

    def __init__(
        self,
        config: Config,
        parameters: ArrayLike,
        *,
        preprocessing: Preprocessor | None = None,
    ) -> None:
        if not isinstance(config, self.config_type):
            raise TypeError(f"expected {self.config_type.__name__}")
        self.config = config
        self.parameters = parameters
        if preprocessing is not None:
            if (
                config.encoding != "angle"
                or preprocessing.mean.size != config.num_qubits
            ):
                raise ValueError("preprocessing requires one angle feature per wire")
        self.preprocessing = preprocessing
        encoders = {
            "angle": partial(angle_encode, rotation=config.angle_axis),
            "basis": basis_encode,
            "bloch": parallel_bloch_encode,
            "bloch_cartesian": partial(parallel_bloch_encode, coordinates="cartesian"),
            "spherical_angle": spherical_angle_encode,
            "amplitude": partial(amplitude_encode, pad=config.pad),
        }
        self.circuit = VariationalCircuit(
            config.num_qubits,
            config.num_layers,
            rotations=config.rotations,
            entanglement=config.entanglement,
            entangling_gate=config.entangling_gate,
            encoder=encoders[config.encoding],
        )

    @property
    def parameters(self) -> FloatArray:
        """Return a copy. Assign an entire validated tensor to change angles."""
        return self._parameters.copy()

    @parameters.setter
    def parameters(self, values: ArrayLike) -> None:
        self._parameters = _parameters(values, self.config.parameter_shape).copy()

    @property
    def observables(self) -> list[tuple[Pauli, int]]:
        return [(self.config.observable, self.config.wire)]

    def prepare(self, x: ArrayLike) -> np.ndarray:
        """Map raw input to encoder input with the fitted training statistics."""
        return self.preprocessing.transform(x) if self.preprocessing else np.asarray(x)

    def expectation(self, x: ArrayLike) -> float:
        """Return the raw measured expectation for one sample."""
        sample = self.prepare(features(x, ndim=1))
        return float(
            self.circuit.expectations(self._parameters, self.observables, sample)[0]
        )


class QNNClassifier(_PauliModel[ClassifierConfig]):
    """One class-1 probability per sample. Equal-to-threshold predicts class 1."""

    task = "classification"
    config_type = ClassifierConfig

    def probabilities(self, expectations: ArrayLike) -> FloatArray:
        """Convert measured values to probabilities without another circuit call."""
        if self.config.output == "sigmoid":
            return sigmoid(expectations)
        return expectation_to_probability(expectations)

    def forward(self, x: ArrayLike) -> float:
        """Return P(class 1) for a single feature vector."""
        return float(self.probabilities(self.expectation(x)))

    def predict_proba(self, x: ArrayLike) -> FloatArray:
        """Return a vector of N class-1 probabilities for an (N, D) matrix."""
        return np.array([self.forward(row) for row in features(x)])

    def predict(self, x: ArrayLike) -> Labels:
        """Return binary predictions using an inclusive threshold."""
        return (self.predict_proba(x) >= self.config.threshold).astype(np.int64)


class QNNRegressor(_PauliModel[RegressorConfig]):
    """Predict a continuous scalar in original units from a Pauli expectation."""

    task = "regression"
    config_type = RegressorConfig

    def __init__(
        self,
        config: RegressorConfig,
        parameters: ArrayLike,
        *,
        preprocessing: Preprocessor | None = None,
        target_scaler: TargetScaler | None = None,
    ) -> None:
        super().__init__(config, parameters, preprocessing=preprocessing)
        if target_scaler is not None and not isinstance(target_scaler, TargetScaler):
            raise TypeError("target_scaler must be a fitted TargetScaler")
        self.target_scaler = target_scaler

    @property
    def products(self) -> tuple[Product, ...]:
        """Each scalar measurement is a one-factor Pauli product."""
        return (self.observables,)

    @property
    def quantum_parameters(self) -> FloatArray | None:
        return self.parameters

    def readout(self, values: FloatArray) -> FloatArray:
        return values[:, 0]

    def raw_predictions(self, x: ArrayLike) -> FloatArray:
        """Predict in model units, broadcasting spherical rows on the simulator."""
        rows = features(x)
        if self.config.encoding in ("bloch", "spherical_angle"):
            values = self.circuit.batch_expectations(
                self.quantum_parameters, self.products, rows
            )
            return self.readout(values)
        return np.array([self.expectation(row) for row in rows])

    def forward(self, x: ArrayLike) -> float:
        """Return the expectation, undoing explicit target scaling if configured."""
        z = self.expectation(x)
        if self.target_scaler is not None:
            return float(self.target_scaler.inverse_transform(z))
        return z

    def predict(self, x: ArrayLike) -> FloatArray:
        """Return shape (N,) predictions for an (N, D) input matrix."""
        z = self.raw_predictions(x)
        return self.target_scaler.inverse_transform(z) if self.target_scaler else z
