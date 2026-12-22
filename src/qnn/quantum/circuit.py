"""Forward execution of an optional encoding followed by variational layers."""

from collections.abc import Callable, Sequence
from math import prod

import numpy as np
import pennylane as qml
from numpy.typing import ArrayLike, NDArray

from .backend import Circuit, Pauli, Product, QuantumBackend
from .layers import DEFAULT_ROTATIONS, Entangler, Pattern, VariationalLayer, _parameters
from .spherical_encoding import (
    encode_batch,
    parallel_bloch_encode,
    spherical_angle_encode,
)

type Encoder = Callable[[ArrayLike, Sequence[int]], None]


class VariationalCircuit:
    """A fixed architecture evaluated with explicit parameters on each call.

    num_qubits is the register width. By default every wire participates.
    Supplying wires selects an ordered subset for both encoding and rotations.
    """

    def __init__(
        self,
        num_qubits: int,
        num_layers: int = 1,
        *,
        wires: Sequence[int] | None = None,
        rotations: Sequence[str] = DEFAULT_ROTATIONS,
        entanglement: Pattern = "linear",
        entangling_gate: Entangler = "CNOT",
        encoder: Encoder | None = None,
    ) -> None:
        self.backend = QuantumBackend(num_qubits)
        if isinstance(num_layers, bool) or not isinstance(num_layers, int):
            raise TypeError("num_layers must be an integer")
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        if encoder is not None and not callable(encoder):
            raise TypeError("encoder must be callable")
        self.num_layers = num_layers
        self.encoder = encoder
        self.layer = VariationalLayer(
            range(num_qubits) if wires is None else wires,
            rotations=rotations,
            entanglement=entanglement,
            entangling_gate=entangling_gate,
        )
        if max(self.layer.wires) >= num_qubits:
            raise ValueError("selected wire is outside the register")

    @property
    def parameter_shape(self) -> tuple[int, int, int]:
        """Parameter axes are layer, selected wire position and rotation slot."""
        return (self.num_layers, *self.layer.parameter_shape)

    @property
    def parameter_count(self) -> int:
        """Number of independently parameterized rotation gates."""
        return prod(self.parameter_shape)

    def build(
        self, parameters: ArrayLike, features: ArrayLike | None = None
    ) -> Circuit:
        """Bind a snapshot of the input and angles to an M1 gate-only function."""
        angles = _parameters(parameters, self.parameter_shape).copy()
        if (features is None) != (self.encoder is None):
            raise ValueError("features and encoder must be supplied together")
        data = None if features is None else np.array(features, copy=True)

        def circuit() -> None:
            if self.encoder is not None and data is not None:
                self.encoder(data, self.layer.wires)
            self._layers(angles)

        return circuit

    def _layers(self, angles: NDArray[np.float64]) -> None:
        for layer_angles in angles:
            self.layer._queue(layer_angles)

    def batch_expectations(
        self,
        parameters: ArrayLike | None,
        products: Sequence[Product],
        features: ArrayLike,
    ) -> NDArray[np.float64]:
        """Measure an (N, M) grid of spherical inputs and Pauli strings.

        Passing None explicitly measures the unmodified encoding.
        """
        if self.encoder not in (parallel_bloch_encode, spherical_angle_encode):
            raise ValueError("batch execution requires a spherical angle pair encoder")
        data = np.asarray(features)
        if data.ndim != 2:
            raise ValueError("expected a matrix of spherical angles")
        angles = (
            None
            if parameters is None
            else _parameters(parameters, self.parameter_shape)
        )

        def circuit() -> None:
            encode_batch(
                data, self.layer.wires, separate=self.encoder is spherical_angle_encode
            )
            if angles is not None:
                self._layers(angles)

        return self.backend.batch_products(circuit, products, len(data))

    def state(
        self, parameters: ArrayLike, features: ArrayLike | None = None
    ) -> NDArray[np.complex128]:
        """Return the state of the entire register in M1 basis order."""
        return self.backend.state(self.build(parameters, features))

    def probabilities(
        self, parameters: ArrayLike, features: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """Return joint computational basis probabilities."""
        return self.backend.probabilities(self.build(parameters, features))

    def expectations(
        self,
        parameters: ArrayLike,
        observables: Sequence[tuple[Pauli, int]],
        features: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """Return Pauli expectations in request order, including repeated pairs."""
        return self.backend.expectations(self.build(parameters, features), observables)

    def draw(self, parameters: ArrayLike, features: ArrayLike | None = None) -> str:
        """Draw the encoding and rotations on all register wires as text."""
        draw = qml.draw(
            self.build(parameters, features),
            wire_order=range(self.backend.num_qubits),
            show_all_wires=True,
            decimals=3,
        )
        return draw()
