"""Exact state-vector simulation of gate-only PennyLane circuits."""

from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
import pennylane as qml
from numpy.typing import NDArray

type Circuit = Callable[[], qml.operation.Operator | None]
type Pauli = Literal["X", "Y", "Z"]

type Product = Sequence[tuple[Pauli, int]]

_PAULIS = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}


class QuantumBackend:
    """Run each circuit from the all-zero state on a local default.qubit device.

    Circuits are zero-argument functions that queue gates and return None or
    one of those gates. Bind parameters with a closure or functools.partial.
    The backend supplies the measurement.
    """

    def __init__(self, num_qubits: int) -> None:
        if isinstance(num_qubits, bool) or not isinstance(num_qubits, int):
            raise TypeError("num_qubits must be an integer")
        if num_qubits < 1:
            raise ValueError("num_qubits must be positive")
        self._device = qml.device("default.qubit", wires=num_qubits)
        self.measurement_batches = 0
        self.logical_evaluations = 0
        self.observable_evaluations = 0

    @property
    def num_qubits(self) -> int:
        """Number of wires, indexed from zero."""
        return len(self._device.wires)

    def state(self, circuit: Circuit) -> NDArray[np.complex128]:
        """Return amplitudes in binary order with wire 0 as the leading bit."""
        return np.asarray(self._execute(circuit, qml.state()), dtype=np.complex128)

    def probabilities(self, circuit: Circuit) -> NDArray[np.float64]:
        """Return the joint computational basis probabilities in state order."""
        measurement = qml.probs(wires=self._device.wires)
        return np.asarray(self._execute(circuit, measurement), dtype=np.float64)

    def expectation(self, circuit: Circuit, observable: Pauli, wire: int) -> float:
        """Return the expectation of Pauli X, Y or Z on one wire."""
        return float(self.expectations(circuit, [(observable, wire)])[0])

    def expectations(
        self, circuit: Circuit, observables: Sequence[tuple[Pauli, int]]
    ) -> NDArray[np.float64]:
        """Record once and return one value per requested (Pauli, wire) pair."""
        measurements = [qml.expval(op) for op in self._paulis(observables)]
        values = self._execute(circuit, *measurements)
        return np.asarray(values, dtype=np.float64).reshape(-1)

    def pauli_product(
        self, circuit: Circuit, factors: Sequence[tuple[Pauli, int]]
    ) -> float:
        """Measure one tensor product of Pauli axes on distinct register wires."""
        return float(self._execute(circuit, qml.expval(self._product(factors))))

    def batch_products(
        self, circuit: Circuit, products: Sequence[Product], batch_size: int
    ) -> NDArray[np.float64]:
        """Broadcast over inputs and measure ordered products in one simulator call."""
        if not products or type(batch_size) is not int or batch_size < 1:
            raise ValueError("expected products and a positive batch size")
        measurements = [qml.expval(self._product(p)) for p in products]
        values = self._execute(circuit, *measurements, batch_size=batch_size)
        return np.asarray(values, dtype=float).reshape(len(products), batch_size).T

    def _product(self, factors: Product) -> qml.operation.Operator:
        operators = self._paulis(factors)
        if len({wire for _, wire in factors}) != len(operators):
            raise ValueError("Pauli product wires must be distinct")
        return qml.prod(*operators) if len(operators) > 1 else operators[0]

    def _paulis(
        self, observables: Sequence[tuple[Pauli, int]]
    ) -> list[qml.operation.Operator]:
        if not isinstance(observables, Sequence) or not observables:
            raise ValueError("observables must be a nonempty ordered sequence")
        operators = []
        for pair in observables:
            if not isinstance(pair, tuple | list) or len(pair) != 2:
                raise ValueError("each measurement must be an (observable, wire) pair")
            observable, wire = pair
            self._validate_wire(wire)
            if not isinstance(observable, str):
                raise TypeError("observable must be a string")
            if observable not in _PAULIS:
                raise ValueError("observable must be X, Y or Z")
            operators.append(_PAULIS[observable](wire))
        return operators

    def _validate_wire(self, wire: int) -> None:
        if isinstance(wire, bool) or not isinstance(wire, int):
            raise TypeError("wire must be an integer")
        if not 0 <= wire < self.num_qubits:
            raise ValueError(f"wire {wire} is outside [0, {self.num_qubits})")

    def _execute(
        self,
        circuit: Circuit,
        *measurements: qml.measurements.MeasurementProcess,
        batch_size: int | None = None,
    ) -> np.ndarray | np.float64 | tuple[np.float64, ...]:
        """Check the queued gates before adding analytical measurements."""
        if not callable(circuit):
            raise TypeError("circuit must be callable")

        with qml.tape.QuantumTape() as tape:
            result = circuit()

        if tape.measurements or any(
            isinstance(op, qml.ops.MidMeasure) for op in tape.operations
        ):
            raise ValueError("circuit must not include measurements")
        if result is not None and not any(result is op for op in tape.operations):
            raise TypeError("circuit must return None or a queued gate")
        if tape.batch_size != batch_size:
            raise ValueError("unexpected batched circuit size")
        for op in tape.operations:
            for wire in op.wires:
                self._validate_wire(wire)

        script = qml.tape.QuantumScript(tape.operations, measurements, shots=None)
        (value,) = qml.execute([script], self._device, interface=None, diff_method=None)
        self.measurement_batches += 1
        self.logical_evaluations += batch_size or 1
        self.observable_evaluations += (batch_size or 1) * sum(
            isinstance(m, qml.measurements.ExpectationMP) for m in measurements
        )
        return value
