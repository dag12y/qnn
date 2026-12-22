"""Run with uv run python examples/m1_quantum_basics.py."""

from functools import partial

import numpy as np
import pennylane as qml

from qnn.quantum import Circuit, QuantumBackend


def zero() -> None:
    """Leave the simulator in its initial state."""


def flip() -> None:
    qml.PauliX(wires=0)


def superposition() -> None:
    qml.Hadamard(wires=0)


def rotate(theta: float) -> None:
    qml.RY(theta, wires=0)


def bell() -> None:
    qml.Hadamard(wires=0)
    qml.CNOT(wires=[0, 1])


def demonstrate(
    backend: QuantumBackend, title: str, circuit: Circuit, prediction: str
) -> None:
    """Print the circuit and compare its predictions with exact simulation."""
    wires = range(backend.num_qubits)
    print(f"\n{title}")
    print(qml.draw(circuit, wire_order=wires, show_all_wires=True, decimals=4)())
    print(f"Expected     {prediction}")
    state = backend.state(circuit)
    probabilities = backend.probabilities(circuit)
    print("Basis    Amplitude    Probability")
    for index, (amplitude, probability) in enumerate(
        zip(state, probabilities, strict=True)
    ):
        bits = format(index, f"0{backend.num_qubits}b")
        label = f"|{bits}⟩"
        print(f"{label:<8} {np.real_if_close(amplitude):9.6f}    {probability:11.6f}")
    for wire in wires:
        print(f"⟨Z{wire}⟩ = {backend.expectation(circuit, 'Z', wire):.6f}")


def main() -> None:
    """Demonstrate independent preparations of one and two qubits."""
    single = QuantumBackend(1)
    demonstrate(single, "1. Zero state", zero, "|0⟩ has probability 1 and Z value +1.")
    demonstrate(single, "2. Bit flip", flip, "X|0⟩ = |1⟩, with Z value −1.")
    demonstrate(
        single,
        "3. Superposition",
        superposition,
        "H|0⟩ = (|0⟩ + |1⟩)/√2, so both probabilities are 1/2.",
    )
    demonstrate(
        single,
        "4. Y rotation by θ = π/3",
        partial(rotate, np.pi / 3),
        "P(1) = sin²(θ/2) = 1/4 and ⟨Z⟩ = cos(θ) = 1/2.",
    )
    demonstrate(
        QuantumBackend(2),
        "5. Bell state",
        bell,
        "CNOT maps |10⟩ to |11⟩, giving (|00⟩ + |11⟩)/√2. Both ⟨Z⟩ are zero.",
    )


if __name__ == "__main__":
    main()
