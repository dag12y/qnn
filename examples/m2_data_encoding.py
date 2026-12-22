"""Run with uv run python examples/m2_data_encoding.py."""

from functools import partial

import numpy as np
import pennylane as qml

from qnn.quantum import (
    Circuit,
    QuantumBackend,
    amplitude_encode,
    angle_encode,
    basis_encode,
)


def show(backend: QuantumBackend, circuit: Circuit, prediction: str) -> None:
    """Display vectors in binary order, followed by per-wire expectations."""
    wires = range(backend.num_qubits)
    print(f"\n{prediction}")
    print(qml.draw(circuit, wire_order=wires, show_all_wires=True, decimals=4)())
    state = backend.state(circuit)
    probabilities = backend.probabilities(circuit)
    with np.printoptions(precision=6, suppress=True):
        print("Amplitudes   ", np.real_if_close(state))
        print("Probabilities", probabilities)
        for axis in ("X", "Y", "Z"):
            means = np.array([backend.expectation(circuit, axis, w) for w in wires])
            print(f"⟨{axis}⟩ by wire  ", means)


def main() -> None:
    """Predict and simulate six examples of classical data encoding."""
    one = QuantumBackend(1)
    two = QuantumBackend(2)
    print("Basis indices follow binary order, with wire 0 on the left.")

    print("\n1. Basis encoding of [1, 0, 1]")
    print("The I symbol marks the unchanged middle bit, even when drawn across wires.")
    show(
        QuantumBackend(3),
        partial(basis_encode, [1, 0, 1], wires=[0, 1, 2]),
        "Flip wires 0 and 2. Only |101⟩ (index 5) has probability 1.",
    )

    print("\n2. RY on |0⟩ gives [cos(θ/2), sin(θ/2)]")
    for theta, prediction in [
        (0, "θ = 0 leaves |0⟩ unchanged."),
        (np.pi / 2, "θ = π/2 gives equal amplitudes 1/√2."),
        (np.pi, "θ = π gives |1⟩."),
    ]:
        show(one, partial(angle_encode, [theta], [0]), prediction)

    print("\n3. Two features [π/3, π/2] on separate wires")
    show(
        two,
        partial(angle_encode, [np.pi / 3, np.pi / 2], [0, 1]),
        "Multiply local probabilities [3/4, 1/4] and [1/2, 1/2] to get [3, 3, 1, 1]/8.",
    )

    print("\n4. Amplitude encoding of [1, 2, 3, 4]")
    show(
        two,
        partial(amplitude_encode, [1, 2, 3, 4], [0, 1]),
        "Divide by √30. Squaring the amplitudes gives [1, 4, 9, 16]/30.",
    )

    print("\n5. Explicit zero-padding of [1, -2, 2]")
    show(
        two,
        partial(amplitude_encode, [1, -2, 2], [0, 1], pad=True),
        "The state is [1, -2, 2, 0]/3. The padded |11⟩ has zero probability.",
    )

    print("\n6. Same feature π/2, different axes and scales")
    for axis, scale, prediction in [
        ("RX", 1, "The second amplitude is −i/√2, giving ⟨Y⟩ = −1."),
        ("RY", 1, "Both amplitudes are real and equal, giving ⟨X⟩ = 1."),
        ("RZ", 1, "Only the global phase changes to exp(−iπ/4). P(0) remains 1."),
        ("RY", 2, "Doubling the angle gives π, so P(1) becomes 1."),
    ]:
        circuit = partial(angle_encode, [np.pi / 2], [0], rotation=axis, scale=scale)
        show(one, circuit, f"{axis}, scale {scale}. {prediction}")


if __name__ == "__main__":
    main()
