"""Analytic checks independent of PennyLane's state and gate implementations."""

import numpy as np
import pennylane as qml
import pytest
from numpy.testing import assert_allclose

from qnn.quantum import QuantumBackend

TOL = 1e-12


def zero() -> None:
    """Queue no gates."""


def bell() -> None:
    qml.Hadamard(0)
    qml.CNOT([0, 1])


def test_zero_state() -> None:
    backend = QuantumBackend(1)
    assert_allclose(backend.state(zero), [1, 0], atol=TOL, rtol=0)
    assert_allclose(backend.probabilities(zero), [1, 0], atol=TOL, rtol=0)
    assert backend.expectation(zero, "Z", 0) == pytest.approx(1, abs=TOL)


def test_x_gate_and_fresh_initialization() -> None:
    backend = QuantumBackend(1)

    def flip() -> None:
        qml.PauliX(0)

    assert_allclose(backend.state(flip), [0, 1], atol=TOL, rtol=0)
    assert_allclose(backend.probabilities(flip), [0, 1], atol=TOL, rtol=0)
    assert backend.expectation(flip, "Z", 0) == pytest.approx(-1, abs=TOL)
    assert_allclose(backend.state(zero), [1, 0], atol=TOL, rtol=0)


def test_hadamard_superposition() -> None:
    backend = QuantumBackend(1)

    def plus() -> None:
        qml.Hadamard(0)

    expected = np.array([1, 1]) / np.sqrt(2)
    assert_allclose(backend.state(plus), expected, atol=TOL, rtol=0)
    assert_allclose(backend.probabilities(plus), [0.5, 0.5], atol=TOL, rtol=0)
    assert backend.expectation(plus, "X", 0) == pytest.approx(1, abs=TOL)
    assert backend.expectation(plus, "Z", 0) == pytest.approx(0, abs=TOL)


def test_relative_phase_and_pauli_y() -> None:
    backend = QuantumBackend(1)

    def plus_i() -> None:
        qml.Hadamard(0)
        qml.S(0)

    expected = np.array([1, 1j]) / np.sqrt(2)
    assert_allclose(backend.state(plus_i), expected, atol=TOL, rtol=0)
    assert backend.expectation(plus_i, "Y", 0) == pytest.approx(1, abs=TOL)
    assert backend.expectation(plus_i, "X", 0) == pytest.approx(0, abs=TOL)


@pytest.mark.parametrize("theta", [0.0, np.pi / 3, -0.7, np.pi, 1.5 * np.pi])
def test_ry_rotation(theta: float) -> None:
    backend = QuantumBackend(1)

    def rotate() -> None:
        qml.RY(theta, wires=0)

    amplitudes = np.array([np.cos(theta / 2), np.sin(theta / 2)])
    assert_allclose(backend.state(rotate), amplitudes, atol=TOL, rtol=0)
    assert_allclose(backend.probabilities(rotate), amplitudes**2, atol=TOL, rtol=0)
    assert backend.expectation(rotate, "Z", 0) == pytest.approx(np.cos(theta), abs=TOL)
    assert backend.expectation(rotate, "X", 0) == pytest.approx(np.sin(theta), abs=TOL)


def test_bell_state() -> None:
    backend = QuantumBackend(2)
    expected = np.array([1, 0, 0, 1]) / np.sqrt(2)
    assert_allclose(backend.state(bell), expected, atol=TOL, rtol=0)
    assert_allclose(backend.probabilities(bell), [0.5, 0, 0, 0.5], atol=TOL, rtol=0)
    for wire in (0, 1):
        assert backend.expectation(bell, "Z", wire) == pytest.approx(0, abs=TOL)


def test_wire_order_and_idle_wires() -> None:
    backend = QuantumBackend(3)

    def flip_first() -> None:
        qml.PauliX(0)

    # Wire 0 is the leading bit, so |100⟩ is at index 4.
    expected = [0, 0, 0, 0, 1, 0, 0, 0]
    assert_allclose(backend.state(flip_first), expected, atol=TOL, rtol=0)
    assert_allclose(backend.probabilities(flip_first), expected, atol=TOL, rtol=0)
    assert backend.expectation(flip_first, "Z", 2) == pytest.approx(1, abs=TOL)


def test_normalization_and_born_rule() -> None:
    backend = QuantumBackend(2)

    def circuit() -> None:
        qml.RY(0.81, 0)
        qml.RX(-0.37, 1)
        qml.CNOT([1, 0])

    state = backend.state(circuit)
    probabilities = backend.probabilities(circuit)
    assert np.vdot(state, state) == pytest.approx(1, abs=TOL)
    assert probabilities.sum() == pytest.approx(1, abs=TOL)
    assert_allclose(probabilities, np.abs(state) ** 2, atol=TOL, rtol=0)


def test_exact_simulation_is_repeatable() -> None:
    backend = QuantumBackend(1)

    def circuit() -> None:
        qml.RY(0.713, 0)

    expected = np.sin(0.713 / 2) ** 2
    for _ in range(3):
        assert backend.probabilities(circuit)[1] == pytest.approx(expected, abs=TOL)
        assert backend.expectation(circuit, "Z", 0) == pytest.approx(
            1 - 2 * expected, abs=TOL
        )


@pytest.mark.parametrize("count", [0, -1])
def test_nonpositive_qubit_count(count: int) -> None:
    with pytest.raises(ValueError, match="num_qubits"):
        QuantumBackend(count)


@pytest.mark.parametrize("count", [True, 1.5, "2", None])
def test_invalid_qubit_count_type(count: object) -> None:
    with pytest.raises(TypeError, match="num_qubits"):
        QuantumBackend(count)


@pytest.mark.parametrize("wire", [-1, 2])
def test_out_of_range_wire(wire: int) -> None:
    backend = QuantumBackend(2)
    with pytest.raises(ValueError, match="wire"):
        backend.expectation(zero, "Z", wire)
    with pytest.raises(ValueError, match="wire"):
        backend.state(lambda: qml.CNOT([0, wire]))


@pytest.mark.parametrize("wire", [True, 0.5, "0"])
def test_invalid_wire_type(wire: object) -> None:
    backend = QuantumBackend(2)
    with pytest.raises(TypeError, match="wire"):
        backend.expectation(zero, "Z", wire)
    with pytest.raises(TypeError, match="wire"):
        backend.probabilities(lambda: qml.PauliX(wire))


def test_unsupported_observable() -> None:
    backend = QuantumBackend(1)
    with pytest.raises(ValueError, match="observable"):
        backend.expectation(zero, "H", 0)
    with pytest.raises(TypeError, match="observable"):
        backend.expectation(zero, None, 0)


def test_invalid_circuit_inputs() -> None:
    backend = QuantumBackend(1)
    with pytest.raises(TypeError, match="callable"):
        backend.state(None)
    with pytest.raises(TypeError, match="return"):
        backend.state(lambda: 42)
    with pytest.raises(ValueError, match="batched"):
        backend.state(lambda: qml.RY(np.array([0.0, 1.0]), 0))


def test_circuit_cannot_supply_measurements() -> None:
    backend = QuantumBackend(1)
    with pytest.raises(ValueError, match="measurements"):
        backend.state(lambda: qml.probs(wires=0))
    with pytest.raises(ValueError, match="measurements"):
        backend.state(lambda: qml.measure(0))


def test_returned_gate_must_be_queued_during_execution() -> None:
    backend = QuantumBackend(1)
    external_gate = qml.PauliX(0)
    with pytest.raises(TypeError, match="queued gate"):
        backend.state(lambda: external_gate)
    assert_allclose(backend.state(lambda: qml.PauliX(0)), [0, 1], atol=TOL, rtol=0)
