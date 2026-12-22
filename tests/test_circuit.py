"""Forward execution against independent matrix and basis-state predictions."""

from functools import partial

import numpy as np
import pennylane as qml
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.quantum import (
    QuantumBackend,
    VariationalCircuit,
    amplitude_encode,
    angle_encode,
    basis_encode,
)

TOL = 1e-12


def test_parameter_layout_and_unique_gate_mapping() -> None:
    circuit = VariationalCircuit(
        5, 2, wires=[4, 0, 2], rotations=("RY", "RX", "RY"), entanglement="ring"
    )
    assert circuit.parameter_shape == (2, 3, 3)
    assert circuit.parameter_count == 18
    # Distinct sentinels expose omissions, accidental sharing and permutations.
    params = np.arange(1, 19, dtype=float).reshape(2, 3, 3) / 20
    with qml.tape.QuantumTape() as tape:
        circuit.build(params)()

    assert len(tape.operations) == 24
    for layer in range(2):
        block = tape.operations[12 * layer : 12 * (layer + 1)]
        for j, wire in enumerate((4, 0, 2)):
            for k, axis in enumerate(("RY", "RX", "RY")):
                op = block[3 * j + k]
                assert (op.name, tuple(op.wires)) == (axis, (wire,))
                assert len(op.data) == 1
                assert op.data[0] == pytest.approx(params[layer, j, k], abs=TOL)
        assert [(op.name, tuple(op.wires)) for op in block[9:]] == [
            ("CNOT", (4, 0)),
            ("CNOT", (0, 2)),
            ("CNOT", (2, 4)),
        ]


def test_four_qubits_default_shape_and_count() -> None:
    model = VariationalCircuit(4, 2)
    assert model.parameter_shape == (2, 4, 3)
    assert model.parameter_count == 24


def test_built_circuit_keeps_its_bound_values() -> None:
    model = VariationalCircuit(1, encoder=angle_encode, rotations=["RY"])
    params = np.array([[[np.pi / 3]]])
    features = np.array([np.pi / 6])
    circuit = model.build(params, features)
    params.fill(0)
    features.fill(0)
    expected = np.array([1, 1]) / np.sqrt(2)
    assert_allclose(model.backend.state(circuit), expected, atol=TOL, rtol=0)
    assert_allclose(model.state(params, features), [1, 0], atol=TOL, rtol=0)


def test_identity_on_nontrivial_input_with_zero_angles() -> None:
    model = VariationalCircuit(2, 3, encoder=amplitude_encode, entanglement=None)
    features = np.array([1, 2j, -2, 0])
    state = model.state(np.zeros(model.parameter_shape), features)
    assert_allclose(state, features / 3, atol=TOL, rtol=0)


def test_ry_cnot_bell_and_backend_interoperability() -> None:
    model = VariationalCircuit(2, rotations=["RY"])
    params = [[[np.pi / 2], [0]]]
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    assert_allclose(model.state(params), bell, atol=TOL, rtol=0)
    assert_allclose(model.probabilities(params), [0.5, 0, 0, 0.5], atol=TOL, rtol=0)
    backend = QuantumBackend(2)
    assert_allclose(backend.state(model.build(params)), bell, atol=TOL, rtol=0)


def local_matrix(angles: np.ndarray) -> np.ndarray:
    """Multiply matrices explicitly, with the earliest gate on the right."""
    x, y, z = angles / 2
    rx = np.array([[np.cos(x), -1j * np.sin(x)], [-1j * np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), -np.sin(y)], [np.sin(y), np.cos(y)]])
    rz = np.diag([np.exp(-1j * z), np.exp(1j * z)])
    return rz @ ry @ rx


@pytest.mark.parametrize(
    ("gate", "matrix"),
    [
        ("CNOT", np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])),
        ("CZ", np.diag([1, 1, 1, -1])),
    ],
)
def test_two_layers_against_explicit_matrices(gate, matrix) -> None:
    model = VariationalCircuit(2, 2, entangling_gate=gate)
    params = np.array(
        [
            [[0.42, -0.38, 0.71], [0.8, -0.6, 0.14]],
            [[-0.21, 1.2, 0.1], [0.57, 0.2, -0.61]],
        ]
    )
    expected = np.array([1, 0, 0, 0])
    for first, second in params:
        expected = (
            matrix @ np.kron(local_matrix(first), local_matrix(second)) @ expected
        )
    assert_allclose(model.state(params), expected, atol=TOL, rtol=0)
    assert_allclose(
        model.probabilities(params), np.abs(expected) ** 2, atol=TOL, rtol=0
    )


def test_one_encoding_per_call_and_ordered_measurements() -> None:
    calls = []

    def encode(features, wires) -> None:
        calls.append(tuple(wires))
        angle_encode(features, wires)

    model = VariationalCircuit(
        3, 2, wires=[2, 0], rotations=["RY"], entanglement="none", encoder=encode
    )
    params = np.array([[[np.pi / 6], [0]], [[np.pi / 6], [np.pi / 2]]])
    features = np.array([np.pi / 6, np.pi / 2])
    outputs = [("Z", 0), ("X", 2), ("Y", 0), ("Z", 1), ("Z", 0)]
    # Wire 0 reaches |1⟩, wire 2 reaches |+⟩, and wire 1 stays idle.
    values = model.expectations(params, outputs, features)
    assert calls == [(2, 0)]
    assert_allclose(values, [-1, 1, 0, 1, -1], atol=TOL, rtol=0)
    assert model.expectations(params, [("Z", 0)], features).shape == (1,)
    expected = np.array([0, 0, 0, 0, 1, 1, 0, 0]) / np.sqrt(2)
    assert_allclose(model.state(params, features), expected, atol=TOL, rtol=0)


@pytest.mark.parametrize(
    ("encoder", "features", "expected"),
    [
        (basis_encode, [1, 0], [0, 0, 0, 1]),
        (
            partial(angle_encode, scale=2),
            [np.pi / 4, 0],
            np.array([1, 0, 0, 1]) / np.sqrt(2),
        ),
        (
            partial(amplitude_encode, pad=True),
            [1, 2j, -2],
            np.array([1, 2j, 0, -2]) / 3,
        ),
    ],
)
def test_encoders_repeated_execution_and_readonly_inputs(
    encoder, features, expected
) -> None:
    model = VariationalCircuit(2, encoder=encoder)
    params = np.zeros(model.parameter_shape)
    data = np.array(features)
    data.flags.writeable = False
    params.flags.writeable = False
    assert_allclose(model.state(params, data), expected, atol=TOL, rtol=0)
    different = np.full(model.parameter_shape, 0.7)
    assert not np.allclose(model.state(different, data), expected)
    assert_allclose(model.state(params, data), expected, atol=TOL, rtol=0)
    assert_array_equal(data, features)
    assert_array_equal(params, np.zeros(model.parameter_shape))
    assert_array_equal(different, np.full(model.parameter_shape, 0.7))


def test_draw_includes_encoding_and_ordered_rotations() -> None:
    model = VariationalCircuit(1, encoder=angle_encode, rotations=["RZ", "RX"])
    diagram = model.draw([[[0.2, 0.3]]], [0.1])
    assert diagram.index("RY") < diagram.index("RZ") < diagram.index("RX")


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"num_qubits": 0}, ValueError),
        ({"num_qubits": True}, TypeError),
        ({"num_layers": 0}, ValueError),
        ({"num_layers": -1}, ValueError),
        ({"num_layers": 2.5}, TypeError),
        ({"num_layers": True}, TypeError),
        ({"wires": [0, 2]}, ValueError),
        ({"wires": [True]}, TypeError),
        ({"encoder": "angle"}, TypeError),
    ],
)
def test_invalid_configuration(options, error) -> None:
    with pytest.raises(error):
        VariationalCircuit(**{"num_qubits": 2, **options})


@pytest.mark.parametrize("shape", [(6,), (2, 3), (1, 3, 2), (2, 2, 3), (1, 1, 3)])
def test_reject_parameter_reshaping_and_broadcasting(shape) -> None:
    with pytest.raises(ValueError, match="shape"):
        VariationalCircuit(2).state(np.zeros(shape))


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
def test_nonfinite_parameters(bad) -> None:
    with pytest.raises(ValueError, match="finite"):
        VariationalCircuit(1).build([[[0, 0, bad]]])


@pytest.mark.parametrize("bad", [1j, "1", True])
def test_invalid_parameter_types(bad) -> None:
    with pytest.raises(TypeError, match="real"):
        VariationalCircuit(1, rotations=["RY"]).build([[[bad]]])


def test_encoding_requires_features_and_encoder_together() -> None:
    params = np.zeros((1, 1, 3))
    with pytest.raises(ValueError, match="features"):
        VariationalCircuit(1).state(params, [0])
    model = VariationalCircuit(1, encoder=angle_encode)
    with pytest.raises(ValueError, match="features"):
        model.state(params)
    with pytest.raises(ValueError, match="finite"):
        model.state(params, [np.nan])


@pytest.mark.parametrize(
    "outputs", [[], ["Z"], [("X",)], [("Z", 2)], [("H", 0)], {("Z", 0)}]
)
def test_invalid_measurements(outputs) -> None:
    with pytest.raises(ValueError):
        VariationalCircuit(1).expectations(np.zeros((1, 1, 3)), outputs)
