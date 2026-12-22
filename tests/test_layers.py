"""Check the explicit gate schedule and independently predicted layer states."""

from functools import partial

import numpy as np
import pennylane as qml
import pytest
from numpy.testing import assert_allclose

from qnn.quantum import QuantumBackend, VariationalLayer, entanglement_edges

TOL = 1e-12


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        (None, ()),
        ("none", ()),
        ("linear", ((3, 0), (0, 5), (5, 1))),
        ("ring", ((3, 0), (0, 5), (5, 1), (1, 3))),
        ("full", ((3, 0), (3, 5), (3, 1), (0, 5), (0, 1), (5, 1))),
    ],
)
def test_ordered_edges(pattern, expected) -> None:
    assert entanglement_edges([3, 0, 5, 1], pattern) == expected


@pytest.mark.parametrize("pattern", ["none", "linear", "ring", "full"])
def test_small_registers(pattern) -> None:
    assert entanglement_edges([3], pattern) == ()
    expected = () if pattern == "none" else ((3, 0),)
    assert entanglement_edges([3, 0], pattern) == expected


@pytest.mark.parametrize("gate", ["CNOT", "CZ"])
def test_default_rotation_order_then_entanglers(gate) -> None:
    layer = VariationalLayer([2, 0, 1], entangling_gate=gate)
    with qml.tape.QuantumTape() as tape:
        layer.apply(np.arange(9).reshape(3, 3))
    expected = [(name, (w,)) for w in (2, 0, 1) for name in ("RX", "RY", "RZ")]
    expected += [(gate, (2, 0)), (gate, (0, 1))]
    assert [(op.name, tuple(op.wires)) for op in tape.operations] == expected


@pytest.mark.parametrize(
    ("axis", "expected"),
    [
        ("RX", [np.sqrt(3) / 2, -0.5j]),
        ("RY", [np.sqrt(3) / 2, 0.5]),
        ("RZ", [np.exp(-1j * np.pi / 6), 0]),
    ],
)
def test_single_rotation(axis, expected) -> None:
    layer = VariationalLayer([0], rotations=[axis])
    state = QuantumBackend(1).state(partial(layer.apply, [[np.pi / 3]]))
    assert_allclose(state, expected, atol=TOL, rtol=0)


def test_reversed_nonconsecutive_control_and_idle_wire() -> None:
    layer = VariationalLayer([2, 0], rotations=("RY",))
    # X-like rotation on wire 2 controls the flip of wire 0, giving |101⟩.
    state = QuantumBackend(3).state(partial(layer.apply, [[np.pi], [0.0]]))
    assert_allclose(state, np.eye(8)[5], atol=TOL, rtol=0)


@pytest.mark.parametrize(
    "options",
    [
        {"rotations": []},
        {"rotations": ["RX", "H"]},
        {"entanglement": "tree"},
        {"entangling_gate": "SWAP"},
    ],
)
def test_invalid_architecture(options) -> None:
    with pytest.raises(ValueError):
        VariationalLayer([0, 1], **options)


def test_layer_requires_ordered_gate_names() -> None:
    for invalid in ("RY", {"RX", "RY"}, None):
        with pytest.raises(TypeError, match="rotations"):
            VariationalLayer([0], rotations=invalid)


@pytest.mark.parametrize("wires", [[], [0, 0], [-1, 0]])
def test_invalid_wires(wires) -> None:
    with pytest.raises(ValueError, match="wire"):
        VariationalLayer(wires)


def test_layer_validates_all_angles_before_queuing() -> None:
    layer = VariationalLayer([0, 1], rotations=["RX"])
    with qml.tape.QuantumTape() as tape:
        with pytest.raises(ValueError, match="shape"):
            layer.apply([0, 0])
        with pytest.raises(ValueError, match="finite"):
            layer.apply([[0], [np.nan]])
    assert not tape.operations
