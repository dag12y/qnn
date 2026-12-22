"""Phase-sensitive state checks, products and fixed M3 integration."""

from functools import partial

import numpy as np
import pennylane as qml
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.data import Preprocessor
from qnn.differentiation import check_gradients
from qnn.learning import (
    Adam,
    QNNRegressor,
    RegressorConfig,
    Trainer,
    load_checkpoint,
    save_checkpoint,
)
from qnn.quantum import (
    QuantumBackend,
    VariationalCircuit,
    angle_encode,
    bloch_encode,
    parallel_bloch_encode,
    spherical_angle_encode,
)


def assert_same_ray(state, reference):
    overlap = np.vdot(reference, state)
    assert_allclose(abs(overlap), 1, rtol=0, atol=1e-14)
    assert_allclose(state, reference * overlap, rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    "theta,phi,state",
    [
        (0, 2.6, [1, 0]),
        (np.pi, -0.3, [0, 1]),
        (np.pi / 2, 0, np.array([1, 1]) / np.sqrt(2)),
        (np.pi / 2, np.pi / 2, np.array([1, 1j]) / np.sqrt(2)),
        (np.pi / 2, 3 * np.pi / 2, np.array([1, -1j]) / np.sqrt(2)),
    ],
)
def test_single_copy_and_periodicity(theta, phi, state):
    backend = QuantumBackend(1)
    for angle in [phi, phi - 4 * np.pi]:
        call = partial(bloch_encode, [theta, angle], [0])
        assert_same_ray(backend.state(call), np.asarray(state))
        assert_allclose(
            backend.expectations(call, [(axis, 0) for axis in "XYZ"]),
            [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)],
            atol=1e-14,
        )


@pytest.mark.parametrize("n", [1, 2, 3])
def test_independent_tensor_product_and_marginals(n):
    theta, phi = 1.25, 4.7
    point = np.array([theta, phi])
    xyz = [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    psi = np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)])
    ref = np.array([1.0])
    for _ in range(n):
        ref = np.kron(ref, psi)
    backend = QuantumBackend(n)
    call = partial(parallel_bloch_encode, point, range(n), copies=n)
    actual = backend.state(call)
    assert_same_ray(actual, ref)
    assert_allclose(actual, np.exp(-1j * n * phi / 2) * ref, atol=1e-14)
    observables = [(axis, i) for i in range(n) for axis in "XYZ"]
    assert_allclose(
        backend.expectations(call, observables), np.tile(xyz, n), atol=1e-14
    )
    assert_array_equal(point, [theta, phi])


def test_ordered_nonconsecutive_copies_and_products():
    point = np.array([2.0, -3.0, 6.0]) / 7
    before = point.copy()
    call = partial(parallel_bloch_encode, point, [3, 0], coordinates="cartesian")
    with qml.tape.QuantumTape() as tape:
        call()
    assert [(op.name, tuple(op.wires)) for op in tape.operations] == [
        ("RY", (3,)),
        ("RZ", (3,)),
        ("RY", (0,)),
        ("RZ", (0,)),
    ]
    backend = QuantumBackend(4)
    assert_allclose(
        backend.expectations(call, [("Z", 2), ("Z", 1)]), [1, 1], atol=1e-14
    )
    for i, a in enumerate("XYZ"):
        for j, b in enumerate("XYZ"):
            assert_allclose(
                backend.pauli_product(call, [(a, 3), (b, 0)]),
                point[i] * point[j],
                atol=1e-14,
            )
    assert_array_equal(point, before)


def test_separate_angle_encoding_and_pole_ambiguity():
    pair = QuantumBackend(2)
    angles = [0.4, 2.1]
    assert_allclose(
        pair.state(partial(spherical_angle_encode, angles, [1, 0])),
        pair.state(partial(angle_encode, angles, [1, 0])),
        atol=1e-14,
    )
    single = QuantumBackend(1)
    for theta in (0, np.pi):
        a, b = [theta, 0], [theta, np.pi]
        assert_same_ray(
            single.state(partial(bloch_encode, a, [0])),
            single.state(partial(bloch_encode, b, [0])),
        )
        for point, z in ((a, 1), (b, -1)):
            assert_allclose(
                pair.expectation(
                    partial(spherical_angle_encode, point, [1, 0]), "Z", 0
                ),
                z,
                atol=1e-14,
            )


@pytest.mark.parametrize(
    "point,wires,options",
    [
        ([0.2, 0.3], [], {}),
        ([0.2, 0.3], [0, 0], {}),
        ([0.2, 0.3], [-1], {}),
        ([0.2, 0.3], [True], {}),
        ([0.2, 0.3], [0], dict(copies=True)),
        ([0.2, 0.3], [0], dict(copies=0)),
        ([0.2, 0.3], [0], dict(copies=2)),
        ([0.2, 0.3], [0], dict(copies=1.0)),
        ([0.2, 0.3], [1], dict(coordinates="bad")),
        ([0, 0, 0], [0], dict(coordinates="cartesian")),
        ([1, 2, 3], [0], dict(coordinates="cartesian")),
        ([-0.5, 0], [0], {}),
        ([4, 0], [0], {}),
        ([0.3, np.inf], [0], {}),
        ([np.nan, 0.2], [1], {}),
        ([0.2], [0], {}),
        ([[0.2, 0.3]], [0], {}),
    ],
)
def test_invalid_preparation(point, wires, options):
    with pytest.raises((TypeError, ValueError)):
        parallel_bloch_encode(point, wires, **options)


def test_width_constraints():
    with pytest.raises(ValueError):
        bloch_encode([1, 2], [0, 1])
    with pytest.raises(ValueError):
        spherical_angle_encode([1, 2], [0])
    with pytest.raises(ValueError):
        QuantumBackend(1).state(partial(bloch_encode, [1, 2], [1]))


@pytest.mark.parametrize(
    "factors",
    [
        [],
        [("X", 0), ("Z", 0)],
        [("I", 0)],
        [("Z", -1)],
        [("Z", 2)],
        [("Z", True)],
        ["XY"],
    ],
)
def test_bad_measurements(factors):
    with pytest.raises((ValueError, TypeError)):
        QuantumBackend(2).pauli_product(lambda: None, factors)


def test_asymmetric_pauli_product():
    backend = QuantumBackend(2)

    def circuit():
        qml.Hadamard(1)

    assert_allclose(backend.pauli_product(circuit, [("X", 1), ("Z", 0)]), 1)
    assert_allclose(backend.pauli_product(circuit, [("X", 0), ("Z", 1)]), 0, atol=1e-14)
    assert_allclose(backend.pauli_product(circuit, [("X", 1)]), 1)


def test_m3_parameter_order_after_fixed_encoding():
    circuit = VariationalCircuit(4, 2, wires=[3, 1, 0], encoder=parallel_bloch_encode)
    assert circuit.parameter_shape == (2, 3, 3)
    params = np.arange(18).reshape(circuit.parameter_shape) / 20
    with qml.tape.QuantumTape() as tape:
        circuit.build(params, [1.0, 2.0])()
    assert [op.name for op in tape.operations[:6]] == ["RY", "RZ"] * 3
    rotations = [op for op in tape.operations[6:] if op.name != "CNOT"]
    assert [op.name for op in rotations] == ["RX", "RY", "RZ"] * 6
    assert [op.wires[0] for op in rotations] == [3, 3, 3, 1, 1, 1, 0, 0, 0] * 2
    assert_allclose([op.data[0] for op in rotations], params.ravel())


@pytest.mark.parametrize(
    "name,n,sample",
    [
        ("bloch", 1, [0.8, 2.4]),
        ("bloch", 2, [1.2, 2.4]),
        ("bloch", 3, [0.4, 1.3]),
        ("bloch_cartesian", 2, [0.6, 0.0, 0.8]),
        ("spherical_angle", 2, [0.7, 1.2]),
    ],
)
def test_prediction_gradient_and_checkpoint(tmp_path, name, n, sample):
    cfg = RegressorConfig(n, rotations=("RX", "RY", "RZ"), encoding=name, wire=n - 1)
    params = np.linspace(-0.7, 0.9, 3 * n).reshape(cfg.parameter_shape)
    model = QNNRegressor(cfg, params)
    assert model.circuit.parameter_count == 3 * n
    x = np.array([sample, sample])
    report = check_gradients(
        model.circuit, params, model.observables, x[0], atol=1e-9, rtol=0
    )
    assert report.passed and report.shift_evaluations == 6 * n
    assert_allclose(model.predict(x), [model.forward(sample)] * 2, atol=1e-14)
    path = tmp_path / "fixed.npz"
    save_checkpoint(path, Trainer(model, Adam()))
    saved = load_checkpoint(path).trainer
    assert saved.optimizer.steps == 0 and saved.model.config == cfg
    assert_array_equal(saved.model.predict(x), model.predict(x))
    assert_array_equal(x, [sample, sample])


@pytest.mark.parametrize("encoding", ["bloch", "bloch_cartesian", "spherical_angle"])
def test_forbid_geometry_changing_transforms(encoding):
    cfg = RegressorConfig(2, encoding=encoding)
    with pytest.raises(ValueError):
        QNNRegressor(
            cfg, np.zeros(cfg.parameter_shape), preprocessing=Preprocessor.fit([[1, 2]])
        )
    with pytest.raises(ValueError):
        RegressorConfig(2, encoding=encoding, angle_axis="RX")
    with pytest.raises(ValueError):
        RegressorConfig(3, encoding="spherical_angle")
