"""Compare M2 circuits on the M1 backend with independent analytical states."""

from collections.abc import Callable, Sequence
from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import ArrayLike

from qnn.quantum import QuantumBackend, amplitude_encode, angle_encode, basis_encode

TOL = 1e-12
type Encoder = Callable[[ArrayLike, Sequence[int]], None]


@pytest.mark.parametrize("index", range(4))
def test_all_two_bit_states(index: int) -> None:
    bits = [index // 2, index % 2]
    circuit = partial(basis_encode, bits, [0, 1])
    backend = QuantumBackend(2)
    expected = np.eye(4)[index]
    assert_allclose(backend.state(circuit), expected, atol=TOL, rtol=0)
    assert_allclose(backend.probabilities(circuit), expected, atol=TOL, rtol=0)


def test_basis_wire_order_and_idle_qubit() -> None:
    backend = QuantumBackend(3)
    circuit = partial(basis_encode, [1, 0], wires=[2, 0])
    # The first bit goes on wire 2, giving |001⟩.
    assert_allclose(backend.state(circuit), np.eye(8)[1], atol=TOL, rtol=0)
    assert backend.expectation(circuit, "Z", 1) == pytest.approx(1, abs=TOL)


@pytest.mark.parametrize(
    ("rotation", "expected", "xyz"),
    [
        ("RX", np.array([1, -1j]) / np.sqrt(2), [0, -1, 0]),
        ("RY", np.array([1, 1]) / np.sqrt(2), [1, 0, 0]),
        ("RZ", [np.exp(-1j * np.pi / 4), 0], [0, 0, 1]),
    ],
)
def test_rotation_axes(rotation: str, expected: ArrayLike, xyz: list[int]) -> None:
    backend = QuantumBackend(1)
    circuit = partial(angle_encode, [np.pi / 2], [0], rotation=rotation)
    assert_allclose(backend.state(circuit), expected, atol=TOL, rtol=0)
    assert_allclose(
        backend.probabilities(circuit), np.abs(expected) ** 2, atol=TOL, rtol=0
    )
    actual = [backend.expectation(circuit, axis, 0) for axis in "XYZ"]
    assert_allclose(actual, xyz, atol=TOL, rtol=0)


@pytest.mark.parametrize("feature", [0.0, np.pi / 2, np.pi, -0.37, 7.2])
def test_default_ry(feature: float) -> None:
    backend = QuantumBackend(1)
    circuit = partial(angle_encode, [feature], [0])
    expected = np.array([np.cos(feature / 2), np.sin(feature / 2)])
    assert_allclose(backend.state(circuit), expected, atol=TOL, rtol=0)
    assert_allclose(backend.probabilities(circuit), expected**2, atol=TOL, rtol=0)
    assert backend.expectation(circuit, "Z", 0) == pytest.approx(
        np.cos(feature), abs=TOL
    )


@pytest.mark.parametrize("scale", [0.0, -2.0, 0.5, 3.0])
def test_explicit_scaling(scale: float) -> None:
    circuit = partial(angle_encode, [np.pi / 3], [0], scale=scale)
    half_angle = scale * np.pi / 6
    expected = [np.cos(half_angle), np.sin(half_angle)]
    assert_allclose(QuantumBackend(1).state(circuit), expected, atol=TOL, rtol=0)


def test_angle_tensor_product_with_reordered_wires() -> None:
    backend = QuantumBackend(3)
    circuit = partial(angle_encode, [np.pi / 3, -np.pi / 2], wires=np.array([2, 0]))
    first = np.array([1, -1]) / np.sqrt(2)
    idle = [1, 0]
    last = np.array([np.sqrt(3), 1]) / 2
    expected = np.kron(np.kron(first, idle), last)
    assert_allclose(backend.state(circuit), expected, atol=TOL, rtol=0)
    assert_allclose(backend.probabilities(circuit), expected**2, atol=TOL, rtol=0)
    assert backend.expectation(circuit, "Z", 1) == pytest.approx(1, abs=TOL)


def test_amplitude_normalization() -> None:
    backend = QuantumBackend(2)
    circuit = partial(amplitude_encode, [1, 2, 3, 4], [0, 1])
    expected = np.array([1, 2, 3, 4]) / np.sqrt(30)
    assert_allclose(backend.state(circuit), expected, atol=TOL, rtol=0)
    probabilities = np.array([1, 4, 9, 16]) / 30
    assert_allclose(backend.probabilities(circuit), probabilities, atol=TOL, rtol=0)
    assert backend.expectation(circuit, "Z", 0) == pytest.approx(-2 / 3, abs=TOL)
    assert backend.expectation(circuit, "Z", 1) == pytest.approx(-1 / 3, abs=TOL)


def test_zero_padding() -> None:
    circuit = partial(amplitude_encode, [1, -2, 2], [0, 1], pad=True)
    expected = np.array([1, -2, 2, 0]) / 3
    assert_allclose(QuantumBackend(2).state(circuit), expected, atol=TOL, rtol=0)


def test_complex_amplitudes_reordered_wires_and_idle_qubit() -> None:
    circuit = partial(amplitude_encode, [1j, 2, -1, 1 + 1j], [2, 0])
    # Local 00, 01, 10, 11 occupy global 000, 100, 001, 101.
    expected = np.array([1j, -1, 0, 0, 2, 1 + 1j, 0, 0]) / np.sqrt(8)
    backend = QuantumBackend(3)
    assert_allclose(backend.state(circuit), expected, atol=TOL, rtol=0)
    assert_allclose(
        backend.probabilities(circuit), np.abs(expected) ** 2, atol=TOL, rtol=0
    )
    assert backend.expectation(circuit, "Z", 1) == pytest.approx(1, abs=TOL)


@pytest.mark.parametrize("size", [1e-250, 1e250])
def test_amplitude_norm_at_extreme_scales(size: float) -> None:
    circuit = partial(amplitude_encode, [size, -1j * size], [0])
    expected = np.array([1, -1j]) / np.sqrt(2)
    assert_allclose(QuantumBackend(1).state(circuit), expected, atol=TOL, rtol=0)


@pytest.mark.parametrize(
    ("encoder", "data"),
    [
        (basis_encode, [1, 0]),
        (partial(angle_encode, scale=-3), [0.25, -0.75]),
        (partial(amplitude_encode, pad=True), [1.0, 3.0, -2.0]),
        (amplitude_encode, [1j, 2, -3j, 4]),
    ],
)
def test_repeatability_and_input_preservation(encoder: Encoder, data: list) -> None:
    backend = QuantumBackend(2)
    features = np.array(data)
    wires = np.array([1, 0])
    originals = features.copy(), wires.copy()
    circuit = partial(encoder, features, wires)
    first = backend.state(circuit)
    assert_allclose(backend.state(circuit), first, atol=TOL, rtol=0)
    assert_array_equal(features, originals[0])
    assert_array_equal(wires, originals[1])


@pytest.mark.parametrize("encoder", [basis_encode, angle_encode, amplitude_encode])
def test_invalid_vectors(encoder: Encoder) -> None:
    for data in ([], 1, [[0, 1]], [[0], [1]]):
        with pytest.raises(ValueError, match="vector"):
            encoder(data, [0, 1])
    with pytest.raises(TypeError, match="numeric"):
        encoder(["0", "1"], [0, 1])
    for invalid in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite"):
            encoder([0, invalid], [0, 1])


@pytest.mark.parametrize("encoder", [basis_encode, angle_encode, amplitude_encode])
def test_invalid_wires(encoder: Encoder) -> None:
    for wires in ([], [1, 1], [-1, 0]):
        with pytest.raises(ValueError, match="wire"):
            encoder([1, 0], wires)
    for wires in (None, {0, 1}, ["0", 1], [0, 1.0], [0, True]):
        with pytest.raises(TypeError, match="wire"):
            encoder([1, 0], wires)


@pytest.mark.parametrize(
    "circuit",
    [
        partial(basis_encode, [0], [2]),
        partial(basis_encode, [1], [2]),
        partial(angle_encode, [0], [2]),
        partial(amplitude_encode, [1, 0], [2]),
    ],
)
def test_backend_enforces_wire_bounds(circuit: Callable[[], None]) -> None:
    with pytest.raises(ValueError, match="wire 2"):
        QuantumBackend(2).state(circuit)


@pytest.mark.parametrize("encoder", [basis_encode, angle_encode])
def test_one_value_per_wire(encoder: Encoder) -> None:
    with pytest.raises(ValueError, match="per wire"):
        encoder([1], [0, 1])
    with pytest.raises(ValueError, match="per wire"):
        encoder([1, 0], [0])


@pytest.mark.parametrize("value", [-1, 0.5, 2, 1j])
def test_nonbinary_basis(value: complex) -> None:
    with pytest.raises(ValueError, match="binary"):
        basis_encode([value], [0])


@pytest.mark.parametrize("rotation", ["X", "rx", "H", None])
def test_invalid_rotation(rotation: object) -> None:
    with pytest.raises(ValueError, match="rotation"):
        angle_encode([0], [0], rotation=rotation)


def test_invalid_angles_and_scales() -> None:
    with pytest.raises(TypeError, match="real"):
        angle_encode([1 + 1j], [0])
    for scale in (True, "3", 1j, [2]):
        with pytest.raises(TypeError, match="scale"):
            angle_encode([1], [0], scale=scale)
    for scale in (np.inf, -np.inf, np.nan):
        with pytest.raises(ValueError, match="finite"):
            angle_encode([1], [0], scale=scale)
    with pytest.raises(ValueError, match="finite"):
        angle_encode([1e308], [0], scale=2)


def test_amplitude_dimensions_and_padding_policy() -> None:
    with pytest.raises(ValueError, match="pad=True"):
        amplitude_encode([1, 2, 3], [0, 1])
    for pad in (True, False):
        with pytest.raises(ValueError, match="too many"):
            amplitude_encode([1, 2, 3], [0], pad=pad)
    with pytest.raises(TypeError, match="boolean"):
        amplitude_encode([1], [0], pad="yes")


def test_amplitudes_must_be_finite_and_nonzero() -> None:
    with pytest.raises(ValueError, match="nonzero norm"):
        amplitude_encode([0, 0], [0])
    with pytest.raises(ValueError, match="nonzero norm"):
        amplitude_encode([0j], [0, 1], pad=True)
    with pytest.raises(ValueError, match="finite"):
        amplitude_encode([1, complex(0, np.inf)], [0])
