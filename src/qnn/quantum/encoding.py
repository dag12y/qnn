"""Encode one classical vector on an ordered selection of initially zero wires."""

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pennylane as qml
from numpy.typing import ArrayLike

_ROTATIONS = {"RX": qml.RX, "RY": qml.RY, "RZ": qml.RZ}


def _wires(wires: Sequence[int]) -> tuple[int, ...]:
    """Validate wire labels locally. The backend checks the register size."""
    if not isinstance(wires, Sequence | np.ndarray) or isinstance(wires, str | bytes):
        raise TypeError("wires must be an ordered sequence of integers")
    if isinstance(wires, np.ndarray) and wires.ndim != 1:
        raise ValueError("wires must be one-dimensional")
    if len(wires) == 0:
        raise ValueError("wires must be nonempty")
    if any(isinstance(w, bool) or not isinstance(w, int | np.integer) for w in wires):
        raise TypeError("wire indices must be integers")
    labels = tuple(int(w) for w in wires)
    if min(labels) < 0:
        raise ValueError("wire indices must be nonnegative")
    if len(set(labels)) != len(labels):
        raise ValueError("wire indices must be unique")
    return labels


def _vector(data: ArrayLike) -> np.ndarray:
    """Validate shape and values without flattening or parsing numeric strings."""
    vector = np.asarray(data)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("input must be a nonempty one-dimensional vector")
    if vector.dtype.kind not in "biufc":
        raise TypeError("input must contain numeric values")
    if not np.isfinite(vector).all():
        raise ValueError("input values must be finite")
    return vector


def basis_encode(bits: ArrayLike, wires: Sequence[int]) -> None:
    """Queue an X for each 1 and an identity for each 0, in the given wire order."""
    labels = _wires(wires)
    values = _vector(bits)
    if values.size != len(labels):
        raise ValueError("expected one bit per wire")
    if np.iscomplexobj(values) or not np.all((values == 0) | (values == 1)):
        raise ValueError("bits must be binary values (0 or 1)")

    for bit, wire in zip(values, labels, strict=True):
        # Identity keeps zero-bit wires visible to the backend's bounds check.
        if bit:
            qml.PauliX(wires=wire)
        else:
            qml.Identity(wires=wire)


def angle_encode(
    features: ArrayLike,
    wires: Sequence[int],
    *,
    rotation: Literal["RX", "RY", "RZ"] = "RY",
    scale: float = 1.0,
) -> None:
    """Rotate each wire by scale * feature radians without clipping or normalization.

    RZ on |0⟩ contributes only a global phase, leaving probabilities unchanged.
    """
    labels = _wires(wires)
    values = _vector(features)
    if values.size != len(labels):
        raise ValueError("expected one feature per wire")
    if values.dtype.kind not in "iuf":
        raise TypeError("angle features must be real numbers")
    if not isinstance(rotation, str) or rotation not in _ROTATIONS:
        raise ValueError("rotation must be RX, RY or RZ")
    if isinstance(scale, bool) or not isinstance(
        scale, int | float | np.integer | np.floating
    ):
        raise TypeError("scale must be a real scalar")
    if not np.isfinite(scale):
        raise ValueError("scale must be finite")

    with np.errstate(over="ignore", invalid="ignore"):
        angles = values.astype(np.float64) * float(scale)
    if not np.isfinite(angles).all():
        raise ValueError("scaled angles must be finite")
    gate = _ROTATIONS[rotation]
    for angle, wire in zip(angles, labels, strict=True):
        gate(angle, wires=wire)


def amplitude_encode(
    features: ArrayLike, wires: Sequence[int], *, pad: bool = False
) -> None:
    """Prepare a unit vector on the selected wires, most significant wire first.

    Use as the first preparation in a circuit. With pad=True, append zeros to
    reach 2**len(wires) amplitudes. Real and complex inputs are supported.
    """
    labels = _wires(wires)
    values = _vector(features)
    if values.dtype.kind == "b":
        raise TypeError("amplitudes must be real or complex numbers")
    if not isinstance(pad, bool):
        raise TypeError("pad must be a boolean")
    dimension = 2 ** len(labels)
    if values.size > dimension:
        raise ValueError(f"too many amplitudes for {len(labels)} wires")
    if values.size < dimension and not pad:
        raise ValueError(f"expected {dimension} amplitudes or explicit pad=True")

    # A common positive factor cancels in x / ||x||. Scale before squaring
    # to avoid overflow and underflow for very large or small finite inputs.
    values = values.astype(np.result_type(values.dtype, np.float64), copy=False)
    peak = max(np.max(np.abs(values.real)), np.max(np.abs(values.imag)))
    if peak == 0:
        raise ValueError("amplitudes must have nonzero norm")
    scaled = values.real / peak
    if np.iscomplexobj(values):
        scaled = scaled + 1j * (values.imag / peak)
    state = scaled / np.linalg.norm(scaled)
    if values.size < dimension:
        state = np.pad(state, (0, dimension - values.size))
    qml.StatePrep(state, wires=labels, normalize=False)
