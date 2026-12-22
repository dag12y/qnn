"""Elementary preparations of known classical coordinates on the unit sphere."""

from collections.abc import Sequence

import numpy as np
import pennylane as qml
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray
from qnn.data.sphere import Coordinates, cartesian_to_spherical, spherical_angles

from ._gates import validate_wires
from .encoding import angle_encode


def _point(point: ArrayLike, coordinates: Coordinates) -> FloatArray:
    if coordinates == "spherical":
        angles = spherical_angles(point)
    elif coordinates == "cartesian":
        angles = cartesian_to_spherical(point)
    else:
        raise ValueError("coordinates must be spherical or cartesian")
    if angles.shape != (2,):
        raise ValueError("expected one spherical point")
    return angles


def parallel_bloch_encode(
    point: ArrayLike,
    wires: Sequence[int],
    *,
    copies: int | None = None,
    coordinates: Coordinates = "spherical",
) -> None:
    """Prepare identical pure states, one per ordered wire, without entanglers.

    By default the number of wires sets the copy count. An explicit count
    must agree. Cartesian input requires a unit vector.
    """
    labels = validate_wires(wires)
    if copies is not None and (
        isinstance(copies, bool)
        or not isinstance(copies, int | np.integer)
        or copies != len(labels)
    ):
        raise ValueError("copies must be a positive integer matching the wire count")
    _bloch_gates(_point(point, coordinates), labels)


def _bloch_gates(angles: FloatArray, labels: Sequence[int]) -> None:
    theta, phi = angles.T
    for wire in labels:
        qml.RY(theta, wires=wire)
        qml.RZ(phi, wires=wire)


def bloch_encode(
    point: ArrayLike, wires: Sequence[int], *, coordinates: Coordinates = "spherical"
) -> None:
    """Prepare cos(θ/2)|0⟩ + exp(iφ) sin(θ/2)|1⟩ up to global phase."""
    parallel_bloch_encode(point, wires, copies=1, coordinates=coordinates)


def spherical_angle_encode(angles: ArrayLike, wires: Sequence[int]) -> None:
    """Apply independent RY(θ), RY(φ) to two wires, retaining φ even at poles."""
    angle_encode(_point(angles, "spherical"), wires, rotation="RY")


def encode_batch(angles: ArrayLike, wires: Sequence[int], *, separate: bool) -> None:
    """Queue the same spherical gates with one broadcast axis for samples."""
    values = spherical_angles(angles)
    if values.ndim != 2:
        raise ValueError("expected an (N, 2) array of spherical angles")
    labels = validate_wires(wires)
    if separate:
        if len(labels) != 2:
            raise ValueError("separate angles require two wires")
        for column, wire in zip(values.T, labels, strict=True):
            qml.RY(column, wires=wire)
    else:
        _bloch_gates(values, labels)
