"""Variational rotations and deterministic two-qubit connections."""

from collections.abc import Sequence
from itertools import combinations, pairwise
from typing import Literal

import numpy as np
import pennylane as qml
from numpy.typing import ArrayLike, NDArray

from ._gates import ROTATIONS, validate_wires

type Pattern = Literal["none", "linear", "ring", "full"] | None
type Entangler = Literal["CNOT", "CZ"]
DEFAULT_ROTATIONS = ("RX", "RY", "RZ")
_ENTANGLERS = {"CNOT": qml.CNOT, "CZ": qml.CZ}


def entanglement_edges(
    wires: Sequence[int], pattern: Pattern = "linear"
) -> tuple[tuple[int, int], ...]:
    """Return ordered (control, target) pairs in the supplied wire order."""
    return _edges(validate_wires(wires), pattern)


def _edges(labels: tuple[int, ...], pattern: Pattern) -> tuple[tuple[int, int], ...]:
    if pattern is not None and not isinstance(pattern, str):
        raise TypeError("pattern must be a string or None")
    if pattern is None or pattern == "none":
        return ()
    if pattern == "full":
        return tuple(combinations(labels, 2))
    if pattern not in ("linear", "ring"):
        raise ValueError("pattern must be none, linear, ring or full")

    edges = tuple(pairwise(labels))
    # For two wires a closing edge would revisit the only unordered pair.
    if pattern == "ring" and len(labels) > 2:
        edges += ((labels[-1], labels[0]),)
    return edges


def _parameters(values: ArrayLike, shape: tuple[int, ...]) -> NDArray[np.float64]:
    """Require exactly one finite real angle per rotation, with no broadcasting."""
    array = np.asarray(values)
    if array.shape != shape:
        raise ValueError(f"expected parameter shape {shape}, got {array.shape}")
    if array.dtype.kind not in "iuf":
        raise TypeError("parameters must be real numbers")
    angles = array.astype(np.float64, copy=False)
    if not np.isfinite(angles).all():
        raise ValueError("parameters must be finite")
    return angles


class VariationalLayer:
    """A reusable gate schedule on the selected wires, with no stored angles."""

    def __init__(
        self,
        wires: Sequence[int],
        *,
        rotations: Sequence[str] = DEFAULT_ROTATIONS,
        entanglement: Pattern = "linear",
        entangling_gate: Entangler = "CNOT",
    ) -> None:
        self.wires = validate_wires(wires)
        if isinstance(rotations, str) or not isinstance(rotations, Sequence):
            raise TypeError("rotations must be an ordered sequence of gate names")
        if not rotations or any(
            not isinstance(name, str) or name not in ROTATIONS for name in rotations
        ):
            raise ValueError("rotations must contain one or more RX, RY or RZ gates")
        if not isinstance(entangling_gate, str) or entangling_gate not in _ENTANGLERS:
            raise ValueError("entangling_gate must be CNOT or CZ")
        self.rotations = tuple(rotations)
        self.edges = _edges(self.wires, entanglement)
        self.entangling_gate = entangling_gate

    @property
    def parameter_shape(self) -> tuple[int, int]:
        """Rows follow wire order and columns follow the rotation sequence."""
        return len(self.wires), len(self.rotations)

    def apply(self, parameters: ArrayLike) -> None:
        """Queue all rotations wire by wire, then each entangler in edge order."""
        self._queue(_parameters(parameters, self.parameter_shape))

    def _queue(self, angles: NDArray[np.float64]) -> None:
        """Queue one validated slice of the parameter tensor."""
        for j, wire in enumerate(self.wires):
            for k, name in enumerate(self.rotations):
                ROTATIONS[name](angles[j, k], wires=wire)
        for edge in self.edges:
            _ENTANGLERS[self.entangling_gate](wires=edge)
