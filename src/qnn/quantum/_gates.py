"""Gate choices and wire validation shared by encoders and variational layers."""

from collections.abc import Sequence

import numpy as np
import pennylane as qml

ROTATIONS = {"RX": qml.RX, "RY": qml.RY, "RZ": qml.RZ}


def validate_wires(wires: Sequence[int]) -> tuple[int, ...]:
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
