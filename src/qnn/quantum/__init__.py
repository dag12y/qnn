"""Local quantum circuit execution and classical data encoding."""

from .backend import Circuit, QuantumBackend
from .encoding import amplitude_encode, angle_encode, basis_encode

__all__ = [
    "Circuit",
    "QuantumBackend",
    "amplitude_encode",
    "angle_encode",
    "basis_encode",
]
