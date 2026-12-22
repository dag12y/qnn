"""Local circuit execution, classical data encoding and variational circuits."""

from .backend import Circuit, QuantumBackend
from .circuit import VariationalCircuit
from .encoding import amplitude_encode, angle_encode, basis_encode
from .initialization import initialize_parameters
from .layers import VariationalLayer, entanglement_edges
from .spherical_encoding import (
    bloch_encode,
    parallel_bloch_encode,
    spherical_angle_encode,
)

__all__ = [
    "Circuit",
    "QuantumBackend",
    "VariationalCircuit",
    "VariationalLayer",
    "amplitude_encode",
    "angle_encode",
    "basis_encode",
    "bloch_encode",
    "entanglement_edges",
    "initialize_parameters",
    "parallel_bloch_encode",
    "spherical_angle_encode",
]
