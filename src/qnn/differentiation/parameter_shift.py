"""Exact two-term shifts for the independent Pauli rotations of M3."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray
from qnn.quantum import VariationalCircuit, VariationalLayer
from qnn.quantum.backend import Pauli, Product

from ._common import DerivativeResult, two_point_jacobian


def parameter_shift(
    model: VariationalCircuit,
    parameters: ArrayLike,
    observables: Sequence[tuple[Pauli, int]] | Sequence[Product],
    features: ArrayLike | None = None,
    *,
    batched: bool = False,
) -> DerivativeResult:
    """Differentiate ordered expectations at fixed features, one angle at a time.

    With batched=True pass ordered products and spherical rows. Jacobian rows
    follow sample-major order. Evaluations count broadcast calls.

    Each M3 slot directly controls one RX, RY or RZ. Custom circuit and layer
    implementations could share or transform angles, so this rule is limited
    to the known M3 architecture. Apply downstream derivatives separately.
    """
    if (
        type(model) is not VariationalCircuit
        or type(model.layer) is not VariationalLayer
    ):
        raise TypeError("parameter-shift requires the standard M3 circuit and layer")
    if any(axis not in ("RX", "RY", "RZ") for axis in model.layer.rotations):
        raise ValueError(
            "parameter-shift supports only independent RX, RY and RZ gates"
        )
    if np.shape(parameters) != model.parameter_shape:
        raise ValueError(f"expected parameter shape {model.parameter_shape}")

    def expectations(angles: FloatArray) -> FloatArray:
        if batched:
            return model.batch_expectations(angles, observables, features).ravel()
        return model.expectations(angles, observables, features)

    # The Pauli generator has eigenvalues ±1/2, giving a unit frequency gap.
    return two_point_jacobian(expectations, parameters, shift=np.pi / 2, divisor=2.0)
