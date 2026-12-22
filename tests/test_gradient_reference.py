"""Isolated verification only. The production backend never enables autodiff."""

import numpy as np
import pennylane as qml
from numpy.testing import assert_allclose
from pennylane import numpy as pnp

from qnn.differentiation import parameter_shift
from qnn.quantum import VariationalCircuit


def test_against_separate_autograd_reference() -> None:
    device = qml.device("default.qubit", wires=2)

    @qml.qnode(device, interface="autograd", diff_method="backprop")
    def reference(x):
        qml.RX(x[0], 0)
        qml.RZ(x[1], 0)
        qml.RX(x[2], 1)
        qml.RZ(x[3], 1)
        qml.CNOT([0, 1])
        return qml.expval(qml.PauliY(1)), qml.expval(qml.PauliX(0))

    angles = np.array([0.36, -0.71, 0.94, 1.17])
    reference_jacobian = qml.jacobian(lambda x: pnp.stack(reference(x)))(
        pnp.array(angles, requires_grad=True)
    )
    model = VariationalCircuit(2, rotations=("RX", "RZ"))
    result = parameter_shift(model, angles.reshape(1, 2, 2), [("Y", 1), ("X", 0)])
    assert_allclose(result.jacobian, reference_jacobian, atol=1e-12, rtol=0)
