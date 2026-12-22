# QNN

QNN is an educational research project for building quantum neural networks from first principles. We use PennyLane to run circuits and standard NumPy to implement the mathematics of learning independently.

**M1 covers exact quantum simulation.** Start with the [quantum basics example](examples/m1_quantum_basics.py) and its [mathematical walkthrough](docs/milestones/M1.md). The example prints circuit diagrams, amplitudes, probabilities and Pauli-Z expectations in the terminal.

**M2 covers classical data encoding.** Compare the [basis, angle and amplitude encoders](src/qnn/quantum/encoding.py) in the [encoding example](examples/m2_data_encoding.py). The [M2 walkthrough](docs/milestones/M2.md) explains what each encoding preserves and which inputs can become indistinguishable.

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the repository root.

```sh
uv python install 3.12
uv sync
```

The project pins Python 3.12 in `.python-version`. The lockfile records the resolved dependencies. `uv sync` installs the local `src/qnn` package and development tools in `.venv`.

| Tool | Role |
| --- | --- |
| PennyLane | Gates, circuit recording, local `default.qubit` simulation and measurements |
| NumPy | Feature validation, scaling, normalization, analytical checks and future learning algorithms |
| Matplotlib | Plotting dependency for experiments. Both examples run in a terminal. |
| Pytest and Ruff | Automated tests, lint checks and formatting |

## Run the examples

```sh
uv run python examples/m1_quantum_basics.py
uv run python examples/m2_data_encoding.py
```

To try a circuit of your own, queue gates inside a function. Each backend call starts in the all-zero state and runs that function again.

```python
import pennylane as qml

from qnn.quantum import QuantumBackend

backend = QuantumBackend(2)


def bell() -> None:
    qml.Hadamard(0)
    qml.CNOT([0, 1])


print(backend.state(bell))
print(backend.probabilities(bell))  # [0.5, 0, 0, 0.5]
print(backend.expectation(bell, "Z", 0))  # 0.0
```

The basis order is `00, 01, 10, 11`. The first wire is the leading bit. The Bell state gives perfectly correlated outcomes even though each wire on its own is equally likely to be zero or one.

## Encode one classical vector

Each encoder queues gates inside a circuit. Use a function or `partial` to bind the input and ordered wires before passing the circuit to the backend.

```python
from functools import partial

import numpy as np

from qnn.quantum import QuantumBackend, amplitude_encode, angle_encode, basis_encode

bits = partial(basis_encode, [1, 0, 1], wires=[0, 1, 2])
print(QuantumBackend(3).probabilities(bits))  # Only index 5 has probability 1.

backend = QuantumBackend(2)
angles = partial(angle_encode, [1, 2], wires=[0, 1], rotation="RY", scale=np.pi / 2)
print(backend.probabilities(angles))  # [0, 0.5, 0, 0.5] up to rounding

amplitudes = partial(amplitude_encode, [1, -2, 2], wires=[0, 1], pad=True)
print(backend.state(amplitudes))  # [1, -2, 2, 0] / 3
```

Basis and angle encoding take one entry per selected wire. Angles are in radians after explicit scaling. The default is `RY` with scale 1. A direct `RZ` on the zero state changes only its global phase. Amplitude encoding normalizes a nonzero real or complex vector with NumPy. It requires exactly `2**len(wires)` entries unless you enable trailing zero-padding with `pad=True`.

## Run tests and quality checks

```sh
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
```

## Ten-milestone roadmap

M1 and M2 are implemented. The remaining milestones are a proposed sequence for review.

| Milestone | Focus |
| --- | --- |
| [M1](docs/milestones/M1.md) | Exact circuit execution and analytical verification |
| [M2](docs/milestones/M2.md) | Encode classical inputs into quantum states |
| M3 | Design parameterized circuits and readouts |
| M4 | Define model predictions and loss functions |
| M5 | Implement and check gradient calculations |
| M6 | Implement NumPy optimizers |
| M7 | Assemble a training loop |
| M8 | Evaluate a small supervised learning problem |
| M9 | Compare models, baselines and sensitivity to sampling |
| M10 | Package reproducible research experiments and report results |

See [AGENTS.md](AGENTS.md) for the boundary between simulation and independently implemented learning algorithms.
