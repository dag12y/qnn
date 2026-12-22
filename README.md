# QNN

QNN is an educational research project for building quantum neural networks from first principles. We use PennyLane to run circuits and standard NumPy to implement the mathematics of learning independently.

**M1 covers exact quantum simulation.** Start with the [quantum basics example](examples/m1_quantum_basics.py) and its [mathematical walkthrough](docs/milestones/M1.md). The example prints circuit diagrams, amplitudes, probabilities and Pauli-Z expectations in the terminal.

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
| NumPy | Numerical arrays, independent analytical checks and future learning algorithms |
| Matplotlib | Plotting dependency for experiments. The M1 example requires no GUI. |
| Pytest and Ruff | Automated tests, lint checks and formatting |

## Run the example

```sh
uv run python examples/m1_quantum_basics.py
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

## Run tests and quality checks

```sh
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
```

## Ten-milestone roadmap

Only M1 is implemented. The remaining milestones are a proposed sequence for review.

| Milestone | Focus |
| --- | --- |
| [M1](docs/milestones/M1.md) | Exact circuit execution and analytical verification |
| M2 | Encode classical inputs into quantum states |
| M3 | Design parameterized circuits and readouts |
| M4 | Define model predictions and loss functions |
| M5 | Implement and check gradient calculations |
| M6 | Implement NumPy optimizers |
| M7 | Assemble a training loop |
| M8 | Evaluate a small supervised learning problem |
| M9 | Compare models, baselines and sensitivity to sampling |
| M10 | Package reproducible research experiments and report results |

See [AGENTS.md](AGENTS.md) for the boundary between simulation and independently implemented learning algorithms.
