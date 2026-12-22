# QNN development guidelines

## Architecture

- Keep the package under `src/qnn`. Put quantum execution in `qnn.quantum` and runnable demonstrations in `examples/`.
- Use PennyLane for quantum gates, circuit construction, simulation, measurements and circuit diagrams.
- Use standard NumPy for mathematical computation. Implement the core learning algorithms independently, including derivatives, optimization and training.
- Keep PennyLane automatic differentiation, built-in optimizers and prebuilt QNN architectures out of the core learning implementation. They may be used separately as clearly identified verification references. Core code must never depend on those references.
- Keep the active milestone small. M1 covers quantum execution only. Leave data encoding, gradients, optimizers and training loops for later milestones. Add modules when a milestone needs them.

## Educational quality

- Prefer clear functions, type hints, docstrings and explicit input validation. Explain nontrivial mathematical steps and conventions in the relevant milestone document.
- Derive test expectations independently. Use numerical tolerances for floating-point comparisons and check both amplitudes and probabilities when phases matter.
- Use Python 3.12 and uv. Keep `pyproject.toml` and `uv.lock` consistent.

## M1 verification

```sh
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
uv run python examples/m1_quantum_basics.py
```
