# QNN

QNN studies how variational quantum circuits learn degree-two spherical harmonics. PennyLane executes the quantum gates and measurements. Our NumPy implementation handles spherical data, circuit parameter management, differentiation, regression, optimization and harmonic analysis.

**Final technical report** · [Read the self-contained PDF](reports/technical_report.pdf) or [open the Markdown source](reports/technical_report.md). The report derives the approximation limits, compares five models over three targets and examines depth, initialization and measurement choices.

The results concern small noiseless simulations, three seeds and 12 held-out directions per fit. A classical fit in the known five-harmonic basis recovered the targets to floating-point precision. These experiments establish no quantum computational advantage.

**M1 covers exact quantum simulation.** Start with the [quantum basics example](examples/m1_quantum_basics.py) and its [mathematical walkthrough](docs/milestones/M1.md). The example prints circuit diagrams, amplitudes, probabilities and Pauli-Z expectations in the terminal.

**M2 covers classical data encoding.** Compare the [basis, angle and amplitude encoders](src/qnn/quantum/encoding.py) in the [encoding example](examples/m2_data_encoding.py). The [M2 walkthrough](docs/milestones/M2.md) explains what each encoding preserves and which inputs can become indistinguishable.

**M3 covers variational circuits.** The [forward execution example](examples/m3_variational_circuits.py) varies individual rotation angles, compares entanglement patterns and measures ordered outputs. The [M3 walkthrough](docs/milestones/M3.md) derives the predictions and explains the parameter layout.

**M4 covers quantum differentiation.** The [gradient example](examples/m4_quantum_gradients.py) compares central differences and parameter-shift against analytical derivatives. The [M4 walkthrough](docs/milestones/M4.md) derives the two-term rule and follows a three-output Jacobian through a nonlinear classical expression.

**M5 covers loss functions, optimization and a single QNN learning step.** The [optimization example](examples/m5_optimization.py) compares three NumPy optimizers on a quadratic, then fits one fixed quantum input using regression and binary classification. The [M5 walkthrough](docs/milestones/M5.md) works through the derivatives, update rules and evaluation counts.

**M6 covers dataset training, inference and evaluation.** The [training example](examples/m6_train_qnn.py) fits two small binary classifiers, selects their parameters by validation loss, checks saved predictions and scores held-out samples. The [M6 walkthrough](docs/milestones/M6.md) explains the different readouts for linear and XOR classification.

**M6.1 adds continuous regression.** The [function approximation example](examples/m6_1_function_approximation.py) learns a shifted cosine and a product of two shifted cosines. The [M6.1 walkthrough](docs/milestones/M6.1.md) derives both circuits and reports held-out errors.

**M7 covers spherical harmonics and quantum encoding.** The [fixed-circuit example](examples/m7_spherical_encoding.py) projects measured functions onto nine real harmonics. The [mathematical study guide](docs/milestones/M7.md) explains the single-copy degree bound, parallel copies, Pauli products and how measurement choice changes the accessible components.

**M8 trains spherical regressors.** The [study](docs/milestones/M8.md) compares single and parallel Bloch encoding, separate angles and two learned Pauli-product readouts. See the [45 individual results](docs/milestones/M8-results.md) for coefficients, errors and timings.

**M9 analyzes expressivity and training.** The [mathematical study](docs/milestones/M9.md) derives the restricted approximation floors, tests depth and measurement choices and explains the effect of symmetric initialization. The [per-seed appendix](docs/milestones/M9-results.md) compares the saved M8 fits with new controls and a classical harmonic regression.

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the repository root.

```sh
uv python install 3.12
uv sync --locked
```

The project pins Python 3.12 in `.python-version`. The lockfile records the resolved dependencies. `uv sync --locked` installs the local `src/qnn` package and development tools in `.venv`.

| Tool | Role |
| --- | --- |
| PennyLane | Gates, circuit recording, local `default.qubit` simulation and measurements |
| NumPy | Feature transformations, initialization, differentiation, losses, optimizers and analytical checks |
| Matplotlib | Headless parameter sweeps and convergence plots |
| Pytest and Ruff | Automated tests, lint checks and formatting |

## Run the examples

```sh
uv run python examples/m1_quantum_basics.py
uv run python examples/m2_data_encoding.py
uv run python examples/m3_variational_circuits.py
uv run python examples/m4_quantum_gradients.py
uv run python examples/m5_optimization.py
uv run python examples/m6_train_qnn.py
uv run python examples/m6_1_function_approximation.py
uv run python examples/m7_spherical_encoding.py
```

All examples work in a terminal. M3 saves a sweep of the Pauli-Z expectation against the RY angle to `artifacts/m3/ry_sweep.png`. M4 writes derivative, step-size error and evaluation-count plots to `artifacts/m4/`. M5 saves classical convergence and QNN loss, prediction and angle trajectories to `artifacts/m5/`. Git ignores generated artifacts.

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

## Run a variational circuit

The following circuit encodes two features once, applies one independently adjustable RY per wire, then applies CNOT from wire 0 to wire 1.

```python
import numpy as np

from qnn.quantum import VariationalCircuit, angle_encode, initialize_parameters

model = VariationalCircuit(2, num_layers=1, rotations=("RY",), encoder=angle_encode)
features = np.array([np.pi / 6, np.pi / 3])
params = initialize_parameters(model.parameter_shape, "zeros")
params[0, 0, 0] = np.pi / 6

print(model.parameter_count)  # 2
print(model.draw(params, features))
print(model.state(params, features))
print(model.probabilities(params, features))  # [0.5625, 0.1875, 0.0625, 0.1875]
outputs = [("Z", 1), ("X", 0), ("Z", 0)]
print(model.expectations(params, outputs, features))  # [0.25, 0.75, 0.5]
```

- Parameters follow `(layers, selected wires, rotation slots)`. Each entry controls exactly one gate. By default each wire receives RX, RY and RZ, followed by a linear CNOT chain across the layer.
- Select wires with `wires=[2, 0]` in a register of at least three qubits. The first parameter row in each layer then controls wire 2.
- Choose `entanglement="none"`, `"linear"`, `"ring"` or `"full"`, and `entangling_gate="CNOT"` or `"CZ"`. Inspect the ordered pairs with `entanglement_edges(wires, pattern)`.
- For reproducible random angles, use `initialize_parameters(model.parameter_shape, "small", seed=7)`. Other strategies are `"zeros"`, `"uniform"` and `"normal"`.
- Use `VariationalLayer(wires).apply(layer_angles)` in a custom circuit or pass `model.build(params, features)` to an existing `QuantumBackend`. Its `expectations` method preserves the requested order and duplicates.

## Differentiate circuit outputs

Use `finite_difference` for real scalar or vector functions. Use `parameter_shift` for ordered Pauli expectations from an M3 circuit. Both return a `DerivativeResult` with a Jacobian, parameter shape and actual evaluation count.

```python
import numpy as np

from qnn.differentiation import (
    check_gradients,
    finite_difference,
    parameter_shift,
    vector_jacobian_product,
)
from qnn.quantum import VariationalCircuit, angle_encode

model = VariationalCircuit(1, rotations=("RY",), encoder=angle_encode)
features = [np.pi / 6]
params = np.array([[[np.pi / 6]]])
outputs = [("Z", 0), ("X", 0)]
y = model.expectations(params, outputs, features)
result = parameter_shift(model, params, outputs, features)
print(result.jacobian)  # Two rows, one column, approximately [[-0.8660254], [0.5]]
print(result.evaluations)  # 2

# For g(y) = y[0]² + y[1], the upstream derivatives are [2*y[0], 1].
gradient = vector_jacobian_product(result.jacobian, [2 * y[0], 1], params.shape)
print(gradient)  # [[[-0.3660254]]]
print(check_gradients(model, params, outputs, features).passed)  # True

polynomial = finite_difference(lambda x: x[0] ** 2 * x[1], [2.0, -3.0])
print(polynomial.gradient)  # [-12, 4]
```

For `M` outputs and `P` parameters, `.jacobian` has shape `(M, P)` in C order. Use `.as_tensor()` to restore the parameter axes after the output axis, or `.gradient` for a single output. Each method takes `2P` calls. The comparison takes `4P`. Features remain fixed. The two-term rule assumes one independent angle per RX, RY or RZ gate. Apply the classical chain rule after differentiating the expectations.

## Take one learning step

Start with a trainable angle of 0.6 radians and a fixed input of 0.2. The readout converts the Z expectation to the probability of measuring one. The target is one.

```python
import numpy as np

from qnn.learning import GradientDescent, binary_cross_entropy, learning_step
from qnn.quantum import VariationalCircuit, angle_encode

model = VariationalCircuit(1, rotations=("RY",), encoder=angle_encode)
params = np.array([[[0.6]]])
optimizer = GradientDescent(learning_rate=0.2)
step = learning_step(
    model,
    params,
    observables=[("Z", 0)],
    target=[1.0],
    optimizer=optimizer,
    features=[0.2],
    activation="probability",
    loss=binary_cross_entropy,
)
print(step.prediction, step.loss)  # Before the update, about [0.15165] and 1.88620
print(step.gradient, step.updated_parameters)  # About [[[-2.36522]]] and [[[1.07304]]]
print(step.evaluations)  # 1 forward measurement + 2 shifts
```

- All four losses return a scalar `.value` and a prediction-shaped `.gradient`. Choose `mse` or `mae` for regression, `binary_cross_entropy` for probabilities or `binary_cross_entropy_with_logits` for raw logits. Use the identity activation with logits.
- The activation choices are `"identity"` (default), `"sigmoid"`, `"tanh"` and `"probability"`. Supply one target per observable, even for a single output.
- The default method is `"parameter_shift"`. Set `method="finite_difference"` for numerical circuit derivatives. Only the measured outputs are differentiated by M4. Classical derivatives propagate through the activation and loss.
- `GradientDescent`, `Momentum` and `Adam` implement `.step(parameters, gradient)` and `.reset()`. Pass `step.updated_parameters` and the same optimizer into a subsequent call to retain its state. Set `max_grad_norm` to enable global clipping. The result exposes both the original `.gradient` and `.applied_gradient`.

## Train and evaluate a binary classifier

The default M6 command runs linear and XOR classification with seed 7. Choose a single dataset or change the circuit and training settings with the CLI.

```sh
uv run python examples/m6_train_qnn.py --dataset linear --samples 80 --seed 7
uv run python examples/m6_train_qnn.py --dataset xor --qubits 2 --layers 1 \
  --rotations RY --entanglement linear --optimizer adam --learning-rate 0.08 \
  --batch-size 8 --epochs 8 --resolution 32
uv run python examples/m6_train_qnn.py --help
```

Use the Python API to split before fitting the preprocessor. Pass raw features to the model, which applies that same transformation during training and inference.

```python
from qnn.data import Preprocessor, make_dataset, stratified_split
from qnn.learning import Adam, ClassifierConfig, QNNClassifier, Trainer, TrainingConfig
from qnn.quantum import initialize_parameters

x, y = make_dataset("linear", 80, seed=7)
train, val, test = stratified_split(y, seed=7)
prep = Preprocessor.fit(x[train], scale=1.1)
config = ClassifierConfig(num_qubits=2, rotations=("RY",), wire=0)
angles = initialize_parameters(
    config.parameter_shape, "uniform", seed=7, low=0.25, high=0.35
)
model = QNNClassifier(config, angles, preprocessing=prep)
trainer = Trainer(model, Adam(0.08), TrainingConfig(epochs=8, batch_size=8, seed=7))
result = trainer.fit(x[train], y[train], x[val], y[val])
print(result.selected_epoch, result.selected.validation.loss)
print(trainer.evaluate(x[test], y[test]).metrics)
```

- `model.expectation(row)` returns a Pauli expectation. `model.forward(row)` returns the class-1 probability. `predict_proba(X)` and `predict(X)` return vectors of probabilities and labels. A probability equal to the threshold (default 0.5) predicts one.
- `model.parameters` returns a copy. Assign a full tensor with shape `config.parameter_shape` to replace it. For XOR use `wire=1` to read the CNOT target. Other encodings are `"basis"` and `"amplitude"`, both used without the angle preprocessor.
- `trainer.train_batch(X, y)` applies one update. `fit` records the initial and end-of-epoch metrics, then restores the minimum-validation-loss model and optimizer by default. Set `patience` to enable early stopping. Choose `method="finite_difference"` to replace parameter-shift. The [trainer](src/qnn/learning/trainer.py) also accepts `GradientDescent` and `Momentum`.

### Checkpoints and artifacts

The CLI writes `checkpoint.npz`, `experiment.json`, `metrics.json` and six plots per dataset under `artifacts/m6/linear/` and `artifacts/m6/xor/`. Rerunning a dataset replaces its files. For a custom run, call `save_checkpoint(path, trainer, result)` from `qnn.learning` after fitting. To load the default linear example, run the following after generating the artifacts.

```python
from qnn.learning import load_checkpoint

saved = load_checkpoint("artifacts/m6/linear/checkpoint.npz")
print(saved.progress["selected_epoch"])
print(saved.trainer.model.predict_proba([[-1, 0], [1, 0]]))
print(saved.trainer.model.predict([[-1, 0], [1, 0]]))
```

The archive stores JSON metadata and NumPy arrays with pickling disabled on load. The optimizer can take the next explicit batch. A new `fit` starts its own shuffle stream and early-stopping history. Exact mid-run resumption is unsupported.

## Approximate a continuous function

The regressor uses the same `Trainer`, optimizer, checkpoint functions and M3 parameter layout as the classifier. Its default output is the measured Pauli expectation. Here the inputs are angles in radians, so we keep them in their original units.

```python
import numpy as np

from qnn.data import random_split
from qnn.learning import (
    GradientDescent,
    QNNRegressor,
    RegressorConfig,
    Trainer,
    TrainingConfig,
)
from qnn.quantum import initialize_parameters

x = np.random.default_rng(61).uniform(-np.pi, np.pi, (60, 1))
y = np.cos(x[:, 0] + 0.7)
train, val, test = random_split(len(x), seed=7)
config = RegressorConfig(1, rotations=("RY",), entanglement="none", observable="Z")
model = QNNRegressor(config, initialize_parameters(config.parameter_shape, "zeros"))
settings = TrainingConfig(loss="mse", epochs=8, batch_size=10, seed=19)
trainer = Trainer(model, GradientDescent(0.25), settings)
result = trainer.fit(x[train], y[train], x[val], y[val])
print(result.selected.validation.metrics.rmse, model.parameters)
print(trainer.evaluate(x[test], y[test]).metrics)
```

- `forward(row)` gives a float. `predict(X)` and the required target vector both have shape `(N,)`. Use `regression_metrics(y_true, y_pred)` for MSE, RMSE, MAE and R². Constant targets give `r2=None`.
- Omitting the trainer configuration defaults to MSE for regression. With an explicit `TrainingConfig`, specify `loss="mse"` or `loss="mae"`. Direct calls to `iter_minibatches` and `shuffle_dataset` accept `task="regression"`.
- A Pauli expectation lies in $[-1,1]$. For larger targets, fit `TargetScaler.fit(y[train])` from `qnn.data` and pass the result as `target_scaler=` to `QNNRegressor`. Pass original targets to the trainer. Only the optimization loss uses scaled units. Predictions and metrics use original units, with no target clipping.

Run `uv run python examples/m6_1_function_approximation.py` to create plots, `experiment.json`, `metrics.json` and `checkpoint.npz` under `artifacts/m6_1/cosine/` and `artifacts/m6_1/product/`.

```python
from qnn.learning import load_checkpoint

saved = load_checkpoint("artifacts/m6_1/product/checkpoint.npz")
print(saved.trainer.model.forward([0.2, -0.1]))
print(saved.trainer.model.predict([[0.2, -0.1], [0.0, 0.0]]))
```

## Explore functions on the unit sphere

Use `qnn.data` for geometry, sampling and real harmonics. Cartesian points have final axis `(x, y, z)`. Spherical points have final axis `(theta, phi)` in radians, measured from +z and around from +x respectively. The coefficient order is increasing degree, then increasing signed order. The five degree-two entries occupy positions 4 through 8.

```python
import numpy as np

from qnn.analysis import harmonic_gram, project_harmonics
from qnn.data import (
    HARMONIC_ORDER,
    cartesian_to_spherical,
    harmonic_combination,
    make_spherical_dataset,
    real_harmonic,
    sphere_quadrature,
)

points, weights = sphere_quadrature(6, 12)
print(np.max(np.abs(harmonic_gram(points, weights) - np.eye(9))))
values = real_harmonic(points, 2, 0)
coefficients = project_harmonics(points, values, weights)
print(HARMONIC_ORDER, coefficients)  # Unit coefficient at index 6.
print(harmonic_combination(points, coefficients)[:3])
print(cartesian_to_spherical(points[:3]))

data = make_spherical_dataset("non_zonal", 80, seed=7)
print(data.points.shape, data.angles.shape, data.targets.shape, data.target_range)
```

- `sample_sphere(n, seed=7)` samples uniformly in surface area. `angular_grid()` provides regular display angles. `sphere_quadrature()` returns Cartesian nodes and area weights for integration. Use `spherical_to_cartesian` to convert angle arrays.
- `real_harmonics(points, max_degree=2)` returns the whole basis. Harmonic evaluators also accept angle pairs with `coordinates="spherical"`.
- The normalized targets are `"Y00"`, `"Y10"`, `"Y20"` and `"Y22"`. Choose `"zonal"` or `"non_zonal"` for bounded quadratic functions. For `"combination"` supply five coefficients in order −2 through 2. The optional positive `target_scale` divides the function explicitly.

### Compare fixed quantum readouts

```python
from functools import partial

import numpy as np

from qnn.data import make_spherical_dataset
from qnn.learning import QNNRegressor, RegressorConfig
from qnn.quantum import QuantumBackend, parallel_bloch_encode

data = make_spherical_dataset("zonal", 80, seed=7)
config = RegressorConfig(2, encoding="bloch", wire=1)
model = QNNRegressor(config, np.zeros(config.parameter_shape))
z_squared = model.predict(data.angles)  # CNOT followed by target Z
np.testing.assert_allclose((3 * z_squared - 1) / 2, data.targets, atol=1e-12)

prepare = partial(parallel_bloch_encode, data.angles[0], [0, 1], copies=2)
print(QuantumBackend(2).pauli_product(prepare, [("X", 0), ("Y", 1)]))
```

`bloch_encode` prepares one wire. `parallel_bloch_encode` prepares one copy per selected wire from the same angles. Both accept a unit vector with `coordinates="cartesian"`. The corresponding model identifiers are `"bloch"` and `"bloch_cartesian"`. The `"spherical_angle"` baseline uses `spherical_angle_encode` for separate RY rotations on exactly two wires. These encoders take unstandardized coordinates. The affine calculation above is an analytical reference. The regressor itself returns a single Pauli expectation.

Run `uv run python examples/m7_spherical_encoding.py` to save six PNGs, `experiment.json` and `metrics.json` under `artifacts/m7/`. All M7 circuits use fixed angles.

## Train spherical regressors

**Preserve the original results before reproducing them.** Git ignores `artifacts/`. Keep a separate copy of `artifacts/m7/`, `artifacts/m8/standard/` and `artifacts/m9/standard/` for offline access to the original figures, metrics and checkpoints. The Markdown report uses relative figure paths. The PDF embeds its figures.

To regenerate the evidence in a fresh checkout, prepare the locked environment, run the M7 example above, then run M8 followed by M9 in standard mode. Use matching modes for smoke checks. For offline reproduction, provision Python and the locked packages in advance. Timings depend on the machine.

Run the small smoke experiment first. The standard run compares three targets, five models and three seeds. The optional long mode increases the budget to 40 epochs.

```sh
uv run python examples/m8_spherical_learning.py --mode smoke
uv run python examples/m8_spherical_learning.py --mode standard
uv run python examples/m8_spherical_learning.py --target combination \
  --model double angle joint fixed --seeds 7 19 --samples 80 --epochs 15 \
  --batch-size 8 --learning-rate 0.05 --output artifacts/m8/subset
uv run python examples/m8_spherical_learning.py --help
```

Select `zonal`, `non_zonal` or `combination` and models `single`, `double`, `angle`, `joint` or `fixed`. The last two use nine ordered Pauli products and a trainable affine readout. Only `joint` also trains local quantum angles. Both can predict outside $[-1,1]$. The [study](docs/milestones/M8.md) explains the circuit-specific limits and actual evaluation costs.

The [CLI](examples/m8_spherical_learning.py) writes under `artifacts/m8/<mode>/` by default. Modified standard settings use `artifacts/m8/custom/`. Use a separate `--output` to retain prior runs. Each directory includes figures, a summary across seeds, analytical checks and per-run configs, histories and checkpoints. After the standard run, compare a saved regressor with a newly initialized one.

```python
import numpy as np

from qnn.learning import LinearReadoutRegressor, ReadoutConfig, load_checkpoint

config = ReadoutConfig(rotations=("RX", "RY", "RZ"))
model = LinearReadoutRegressor(config, np.zeros(config.parameter_shape))
saved = load_checkpoint("artifacts/m8/standard/zonal/joint/7/checkpoint.npz")
angles = [[0, 0], [np.pi / 2, 0]]
print(model.predict(angles), saved.trainer.model.predict(angles))
```

The packed layout is C-order circuit angles, one weight per product and a bias. Use `ReadoutConfig(fixed=True)` to omit the angles. Both variants work with `Trainer`, `Adam` and `TrainingConfig(loss="mse")`. Only training and validation enter `fit`. The driver scores held-out and quadrature points after restoring the validation selection.

## Analyze spherical learning

The [M9 example](examples/m9_expressivity_analysis.py) reads the matching saved M8 matrix, including joint checkpoints. If those ignored artifacts are missing, first run the corresponding M8 command above. M9 reuses the depth-one fits and runs only the additional zonal experiments.

```sh
uv run python examples/m9_expressivity_analysis.py --mode smoke
uv run python examples/m9_expressivity_analysis.py --mode standard
```

Use `--source` to specify a saved M8 matrix and `--output` for a fresh results directory. The default is `artifacts/m9/<mode>/` with a numeric suffix on repeat runs. See [accounting and reproducibility](docs/milestones/M9.md#7-accounting-and-reproducibility) for file names and evaluation costs.

## Run tests and quality checks

```sh
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
git diff --check
```

## Completed milestones

| Milestone | Focus |
| --- | --- |
| [M1](docs/milestones/M1.md) | Exact circuit execution and analytical verification |
| [M2](docs/milestones/M2.md) | Encode classical inputs into quantum states |
| [M3](docs/milestones/M3.md) | Variational circuits and ordered Pauli readouts |
| [M4](docs/milestones/M4.md) | Quantum differentiation and gradient checking |
| [M5](docs/milestones/M5.md) | Loss functions, NumPy optimizers and single-sample learning |
| [M6](docs/milestones/M6.md) | Dataset training, inference, validation, evaluation and checkpoints |
| [M6.1](docs/milestones/M6.1.md) | Continuous regression and controlled function approximation |
| [M7](docs/milestones/M7.md) | Spherical harmonic datasets, Bloch sphere encoding and parallel multi-copy encoding |
| [M8](docs/milestones/M8.md) | Train and compare QNNs on degree-two spherical harmonics |
| [M9](docs/milestones/M9.md) | Analyze expressivity, measurement choices, architecture and trainability |
| [M10](reports/technical_report.pdf) | Final experimental results, reproducibility and technical report |

See [AGENTS.md](AGENTS.md) for the boundary between simulation and independently implemented learning algorithms.
