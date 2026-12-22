"""M8 training protocol. Only the validation split selects the checkpoint."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from qnn._numeric import FloatArray, scalar
from qnn.analysis import project_harmonics
from qnn.data import (
    SphericalDataset,
    angular_grid,
    cartesian_to_spherical,
    harmonic_combination,
    make_spherical_dataset,
    random_split,
    sphere_quadrature,
)
from qnn.data._validation import integer
from qnn.learning import (
    Adam,
    LinearReadoutRegressor,
    QNNRegressor,
    ReadoutConfig,
    RegressorConfig,
    Trainer,
    TrainingConfig,
    load_checkpoint,
    regression_metrics,
    save_checkpoint,
)
from qnn.learning.readout import PRODUCTS
from qnn.quantum import initialize_parameters

TARGETS = ("zonal", "non_zonal", "combination")
MIX = (0.6, -0.4, 0.7, 0.5, -0.3)
MODELS = ("single", "double", "angle", "joint", "fixed")


@dataclass(frozen=True)
class Settings:
    """Fixed before scoring. The first seed is always used for surface figures."""

    samples: int = 80
    epochs: int = 15
    batch_size: int = 8
    learning_rate: float = 0.05
    seeds: tuple[int, ...] = (7, 19, 42)
    targets: tuple[str, ...] = TARGETS
    models: tuple[str, ...] = MODELS
    rotations: tuple[str, ...] = ("RX", "RY", "RZ")
    nodes: int = 24

    def __post_init__(self) -> None:
        integer(self.epochs, "epochs")
        integer(self.batch_size, "batch_size")
        integer(self.nodes, "nodes", 3)
        if scalar(self.learning_rate, "learning_rate") <= 0:
            raise ValueError("expected a positive learning rate")
        for group in (self.seeds, self.targets, self.models):
            if not group or len(set(group)) != len(group):
                raise ValueError("specify nonempty, distinct options")
        if not set(self.targets) <= set(TARGETS) or not set(self.models) <= set(MODELS):
            raise ValueError("unknown target or model")
        for seed in self.seeds:
            integer(seed, "seed", 0)
        random_split(self.samples)

    @property
    def training_budget(self) -> int:
        """Estimated logical calls, excluding all metric passes."""
        n = len(random_split(self.samples).train)
        per_row = sum(
            1 + 2 * resources(make_model(name, self.rotations, 0))["quantum"]
            for name in self.models
        )
        return n * self.epochs * per_row * len(self.seeds) * len(self.targets)


def dataset(target: str, samples: int, seed: int) -> SphericalDataset:
    if target not in TARGETS:
        raise ValueError("unknown M8 target")
    return make_spherical_dataset(
        target,
        samples,
        seed=seed,
        coefficients=MIX if target == "combination" else None,
    )


def make_model(name: str, rotations: tuple[str, ...], seed: int) -> QNNRegressor:
    """Initialize local angles independently of the target and zero the readout."""
    if name not in MODELS:
        raise ValueError("unknown M8 model")
    n = 1 if name == "single" else 2
    angles = initialize_parameters((1, n, len(rotations)), "normal", std=0.5, seed=seed)
    if name in ("joint", "fixed"):
        config = ReadoutConfig(rotations=rotations, fixed=name == "fixed")
        params = np.zeros(config.parameter_shape)
        if not config.fixed:
            params[: config.quantum_count] = angles.ravel()
        return LinearReadoutRegressor(config, params)
    return QNNRegressor(
        RegressorConfig(
            n,
            rotations=rotations,
            encoding="spherical_angle" if name == "angle" else "bloch",
            wire=n - 1,
            entanglement="none" if n == 1 else "linear",
        ),
        angles,
    )


def resources(model: QNNRegressor) -> dict:
    """Depth counts simultaneous disjoint local gates as a single time step."""
    cfg = model.config
    encoding = 1 if cfg.encoding == "spherical_angle" else 2
    angles = model.quantum_parameters
    p = 0 if angles is None else angles.size
    edges = len(model.circuit.layer.edges) * cfg.num_layers
    return dict(
        qubits=cfg.num_qubits,
        quantum=p,
        classical=model.parameters.size - p,
        encoding_gates=encoding * cfg.num_qubits,
        entanglers=edges,
        depth=encoding + p // cfg.num_qubits + edges,
        observables=len(model.products),
        gates=encoding * cfg.num_qubits + p + edges,
    )


def sphere_metrics(
    points: FloatArray, weights: FloatArray, values: FloatArray, target: FloatArray
) -> dict:
    """Area-normalized MSE, surface-integral coefficient powers and residual."""
    c = project_harmonics(points, values, weights)
    truth = harmonic_combination(points, target)
    residual = values - harmonic_combination(points, c)
    return dict(
        sphere_mse=float(weights @ (values - truth) ** 2 / (4 * np.pi)),
        coefficients=c.tolist(),
        power=[float(v @ v) for v in np.split(c, [1, 4])],
        degree_two_error=float(np.linalg.norm(c[4:] - target[4:])),
        residual_energy=float(weights @ residual**2),
    )


def references(nodes: int) -> dict:
    """Independent, untrained readouts of raw product measurements on one grid."""
    points, weights = sphere_quadrature(nodes, 2 * nodes)
    model = make_model("fixed", ("RY",), 0)
    v = model.circuit.batch_expectations(
        None, model.products, cartesian_to_spherical(points)
    )
    xx, yy, zz, xy, xz, yz = v.T[:6]
    zonal, difference = (3 * zz - 1) / 2, xx - yy
    mixed = np.stack([xy, yz, zonal, xz, difference], axis=1) @ (
        np.array(MIX) * np.sqrt(np.array([15, 15, 5, 15, 15 / 4]) / (4 * np.pi))
    )
    result = {"counts": counts(model), "targets": {}}
    for target, values in zip(TARGETS, (zonal, difference, mixed), strict=True):
        data = dataset(target, 1, 0)
        c = data.coefficients
        error = np.max(np.abs(values - harmonic_combination(points, c)))
        if error > 1e-12:
            raise ArithmeticError("analytical reference failed")
        norm = float(c @ c / (4 * np.pi))
        result["targets"][target] = dict(
            coefficients=c.tolist(),
            bounds=data.target_range,
            zero_mse=norm,
            single_mse=1 / 3 + norm,
            max_error=float(error),
            measured=sphere_metrics(points, weights, values, c),
        )
    return result


def counts(model: QNNRegressor) -> dict:
    backend = model.circuit.backend
    return dict(
        logical=backend.logical_evaluations,
        observables=backend.observable_evaluations,
        batches=backend.measurement_batches,
    )


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run_one(root: Path, settings: Settings, target: str, name: str, seed: int) -> dict:
    """Train once, then score the restored selection and persist all diagnostics."""
    start = perf_counter()
    directory = root / target / name / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    data = dataset(target, settings.samples, seed)
    split = random_split(settings.samples, seed=seed + 1)
    x, y = data.angles, data.targets
    tr, val, test = split
    model = make_model(name, settings.rotations, seed + 3)
    config = TrainingConfig(
        epochs=settings.epochs,
        batch_size=settings.batch_size,
        seed=seed + 2,
        loss="mse",
    )
    trainer = Trainer(model, Adam(settings.learning_rate), config)
    info = dict(
        target=target,
        model=name,
        seed=seed,
        split_seed=seed + 1,
        init_seed=seed + 3,
        indices={k: v.tolist() for k, v in split._asdict().items()},
        architecture=asdict(model.config),
        training=asdict(config),
        optimizer="Adam",
        learning_rate=settings.learning_rate,
        initial_parameters=model.parameters.tolist(),
        resources=resources(model),
        target_coefficients=data.coefficients.tolist(),
        bounds=data.target_range,
    )
    write_json(directory / "config.json", info)
    before = perf_counter()
    fit = trainer.fit(x[tr], y[tr], x[val], y[val])
    duration = perf_counter() - before
    checkpoint = directory / "checkpoint.npz"
    save_checkpoint(checkpoint, trainer, fit)
    prediction = model.predict(x[test])
    restored = load_checkpoint(checkpoint).trainer.model
    np.testing.assert_array_equal(prediction, restored.predict(x[test]))
    test_scores = asdict(regression_metrics(y[test], prediction))
    zero = asdict(regression_metrics(y[test], np.zeros_like(prediction)))

    def dense(n: int) -> dict:
        points, w = sphere_quadrature(n, 2 * n)
        predicted = model.predict(cartesian_to_spherical(points))
        return sphere_metrics(points, w, predicted, data.coefficients)

    grid = dense(settings.nodes)
    finer = dense(2 * settings.nodes) if name == "angle" else None
    display = 0
    if seed == settings.seeds[0]:
        angles = angular_grid(41, 80)
        surface = model.predict(angles.reshape(-1, 2))
        np.save(directory / "surface.npy", surface.reshape(41, 80), allow_pickle=False)
        display = len(surface)

    history = fit.history
    training = sum(e.training_evaluations for e in history)
    forward = len(tr) * (len(history) - 1)
    phases = dict(
        forward=forward,
        shifts=training - forward,
        train_metrics=sum(e.train.evaluations for e in history),
        validation=sum(e.validation.evaluations for e in history),
        test=len(test),
        checkpoint=len(test),
        grid=2 * settings.nodes**2,
        finer=8 * settings.nodes**2 if finer else 0,
        display=display,
    )
    cost = {k: v + counts(restored)[k] for k, v in counts(model).items()}
    if cost["logical"] != sum(phases.values()):
        raise ArithmeticError("inconsistent backend and training evaluation counts")
    row = dict(
        target=target,
        model=name,
        seed=seed,
        initial_train=history[0].train.loss,
        initial_validation=history[0].validation.loss,
        train=fit.selected.train.loss,
        validation=fit.selected.validation.loss,
        best_epoch=fit.best_epoch,
        updates=sum(e.updates for e in history),
        fit_seconds=duration,
        **test_scores,
        **{"zero_" + k: v for k, v in zero.items()},
        **grid,
        **cost,
        training=training,
        training_batches=cost["batches"]
        - 2 * len(history)
        - 3
        - int(finer is not None)
        - int(display > 0),
        training_observables=training * len(model.products),
        seconds=perf_counter() - start,
    )
    write_json(
        directory / "result.json",
        dict(
            summary=row,
            phases=phases,
            history=asdict(fit),
            selected_parameters=model.parameters.tolist(),
            checkpoint_verified=True,
            test_targets=y[test].tolist(),
            predictions=prediction.tolist(),
            zero=zero,
            finer=finer,
        ),
    )
    return row


def aggregate(rows: list[dict]) -> list[dict]:
    """Means and descriptive population SD across seeds, retaining negative R²."""
    output = []
    for target, name in dict.fromkeys((r["target"], r["model"]) for r in rows):
        group = [r for r in rows if (r["target"], r["model"]) == (target, name)]
        stats = {}
        for key in group[0]:
            if key in ("target", "model", "seed"):
                continue
            values = [r[key] for r in group if r[key] is not None]
            if values:
                stats[key] = dict(
                    mean=np.mean(values, axis=0).tolist(),
                    sd=np.std(values, axis=0).tolist(),
                )
        output.append(
            dict(
                target=target, model=name, seeds=[r["seed"] for r in group], stats=stats
            )
        )
    return output


def run_matrix(settings: Settings, root: Path) -> list[dict]:
    """Run sequentially. Keep a durable record even if a later fit fails."""
    start = perf_counter()
    root.mkdir(exist_ok=True, parents=True)
    budget = settings.training_budget
    print(f"Estimated logical training evaluations {budget:,}", flush=True)
    write_json(
        root / "experiment.json",
        dict(
            settings=asdict(settings),
            budget=budget,
            products=PRODUCTS,
            mixed=MIX,
            grid=[settings.nodes, 2 * settings.nodes],
            initialization="normal std 0.5 rad, zero weights and bias",
        ),
    )
    write_json(root / "references.json", references(settings.nodes))
    rows, failures = [], []
    for target in settings.targets:
        for seed in settings.seeds:
            for name in settings.models:
                try:
                    row = run_one(root, settings, target, name, seed)
                    rows.append(row)
                    print(
                        f"{target} {seed} {name} epoch {row['best_epoch']} "
                        f"RMSE {row['rmse']:.5g} sphere MSE {row['sphere_mse']:.5g} "
                        f"{row['seconds']:.2f}s",
                        flush=True,
                    )
                except Exception as error:
                    failures.append(
                        dict(target=target, seed=seed, model=name, error=repr(error))
                    )
                    print(f"Failed {failures[-1]}", flush=True)
                write_json(
                    root / "summary.json",
                    dict(
                        runs=rows,
                        failures=failures,
                        aggregates=aggregate(rows),
                        seconds=perf_counter() - start,
                    ),
                )
    if failures:
        raise RuntimeError(f"See {root / 'summary.json'} for failed runs")
    return rows
