"""Focused M9 controls and zonal fits. M8 is a read-only input."""

import json
from collections import Counter
from dataclasses import asdict, replace
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from qnn.analysis.expressivity import (
    direction_angles,
    fit_harmonics,
    optimal_directions,
    single_copy_mse,
)
from qnn.data import (
    cartesian_to_spherical,
    degree_two_matrix,
    harmonic_combination,
    random_split,
    real_harmonics,
    sphere_quadrature,
)
from qnn.learning import (
    Adam,
    QNNRegressor,
    Trainer,
    TrainingConfig,
    load_checkpoint,
    mse,
    regression_metrics,
    save_checkpoint,
)
from qnn.learning.readout import spherical_gradient
from qnn.quantum import VariationalCircuit, initialize_parameters, parallel_bloch_encode

from .spherical_learning import (
    MIX,
    MODELS,
    TARGETS,
    Settings,
    aggregate,
    counts,
    dataset,
    make_model,
    resources,
    sphere_metrics,
    write_json,
)

STRATEGIES = ("zeros", "small", "uniform")
# (copies, layers, initialization). Normal at depth one reuses M8.
DESIGN = [(n, d, "normal") for n in (1, 2) for d in (1, 2, 3)] + [
    (2, 1, strategy) for strategy in STRATEGIES
]


def protocol(mode: str) -> Settings:
    if mode == "smoke":
        return Settings(samples=12, epochs=1, seeds=(101,), nodes=6)
    if mode != "standard":
        raise ValueError("unknown mode")
    return Settings()


def budget(cfg: Settings) -> dict:
    """Separate new training, full-train diagnostics and all other forward rows."""
    train, val, test = map(len, random_split(cfg.samples))
    grid = 2 * cfg.nodes**2
    seeds = len(cfg.seeds)
    shifts = [1 + 2 * n * d * len(cfg.rotations) for n, d, _ in DESIGN]
    fits = seeds * (len(DESIGN) - 2)
    new = sum(
        s
        for s, (_, layers, strategy) in zip(shifts, DESIGN, strict=True)
        if layers != 1 or strategy != "normal"
    )
    train_rows = train * cfg.epochs * seeds * new
    gradients = train * seeds * sum(shifts)
    scoring = fits * ((train + val) * (cfg.epochs + 1) + test + grid)
    controls = (4 + 3 + 3 + 3 * seeds) * grid
    return dict(
        fits=fits,
        training=train_rows,
        gradients=gradients,
        scoring=scoring,
        controls=controls,
        logical=train_rows + gradients + scoring + controls,
    )


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def reanalyze(source: Path, cfg: Settings) -> dict:
    """Pair by target and seed, checking split identity before taking differences."""
    experiment = _read(source / "experiment.json")
    saved = _read(source / "summary.json")
    settings = json.loads(json.dumps(asdict(cfg)))
    if (
        experiment["settings"] != settings
        or experiment["mixed"] != list(MIX)
        or saved["failures"]
    ):
        raise ValueError("expected the complete, matching M8 experiment")
    rows = []
    for row in saved["runs"]:
        t, m, s = row["target"], row["model"], row["seed"]
        if t not in TARGETS or m not in MODELS or s not in cfg.seeds:
            raise ValueError("unexpected M8 run")
        folder = source / t / m / str(s)
        info = _read(folder / "config.json")
        split = random_split(cfg.samples, seed=s + 1)
        expected = {k: v.tolist() for k, v in split._asdict().items()}
        if (
            info["indices"] != expected
            or _read(folder / "result.json")["summary"] != row
        ):
            raise ValueError("inconsistent M8 split or scores")
        rows.append(
            dict(
                **row,
                quantum=info["resources"]["quantum"],
                classical=info["resources"]["classical"],
                test_minus_sphere=row["mse"] - row["sphere_mse"],
            )
        )
    index = {(r["target"], r["model"], r["seed"]): r for r in rows}
    if len(index) != len(rows) or len(rows) != len(TARGETS) * len(MODELS) * len(
        cfg.seeds
    ):
        raise ValueError("missing or duplicated M8 run")
    pairs = []
    for t in TARGETS:
        for first, second in combinations(MODELS, 2):
            for s in cfg.seeds:
                a, b = index[t, first, s], index[t, second, s]
                diff = {
                    k: a[k] - b[k]
                    for k in (
                        "mse",
                        "rmse",
                        "sphere_mse",
                        "degree_two_error",
                        "fit_seconds",
                        "training",
                        "observables",
                    )
                }
                pairs.append(dict(target=t, model=f"{first}-{second}", seed=s, **diff))
    return dict(
        rows=rows,
        statistics=aggregate(rows),
        paired=pairs,
        paired_statistics=aggregate(pairs),
    )


def measurement_controls(points, weights) -> tuple[dict, Counter]:
    """Use only degrees 0–2 for projection and verify the cubic remainder directly."""
    angles = cartesian_to_spherical(points)
    z = points[:, 2]
    results = {}
    cost = Counter()
    # Compare local and product observables in a single broadcast per preparation.
    for n, cnot, items in [
        (1, False, [("Z", [0])]),
        (2, False, [("ZZ", [0, 1])]),
        (3, False, [("ZII", [0]), ("ZIZ", [0, 2]), ("ZZZ", [0, 1, 2])]),
        (2, True, [("control", [0]), ("target", [1])]),
    ]:
        circuit = VariationalCircuit(
            n, rotations=("RY",), encoder=parallel_bloch_encode
        )
        products = [[("Z", wire) for wire in wires] for _, wires in items]
        params = np.zeros(circuit.parameter_shape) if cnot else None
        measured = circuit.batch_expectations(params, products, angles)
        cost.update(
            logical=circuit.backend.logical_evaluations,
            batches=circuit.backend.measurement_batches,
            observables=circuit.backend.observable_evaluations,
        )
        for (label, wires), values in zip(items, measured.T, strict=True):
            order = 2 if label == "target" else len(wires)
            metrics = sphere_metrics(points, weights, values, np.zeros(9))
            metrics.pop("sphere_mse")
            metrics["max_error"] = float(np.max(abs(values - z**order)))
            if order == 3:
                p3 = (5 * z**3 - 3 * z) / 2
                remainder = values - harmonic_combination(
                    points, metrics["coefficients"]
                )
                metrics["legendre_error"] = float(np.max(abs(remainder - 2 * p3 / 5)))
            results[label] = metrics
    return results, cost


def optimal_controls(points, weights) -> tuple[dict, Counter]:
    """Translate the extremal directions into actual RX/RY gate settings."""
    results = {}
    cost = Counter()
    for t in TARGETS:
        c = dataset(t, 1, 0).coefficients
        q = degree_two_matrix(c[4:])
        a, b, floor = optimal_directions(q)
        model = make_model("double", Settings.rotations, 0)
        model.parameters = [[direction_angles(a), direction_angles(b)]]
        v = model.predict(cartesian_to_spherical(points))
        cost.update(counts(model))
        grid = sphere_metrics(points, weights, v, c)
        single = sphere_metrics(points, weights, points[:, 2], c)
        np.testing.assert_allclose(
            [grid["sphere_mse"], single["sphere_mse"]],
            [floor, single_copy_mse(q)],
            atol=1e-12,
            rtol=0,
        )
        results[t] = dict(
            matrix=q.tolist(),
            a=a.tolist(),
            b=b.tolist(),
            t=float(a @ b),
            single=single_copy_mse(q),
            double=floor,
            single_grid=single["sphere_mse"],
            double_grid=grid["sphere_mse"],
            max_error=float(np.max(abs(v - (points @ a) * (points @ b)))),
            parameters=model.parameters.tolist(),
            coefficients=grid["coefficients"],
        )
    return results, cost


def feature_span(model, points) -> dict:
    """Check a change of basis on the grid, without fitting any target labels."""
    features = model.circuit.batch_expectations(
        model.quantum_parameters, model.products, cartesian_to_spherical(points)
    )
    basis = real_harmonics(points)[:, [0, 4, 5, 6, 7, 8]]
    transform, _, rank, singular = np.linalg.lstsq(features, basis, rcond=None)
    return dict(
        rank=int(rank),
        augmented_rank=int(
            np.linalg.matrix_rank(np.column_stack([features, np.ones(len(points))]))
        ),
        singular=singular.tolist(),
        max_error=float(np.max(abs(features @ transform - basis))),
        angles=None
        if model.quantum_parameters is None
        else model.quantum_parameters.tolist(),
    )


def frames(source: Path, cfg: Settings, points) -> tuple[dict, Counter]:
    results = {}
    cost = Counter()
    for key in ("raw", "local_1", "local_2"):
        model = make_model("fixed" if key == "raw" else "joint", cfg.rotations, 0)
        if key != "raw":
            params = model.parameters
            params[:6] = (
                [0.2, -0.4, 0.7, 0.8, 0.1, -0.6]
                if key == "local_1"
                else [1.0, 0.5, -1.0, -0.3, 0.6, 0.2]
            )
            model.parameters = params
        results[key] = feature_span(model, points)
        cost.update(counts(model))
    for target in TARGETS:
        for seed in cfg.seeds:
            model = load_checkpoint(
                source / target / "joint" / str(seed) / "checkpoint.npz"
            ).trainer.model
            results[f"{target}_{seed}"] = feature_span(model, points)
            cost.update(counts(model))
    return results, cost


def classical(data, split, points, weights) -> dict:
    """The supervised fit receives only the training rows."""
    tr, val, test = split
    start = perf_counter()
    c = fit_harmonics(data.points[tr], data.targets[tr])
    elapsed = perf_counter() - start
    predictions = real_harmonics(data.points)[:, 4:] @ c
    values = real_harmonics(points)[:, 4:] @ c
    return dict(
        target=data.target,
        model="least_squares",
        seed=data.seed,
        train=mse(predictions[tr], data.targets[tr]).value,
        validation=mse(predictions[val], data.targets[val]).value,
        **asdict(regression_metrics(data.targets[test], predictions[test])),
        **sphere_metrics(points, weights, values, data.coefficients),
        fitted=c.tolist(),
        fit_seconds=elapsed,
        logical=0,
    )


def zonal_run(source, folder, cfg, seed, design, points, weights) -> tuple[dict, dict]:
    """Use the original trainer and only estimate a full training gradient at start."""
    copies, depth, strategy = design
    name = "single" if copies == 1 else "double"
    folder.mkdir(parents=True, exist_ok=True)
    data = dataset("zonal", cfg.samples, seed)
    x, y = data.angles, data.targets
    split = random_split(cfg.samples, seed=seed + 1)
    tr, val, test = split
    base = make_model(name, cfg.rotations, seed + 3)
    arch = replace(base.config, num_layers=depth)
    initial = initialize_parameters(
        arch.parameter_shape,
        strategy,
        seed=seed + 3,
        std=0.5 if strategy == "normal" else None,
    )
    model = QNNRegressor(arch, initial)
    training = TrainingConfig(
        epochs=cfg.epochs, batch_size=cfg.batch_size, seed=seed + 2, loss="mse"
    )
    reuse = depth == 1 and strategy == "normal"
    info = dict(
        seed=seed,
        init=strategy,
        initial_parameters=initial.tolist(),
        architecture=asdict(arch),
        training=asdict(training),
        resources=resources(model),
        optimizer="Adam",
        learning_rate=cfg.learning_rate,
        indices={k: v.tolist() for k, v in split._asdict().items()},
        reused=reuse,
    )
    write_json(folder / "config.json", info)
    loss, grad, diagnostic = spherical_gradient(
        model, x[tr], y[tr], mse, training.method, training.finite_difference_step
    )
    if reuse:
        path = source / "zonal" / name / str(seed)
        saved = _read(path / "config.json")
        for key in (
            "initial_parameters",
            "architecture",
            "training",
            "indices",
            "optimizer",
            "learning_rate",
        ):
            if saved[key] != json.loads(json.dumps(info[key])):
                raise ValueError(f"M8 mismatch for {key}")
        result = _read(path / "result.json")
        summary = result["summary"]
        history = result["history"]["history"]
        # Only the new gradient diagnostic contributes to M9 cost here.
    else:
        trainer = Trainer(model, Adam(cfg.learning_rate), training)

        def progress(epoch):
            with (folder / "epochs.jsonl").open("a") as stream:
                print(json.dumps(asdict(epoch), allow_nan=False), file=stream)

        start = perf_counter()
        fit = trainer.fit(x[tr], y[tr], x[val], y[val], progress=progress)
        duration = perf_counter() - start
        save_checkpoint(folder / "checkpoint.npz", trainer, fit)
        history = asdict(fit)["history"]
        predicted = model.predict(x[test])
        grid = sphere_metrics(
            points,
            weights,
            model.predict(cartesian_to_spherical(points)),
            data.coefficients,
        )
        summary = dict(
            **grid,
            **asdict(regression_metrics(y[test], predicted)),
            best_epoch=fit.best_epoch,
            fit_seconds=duration,
            training=sum(e.training_evaluations for e in fit.history),
            updates=sum(e.updates for e in fit.history),
        )
        write_json(
            folder / "fit.json",
            dict(
                history=history,
                selected=model.parameters.tolist(),
                predictions=predicted.tolist(),
                metrics=summary,
            ),
        )
    np.testing.assert_allclose(loss, history[0]["train"]["loss"], atol=1e-12)
    selected = history[summary["best_epoch"]]
    label = f"{name}-{depth}" if strategy == "normal" else strategy
    row = dict(
        target="zonal",
        model=label,
        seed=seed,
        parameters=initial.size,
        initial_loss=loss,
        initial_gradient=float(np.linalg.norm(grad)),
        magnitudes=abs(grad).ravel().tolist(),
        final_validation=history[-1]["validation"]["loss"],
        selected_validation=selected["validation"]["loss"],
        mean_gradient=float(np.mean([h["mean_gradient_norm"] for h in history[1:]])),
        diagnostic=diagnostic,
        **{
            k: summary[k]
            for k in (
                "training",
                "updates",
                "fit_seconds",
                "best_epoch",
                "rmse",
                "sphere_mse",
                "power",
                "coefficients",
                "degree_two_error",
            )
        },
    )
    cost = counts(model)
    expected = (
        diagnostic
        if reuse
        else (
            diagnostic
            + row["training"]
            + len(history) * (len(tr) + len(val))
            + len(test)
            + len(points)
        )
    )
    if cost["logical"] != expected:
        raise ArithmeticError("inconsistent study evaluation count")
    write_json(folder / "result.json", dict(row=row, cost=cost, history=history))
    return row, cost


def study(source: Path, root: Path, cfg: Settings) -> dict:
    """Run a frozen protocol sequentially. Keep partial histories on interruption."""
    start = perf_counter()
    plan = budget(cfg)
    print("Expected new quantum work", plan, flush=True)
    if source.resolve() in (root.resolve(), *root.resolve().parents):
        raise ValueError("choose an output outside the M8 source")
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("choose a fresh output directory to retain previous runs")
    write_json(
        root / "config.json",
        dict(source=str(source), settings=asdict(cfg), design=DESIGN, plan=plan),
    )
    m8 = reanalyze(source, cfg)
    points, weights = sphere_quadrature(cfg.nodes, 2 * cfg.nodes)
    measurements, cost = measurement_controls(points, weights)
    opt, control_cost = optimal_controls(points, weights)
    cost.update(control_cost)
    spans, frame_cost = frames(source, cfg, points)
    cost.update(frame_cost)
    gaps = []
    for r in m8["rows"]:
        name = r["model"]
        if name in ("single", "double"):
            floor = opt[r["target"]][name]
            gaps.append(
                dict(
                    target=r["target"],
                    model=name,
                    seed=r["seed"],
                    floor=floor,
                    observed=r["sphere_mse"],
                    excess=r["sphere_mse"] - floor,
                )
            )
    write_json(root / "m8.json", dict(**m8, gaps=gaps, gap_statistics=aggregate(gaps)))
    controls = dict(
        optima=opt, measurements=measurements, frames=spans, cost=dict(cost)
    )
    write_json(root / "controls.json", controls)
    baselines = [
        classical(
            dataset(t, cfg.samples, s),
            random_split(cfg.samples, seed=s + 1),
            points,
            weights,
        )
        for t in TARGETS
        for s in cfg.seeds
    ]
    write_json(
        root / "classical.json", dict(rows=baselines, statistics=aggregate(baselines))
    )
    runs, failures = [], []
    for seed in cfg.seeds:
        for design in DESIGN:
            n, d, init = design
            key = f"{seed}/{n}-{d}-{init}"
            try:
                row, extra = zonal_run(
                    source, root / key, cfg, seed, design, points, weights
                )
                cost.update(extra)
                runs.append(row)
                print(f"{key} sphere MSE {row['sphere_mse']:.7g}", flush=True)
            except Exception as error:
                failures.append(dict(run=key, error=repr(error)))
                print(failures[-1], flush=True)
            report = dict(
                rows=runs,
                statistics=aggregate(runs),
                failures=failures,
                cost=dict(cost),
                seconds=perf_counter() - start,
            )
            write_json(root / "summary.json", report)
    if failures or cost["logical"] != plan["logical"]:
        raise RuntimeError(
            f"check {root / 'summary.json'} for failures or count mismatch"
        )
    return report
