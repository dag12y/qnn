"""Two controlled regression tasks with known analytical Pauli readouts."""

import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from matplotlib.figure import Figure

from qnn.data import random_split
from qnn.learning import (
    GradientDescent,
    QNNRegressor,
    RegressorConfig,
    Trainer,
    TrainingConfig,
    TrainingResult,
    load_checkpoint,
    regression_metrics,
    save_checkpoint,
)
from qnn.quantum import initialize_parameters

DATA_SEED, SPLIT_SEED, SHUFFLE_SEED = 61, 7, 19
SAMPLES = 60
RATE = 0.25
BLUE, ORANGE = "#095e83", "#bb4619"


def target(x: np.ndarray, phases: np.ndarray) -> np.ndarray:
    """Adjacent RY angles add. The CNOT target multiplies the two Z means."""
    return np.prod(np.cos(x + phases), axis=1)


def phase_error(angles: np.ndarray, phases: np.ndarray) -> np.ndarray:
    """Shortest wrapped displacement, allowing two simultaneous cosine sign flips."""
    offsets = (0, np.pi) if len(phases) == 2 else (0,)
    errors = [
        (angles - phases - shift + np.pi) % (2 * np.pi) - np.pi for shift in offsets
    ]
    return min(errors, key=np.linalg.norm)


def diagnostics(
    folder: Path, result: TrainingResult, y: np.ndarray, predicted: np.ndarray
) -> None:
    """Plot cached epoch metrics and test predictions without extra calls."""
    fig = Figure(figsize=(6, 4), layout="constrained")
    ax = fig.subplots()
    epochs = np.arange(len(result.history))
    ax.semilogy(
        epochs,
        [r.train.loss for r in result.history],
        "o-",
        color=BLUE,
        label="Training",
    )
    ax.semilogy(
        epochs,
        [r.validation.loss for r in result.history],
        "s--",
        color=ORANGE,
        label="Validation",
    )
    ax.axvline(result.selected_epoch, ls=":", color="0.35", label="Selected epoch")
    ax.set(
        title="Mean squared error by epoch",
        xlabel="Epoch",
        ylabel="MSE (log scale)",
        xticks=epochs,
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(folder / "loss.png", dpi=150)

    fig = Figure(figsize=(5, 4.5), layout="constrained")
    ax = fig.subplots()
    ax.plot([-1, 1], [-1, 1], ls="--", color="0.4", label="Perfect agreement")
    ax.scatter(
        y,
        predicted,
        color=BLUE,
        edgecolors="white",
        s=54,
        label=f"{len(y)} test samples",
    )
    ax.set(
        title="Held-out predictions",
        xlabel="True function value",
        ylabel="Predicted value",
        aspect="equal",
        xlim=(-1.05, 1.05),
        ylim=(-1.05, 1.05),
    )
    ax.legend()
    fig.savefig(folder / "predicted_vs_actual.png", dpi=150)


def plot_function(folder: Path, model: QNNRegressor, phases: np.ndarray) -> int:
    """Evaluate one fresh grid, reusing predictions for the error plots."""
    if phases.size == 1:
        x = np.linspace(-np.pi, np.pi, 161)
        actual = target(x[:, None], phases)
        learned = model.predict(x[:, None])
        fig = Figure(figsize=(7, 5), layout="constrained")
        ax, err = fig.subplots(2, 1, sharex=True, height_ratios=[3, 1])
        ax.plot(x, actual, color=BLUE, lw=2.5, label="Target cos(x + 0.7)")
        ax.plot(
            x,
            learned,
            "o",
            color=ORANGE,
            markerfacecolor="none",
            markevery=5,
            label="QNN prediction",
        )
        ax.set(title="One-qubit phase fit", ylabel="Function value")
        ax.legend()
        err.axhline(0, color="0.6", lw=0.8)
        err.plot(x, learned - actual, color=ORANGE)
        err.set(xlabel="x (radians)", ylabel="Prediction\nminus target")
        fig.savefig(folder / "function.png", dpi=150)
        return learned.size

    x = np.linspace(-np.pi, np.pi, 33)
    a, b = np.meshgrid(x, x)
    grid = np.column_stack((a.ravel(), b.ravel()))
    actual = target(grid, phases).reshape(a.shape)
    learned = model.predict(grid).reshape(a.shape)

    def heatmap(ax, data, title, **kwargs):
        ax.set(
            title=title, xlabel="x₁ (radians)", ylabel="x₂ (radians)", aspect="equal"
        )
        return ax.pcolormesh(a, b, data, shading="nearest", **kwargs)

    fig = Figure(figsize=(9, 4), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, data, title in zip(
        axes, (actual, learned), ("Target product", "QNN prediction"), strict=True
    ):
        image = heatmap(ax, data, title, cmap="RdBu_r", vmin=-1, vmax=1)
    fig.colorbar(image, ax=axes, label="Function value", shrink=0.8)
    fig.savefig(folder / "functions.png", dpi=150)

    fig = Figure(figsize=(5.4, 4.4), layout="constrained")
    ax = fig.subplots()
    image = heatmap(
        ax, np.abs(learned - actual), "Two-qubit absolute error", cmap="magma", vmin=0
    )
    fig.colorbar(image, ax=ax, label="Absolute difference", shrink=0.85)
    fig.savefig(folder / "absolute_error.png", dpi=150)
    return learned.size


def run(name: str, phases: np.ndarray) -> None:
    folder = Path("artifacts/m6_1") / name
    folder.mkdir(parents=True, exist_ok=True)
    dim = len(phases)
    x = np.random.default_rng(DATA_SEED).uniform(-np.pi, np.pi, (SAMPLES, dim))
    y = target(x, phases)
    train, val, test = random_split(len(x), seed=SPLIT_SEED)
    architecture = RegressorConfig(
        dim, wire=dim - 1, entanglement="linear" if dim == 2 else "none"
    )
    initial = initialize_parameters(architecture.parameter_shape, "zeros")
    model = QNNRegressor(architecture, initial)
    settings = TrainingConfig(epochs=8, batch_size=10, loss="mse", seed=SHUFFLE_SEED)
    trainer = Trainer(model, GradientDescent(RATE), settings)
    started = perf_counter()
    result = trainer.fit(x[train], y[train], x[val], y[val])
    elapsed = perf_counter() - started

    # Only the selected checkpoint sees the test inputs. Reuse these predictions.
    path = folder / "checkpoint.npz"
    save_checkpoint(path, trainer, result)
    restored = load_checkpoint(path).trainer.model
    predicted = model.predict(x[test])
    reloaded = restored.predict(x[test])
    np.testing.assert_array_equal(reloaded, predicted)
    metrics = regression_metrics(y[test], reloaded)
    diagnostics(folder, result, y[test], reloaded)
    visual_calls = plot_function(folder, restored, phases)

    history = result.history
    counts = dict(
        training=sum(r.training_evaluations for r in history),
        train_metrics=sum(r.train.evaluations for r in history),
        validation=sum(r.validation.evaluations for r in history),
        test=predicted.size,
        checkpoint_verification=reloaded.size,
        visualization=visual_calls,
    )
    angles = restored.parameters.ravel()
    summary = dict(
        selected_epoch=result.selected_epoch,
        updates=sum(r.updates for r in history),
        fit_seconds=elapsed,
        initial_loss=[history[0].train.loss, history[0].validation.loss],
        selected_loss=[result.selected.train.loss, result.selected.validation.loss],
        test=asdict(metrics),
        learned_angles=angles.tolist(),
        wrapped_phase_errors=phase_error(angles, phases).tolist(),
        checkpoint_verified=True,
        evaluations=counts,
        total_evaluations=sum(counts.values()),
    )
    config = dict(
        name=name,
        samples=SAMPLES,
        data_seed=DATA_SEED,
        split_seed=SPLIT_SEED,
        indices=dict(train=train.tolist(), validation=val.tolist(), test=test.tolist()),
        input_range_radians=[-np.pi, np.pi],
        target_phases=phases.tolist(),
        initial_angles=initial.ravel().tolist(),
        architecture=asdict(architecture),
        preprocessing=None,
        target_scale=None,
        training=asdict(settings),
        optimizer="gd",
        learning_rate=RATE,
    )
    report = dict(
        summary,
        **asdict(result),
        test_targets=y[test].tolist(),
        test_predictions=reloaded.tolist(),
    )
    for filename, data in (("experiment", config), ("metrics", report)):
        (folder / f"{filename}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    print(f"{name} · target phases {phases} rad · losses [training, validation]")
    print(json.dumps(summary, indent=2))
    print(f"Saved {folder}")


if __name__ == "__main__":
    run("cosine", np.array([0.7]))
    run("product", np.array([0.4, -0.6]))
