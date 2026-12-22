"""Fit a small QNN, verify its checkpoint and plot the selected classifier."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from matplotlib.figure import Figure

from qnn.data import Preprocessor, make_dataset, stratified_split
from qnn.learning import (
    Adam,
    ClassifierConfig,
    EpochResult,
    GradientDescent,
    Momentum,
    QNNClassifier,
    Trainer,
    TrainingConfig,
    TrainingResult,
    load_checkpoint,
    save_checkpoint,
)
from qnn.quantum import initialize_parameters

COLORS = ("#145f87", "#bd4b18")
OPTIMIZERS = {"adam": Adam, "gd": GradientDescent, "momentum": Momentum}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--dataset",
        choices=("linear", "xor", "circles", "both"),
        default="both",
        help="both runs linear and XOR",
    )
    parser.add_argument("--samples", type=int, default=80)
    parser.add_argument("--noise", type=float, default=0.15)
    parser.add_argument("--scale", type=float, default=1.1)
    parser.add_argument(
        "--qubits", type=int, default=2, help="one uses x0 only, extra wires get zero"
    )
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument(
        "--rotations", nargs="+", choices=("RX", "RY", "RZ"), default=["RY"]
    )
    parser.add_argument(
        "--entanglement", choices=("none", "linear", "ring", "full"), default="linear"
    )
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="adam")
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--resolution", type=int, default=32, help="boundary samples per axis"
    )
    args = parser.parse_args()
    if args.qubits < 1:
        parser.error("qubits must be positive")
    if args.resolution < 2:
        parser.error("resolution must be at least two")
    return args


def inputs(points: np.ndarray, qubits: int) -> np.ndarray:
    """Match two plot coordinates to the requested number of angle features."""
    return np.pad(points[:, :qubits], ((0, 0), (0, max(0, qubits - 2))))


def plots(
    folder: Path,
    x: np.ndarray,
    y: np.ndarray,
    result: TrainingResult,
    model: QNNClassifier,
    confusion: tuple,
    resolution: int,
) -> int:
    """Return the number of extra model calls for the decision surface."""

    def chart(title, xlabel, ylabel):
        fig = Figure(figsize=(6.4, 4.2), layout="constrained")
        ax = fig.subplots()
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        return fig, ax

    def save(fig, name):
        fig.savefig(folder / f"{name}.png", dpi=150)

    def points(ax):
        for label, marker in enumerate(("o", "^")):
            ax.scatter(
                *x[y == label].T,
                marker=marker,
                color=COLORS[label],
                label=f"Class {label}",
                edgecolors="white",
                linewidths=0.7,
            )
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))

    title = folder.name.upper() if folder.name == "xor" else folder.name.title()
    fig, ax = chart(f"{title} dataset · {len(y)} samples", "Feature 0", "Feature 1")
    points(ax)
    save(fig, "dataset")

    epochs = np.arange(len(result.history))
    for metric in ("loss", "accuracy"):
        fig, ax = chart(
            f"{title} · {metric} at fixed epoch parameters",
            "Epoch",
            "BCE" if metric == "loss" else "Accuracy",
        )
        for split, color, marker in zip(
            ("train", "validation"), COLORS, ("o", "s"), strict=True
        ):
            series = [getattr(r, split) for r in result.history]
            values = [
                r.loss if metric == "loss" else r.metrics.accuracy for r in series
            ]
            ax.plot(
                epochs,
                values,
                marker=marker,
                color=color,
                label=split.title(),
                linestyle="-" if split == "train" else "--",
                markerfacecolor="none" if split == "validation" else color,
            )
        ax.axvline(
            result.selected_epoch, color="#506070", ls=":", label="Selected epoch"
        )
        if metric == "accuracy":
            ax.set_ylim(-0.03, 1.05)
        ax.legend()
        save(fig, metric)
    fig, ax = chart(
        f"{title} · average minibatch gradient norm", "Epoch", "Mean L2 norm"
    )
    ax.plot(
        epochs[1:],
        [r.mean_gradient_norm for r in result.history[1:]],
        color=COLORS[0],
        marker="o",
    )
    save(fig, "gradient_norm")

    fig, ax = chart(
        f"{title} · held-out test counts", "Predicted class", "Actual class"
    )
    ax.imshow(confusion, cmap="Blues", vmin=0)
    ax.set(xticks=[0, 1], yticks=[0, 1])
    for (i, j), count in np.ndenumerate(confusion):
        ax.text(
            j,
            i,
            str(count),
            ha="center",
            va="center",
            fontsize=18,
            color="white" if count > np.max(confusion) / 2 else "black",
        )
    save(fig, "confusion_matrix")

    a, b = np.meshgrid(
        *(np.linspace(col.min() - 0.25, col.max() + 0.25, resolution) for col in x.T)
    )
    grid = inputs(np.column_stack((a.ravel(), b.ravel())), model.config.num_qubits)
    prob = model.predict_proba(grid).reshape(a.shape)
    fig, ax = chart(f"{title} · selected decision boundary", "Feature 0", "Feature 1")
    surface = ax.contourf(
        a, b, prob, levels=np.linspace(0, 1, 21), cmap="RdBu_r", alpha=0.65
    )
    threshold = model.config.threshold
    if prob.min() < threshold < prob.max():
        ax.contour(a, b, prob, levels=[threshold], colors="#222222")
    points(ax)
    fig.colorbar(surface, ax=ax, location="bottom", label="Probability of class 1")
    save(fig, "decision_boundary")
    return prob.size


def progress(record: EpochResult) -> None:
    train, val = record.train, record.validation
    print(
        f"Epoch {record.epoch:2d} train {train.loss:.6f} / {train.metrics.accuracy:.3f}"
        f"  validation {val.loss:.6f} / {val.metrics.accuracy:.3f}"
        f"  updates {record.updates}"
    )


def run(name: str, args: argparse.Namespace) -> None:
    x, y = make_dataset(name, args.samples, noise=args.noise, seed=args.seed)
    train, val, test = stratified_split(y, seed=args.seed)
    if name == "xor" and (args.qubits < 2 or args.entanglement == "none"):
        print("This readout cannot combine both XOR features with these settings.")
    if name == "circles":
        print("The default single-layer control readout sees only feature 0.")
    raw = inputs(x, args.qubits)
    prep = Preprocessor.fit(raw[train], scale=args.scale)
    # CNOT leaves Z0 unchanged. Its Z1 readout contains the product needed for XOR.
    config = ClassifierConfig(
        args.qubits,
        args.layers,
        tuple(args.rotations),
        entanglement=args.entanglement,
        wire=int(name == "xor" and args.qubits >= 2),
    )
    settings = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        patience=args.patience,
    )
    p = int(np.prod(config.parameter_shape))
    estimate = (
        args.epochs * len(train) * (1 + 2 * p)
        + (args.epochs + 1) * (len(train) + len(val))
        + 2 * (len(val) + len(test))
        + args.resolution**2
    )
    print(
        f"\n{name} · {p} angles, split {len(train)}/{len(val)}/{len(test)}, "
        f"up to {estimate} logical evaluations",
        flush=True,
    )
    initial = initialize_parameters(
        config.parameter_shape, "uniform", seed=args.seed, low=0.25, high=0.35
    )
    model = QNNClassifier(config, initial, preprocessing=prep)
    trainer = Trainer(model, OPTIMIZERS[args.optimizer](args.learning_rate), settings)
    start = perf_counter()
    result = trainer.fit(raw[train], y[train], raw[val], y[val], progress=progress)
    elapsed = perf_counter() - start
    folder = Path("artifacts/m6") / name
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "checkpoint.npz"
    save_checkpoint(path, trainer, result)
    loaded = load_checkpoint(path).trainer
    before = model.predict_proba(raw[val])
    after = loaded.model.predict_proba(raw[val])
    np.testing.assert_array_equal(after, before)

    # Freeze selection before evaluating either the baseline or the selected test model.
    baseline = QNNClassifier(config, initial, preprocessing=prep)
    initial_test = Trainer(
        baseline, OPTIMIZERS[args.optimizer](args.learning_rate), settings
    ).evaluate(raw[test], y[test])
    final_test = loaded.evaluate(raw[test], y[test])
    visual = plots(
        folder,
        x,
        y,
        result,
        model,
        final_test.metrics.confusion_matrix,
        args.resolution,
    )
    counts = {
        "training": sum(r.training_evaluations for r in result.history),
        "train_metrics": sum(r.train.evaluations for r in result.history),
        "validation": sum(r.validation.evaluations for r in result.history),
        "checkpoint_verification": before.size + after.size,
        "test_initial": initial_test.evaluations,
        "test_selected": final_test.evaluations,
        "visualization": visual,
    }
    summary = dict(
        selected_epoch=result.selected_epoch,
        epochs=len(result.history) - 1,
        updates=sum(r.updates for r in result.history),
        selected_steps=loaded.optimizer.steps,
        fit_seconds=elapsed,
        checkpoint_verified=True,
        initial_test=asdict(initial_test),
        test=asdict(final_test),
        evaluations=counts,
        total_evaluations=sum(counts.values()),
    )
    experiment = dict(
        vars(args),
        dataset=name,
        architecture=asdict(config),
        training=asdict(settings),
        indices=dict(train=train.tolist(), validation=val.tolist(), test=test.tolist()),
        mean=prep.mean.tolist(),
        std=prep.std.tolist(),
        initial_parameters=initial.tolist(),
        selected_parameters=model.parameters.tolist(),
    )
    for filename, data in (
        ("experiment", experiment),
        ("metrics", dict(summary, **asdict(result))),
    ):
        (folder / f"{filename}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps(summary, indent=2))
    print(f"Saved {folder}")


if __name__ == "__main__":
    args = arguments()
    for dataset_name in (
        ("linear", "xor") if args.dataset == "both" else (args.dataset,)
    ):
        run(dataset_name, args)
