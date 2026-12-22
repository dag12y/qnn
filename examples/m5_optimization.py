"""Run with uv run python examples/m5_optimization.py. No display is required."""

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from qnn.differentiation import finite_difference
from qnn.learning import (
    Adam,
    GradientDescent,
    Momentum,
    binary_cross_entropy,
    binary_cross_entropy_with_logits,
    expectation_to_probability,
    identity,
    learning_step,
    mae,
    mse,
    sigmoid,
)
from qnn.quantum import VariationalCircuit, angle_encode

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts" / "m5"
NAVY, TEAL, ORANGE = "#183c62", "#00766d", "#b3471d"


def chart(title: str, ylabel: str) -> Axes:
    """Create a standalone figure for one measured trajectory comparison."""
    fig = Figure(figsize=(8.5, 4.8), layout="constrained")
    ax = fig.subplots()
    ax.set_title(title, loc="left", color=NAVY, pad=14, fontsize=15, fontweight="bold")
    ax.set_xlabel("Completed optimization steps")
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(color="#dce3ea", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def save(ax: Axes, name: str) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / name
    ax.legend(edgecolor="none", framealpha=1)
    ax.figure.savefig(path, dpi=160)
    print(f"Saved {path}")


def loss_examples() -> None:
    print("1. Mean losses for target [0, 1] and M4 derivative checks")
    prediction = np.array([0.2, 0.7])
    target = np.array([0.0, 1.0])
    for loss in (mse, mae, binary_cross_entropy, binary_cross_entropy_with_logits):
        result = loss(prediction, target)
        numerical = finite_difference(
            lambda p, fn=loss: fn(p, target).value, prediction
        )
        error = np.max(np.abs(numerical.gradient - result.gradient))
        print(f"{loss.__name__} at {prediction}   loss = {result.value:.8f}")
        print(f"  gradient = {result.gradient}, max absolute error = {error:.3e}")

    print("\n2. Extreme logits with two confident errors")
    logits = np.array([-1000.0, 0.0, 1000.0])
    print("Logits", logits)
    print("Sigmoid", sigmoid(logits))
    print(
        "BCE with logits for [1, 0, 0]",
        binary_cross_entropy_with_logits(logits, [1, 0, 0]),
    )


def classical_example() -> None:
    print("\n3–6. Quadratic f(x,y) = (x−1)²/2 + 2(y+2)², minimum at (1,−2)")
    ax = chart("Three optimizers on the same quadratic", "Objective (log scale)")
    for label, optimizer, color in (
        ("Gradient descent", GradientDescent(0.1), NAVY),
        ("Momentum", Momentum(0.1, beta=0.7), TEAL),
        ("Adam", Adam(0.1), ORANGE),
    ):
        point = np.array([4.0, 1.0])
        values = []
        for step in range(101):
            x, y = point
            values.append(0.5 * (x - 1) ** 2 + 2 * (y + 2) ** 2)
            if step < 100:
                point = optimizer.step(point, [x - 1, 4 * (y + 2)])
        print(f"{label}   {optimizer.steps} updates   final point {point}")
        print(f"  objective {values[0]:.3f} → {values[-1]:.8e}")
        ax.semilogy(values, color=color, label=label, lw=2)
    save(ax, "classical_convergence.png")


def quantum_examples() -> None:
    print("\n7–9. One fixed sample, RY(feature) followed by RY(parameter)")
    model = VariationalCircuit(1, rotations=("RY",), encoder=angle_encode)
    features = np.array([0.2])
    observables = [("Z", 0)]
    loss_ax = chart("Loss on one fixed quantum input", "Mean loss (log scale)")
    prediction_ax = chart("Predictions approach their targets", "Model output")
    angle_ax = chart("Evolution of the trainable RY angle", "Trainable angle (radians)")
    for label, loss, activation, transform, target, color in (
        ("MSE", mse, "identity", identity, -0.5, NAVY),
        (
            "BCE",
            binary_cross_entropy,
            "probability",
            expectation_to_probability,
            1.0,
            ORANGE,
        ),
    ):
        params = np.array([[[0.6]]])
        optimizer = GradientDescent(0.2)
        predictions, losses, angles = [], [], [params.item()]
        calls = 0

        # Checking the complete scalar function uses two additional forward calls.
        def objective(p, fn=loss, readout=transform, y=target):
            outputs = model.expectations(p, observables, features)
            return fn(readout(outputs), [y]).value

        check = finite_difference(objective, params)
        print(f"\n{label}   target {target}   fixed feature {features.item()}")
        for step in range(40):
            result = learning_step(
                model,
                params,
                observables,
                [target],
                optimizer,
                features=features,
                loss=loss,
                activation=activation,
            )
            calls += result.evaluations
            predictions.append(result.prediction.item())
            losses.append(result.loss)
            params = result.updated_parameters
            angles.append(params.item())
            if step == 0:
                error = abs(result.gradient.item() - check.gradient.item())
                print(f"  first gradient {result.gradient.item():.10f}")
                print(f"  norm {result.gradient_norm:.10f}, FD error {error:.3e}")
                print(
                    f"  new angle {params.item():.10f}, "
                    f"update norm {result.update_norm:.10f}"
                )
                print(f"  first step calls {result.evaluations}")

        # Each step reports the input point. Measure the final point exactly once.
        final = transform(model.expectations(params, observables, features))
        calls += 1
        predictions.append(final.item())
        losses.append(loss(final, [target]).value)
        print(f"  prediction {predictions[0]:.10f} → {predictions[-1]:.10f}")
        print(f"  loss {losses[0]:.10e} → {losses[-1]:.10e}")
        print(f"  angle {angles[0]:.10f} → {angles[-1]:.10f}")
        print(f"  {optimizer.steps} steps and final readout = {calls} calls")
        print(
            f"  with {check.evaluations} FD calls = {calls + check.evaluations} total"
        )

        loss_ax.semilogy(losses, color=color, lw=2.3, label=label)
        prediction_ax.axhline(target, color=color, ls="--", alpha=0.75, lw=1.3)
        prediction_ax.plot(
            predictions, color=color, lw=2.3, label=f"{label} (target {target:g})"
        )
        angle_ax.plot(angles, color=color, lw=2.3, label=label)
    prediction_ax.set_ylim(-0.65, 1.15)
    save(loss_ax, "qnn_loss.png")
    save(prediction_ax, "qnn_prediction.png")
    save(angle_ax, "parameter_trajectory.png")


if __name__ == "__main__":
    with np.printoptions(precision=8, suppress=True):
        loss_examples()
        classical_example()
        quantum_examples()
