"""Run with uv run python examples/m4_quantum_gradients.py."""

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from qnn.differentiation import (
    check_gradients,
    finite_difference,
    parameter_shift,
    vector_jacobian_product,
)
from qnn.quantum import VariationalCircuit, angle_encode, initialize_parameters

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts" / "m4"
NAVY, TEAL, ORANGE = "#193b5e", "#007970", "#b3481e"
Z = [("Z", 0)]


def chart(title: str, x_label: str, y_label: str) -> Axes:
    """Create a standalone headless figure with consistent axis styling."""
    fig = Figure(figsize=(8.5, 5), layout="constrained")
    ax = fig.subplots()
    ax.set_title(title, loc="left", color=NAVY, pad=14, fontsize=15, fontweight="bold")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_axisbelow(True)
    ax.grid(color="#dce3ea", linewidth=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def save(ax: Axes, filename: str) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / filename
    ax.figure.savefig(path, dpi=160)
    print(f"Saved {path}")


def polynomial_example() -> None:
    print("1. Classical polynomial f(a, b) = a²b + 3b")
    result = finite_difference(lambda x: x[0] ** 2 * x[1] + 3 * x[1], [2, -3])
    print("At (2, −3), [2ab, a² + 3] =", result.gradient)
    print("Function evaluations", result.evaluations)


def rotation_example(model: VariationalCircuit) -> None:
    print("\n2–3. One RY gate gives ⟨Z⟩ = cos(θ), with derivative −sin(θ)")
    angles = np.linspace(-np.pi, np.pi, 33)
    numerical, shifted = [], []
    fd_calls = shift_calls = 0
    for theta in angles:
        params = np.array([[[theta]]])
        fd = finite_difference(lambda p: model.expectations(p, Z), params)
        ps = parameter_shift(model, params, Z)
        numerical.append(fd.gradient.item())
        shifted.append(ps.gradient.item())
        fd_calls += fd.evaluations
        shift_calls += ps.evaluations

    expected = -np.sin(angles)
    print("   θ       analytical    central       shift")
    for i in (8, 16, 20, 24):
        print(
            f"{angles[i]:7.4f}    {expected[i]:10.7f}  "
            f"{numerical[i]:10.7f}  {shifted[i]:10.7f}"
        )
    fd_error = np.max(np.abs(numerical - expected))
    shift_error = np.max(np.abs(shifted - expected))
    print(f"Finite differences   {fd_calls} calls, max error {fd_error:.3e}")
    print(f"Parameter-shift      {shift_calls} calls, max error {shift_error:.3e}")

    ax = chart(
        "Derivative of the RY circuit's Z expectation", "Angle θ (radians)", "d⟨Z⟩ / dθ"
    )
    smooth = np.linspace(-np.pi, np.pi, 401)
    ax.plot(smooth, -np.sin(smooth), color=NAVY, lw=2, label="Analytical  −sin(θ)")
    # Alternate markers to expose coincident curves. Both methods use every angle.
    ax.plot(
        angles,
        numerical,
        "s",
        markevery=(0, 2),
        color=TEAL,
        mfc="white",
        mew=1.7,
        label="Central difference",
    )
    ax.plot(
        angles,
        shifted,
        "o",
        markevery=(1, 2),
        color=ORANGE,
        mec="white",
        label="Parameter-shift",
    )
    ax.set_xticks(np.linspace(-np.pi, np.pi, 5), ["−π", "−π/2", "0", "π/2", "π"])
    ax.set_ylim(-1.16, 1.44)
    ax.legend(loc="upper center", ncols=3, edgecolor="none")
    save(ax, "ry_derivatives.png")


def entangled_example() -> None:
    print("\n4–6. RY(a), RY(b), CNOT and three ordered expectations")
    model = VariationalCircuit(2, rotations=("RY",))
    params = np.array([[[np.pi / 3], [np.pi / 4]]])
    obs = [("Z", 0), ("Z", 1), ("X", 0)]
    y = model.expectations(params, obs)
    result = parameter_shift(model, params, obs)
    print(model.draw(params))
    print("Outputs [Z₀, Z₁, X₀]", y)
    print("Jacobian with columns a, b\n", result.jacobian)
    print(f"Forward calls = 1, shifted calls = {result.evaluations}")

    # g(y) = y₀² + 3 y₁ + y₂. Only the quantum outputs use parameter-shift.
    upstream = np.array([2 * y[0], 3, 1])
    gradient = vector_jacobian_product(result.jacobian, upstream, params.shape)

    def composite(p):
        u, v, w = model.expectations(p, obs)
        return u**2 + 3 * v + w

    reference = finite_difference(composite, params)
    print("For g(y) = y₀² + 3y₁ + y₂, upstream =", upstream)
    print("Chain rule gradient", gradient.ravel())
    print("Full expression central difference", reference.gradient.ravel())
    print("Extra verification calls", reference.evaluations)


def multilayer_example() -> None:
    print("\n7. Check two layers on three wires with a CZ ring")
    model = VariationalCircuit(
        3, 2, encoder=angle_encode, entanglement="ring", entangling_gate="CZ"
    )
    params = initialize_parameters(model.parameter_shape, "uniform", seed=7)
    report = check_gradients(
        model, params, [("X", 2), ("Y", 0), ("Z", 1)], features=[0.2, -0.3, 0.7]
    )
    print(f"{model.parameter_count} parameters, passed = {report.passed}")
    print(f"Max absolute error  {report.max_absolute_error:.3e}")
    print(f"Mean absolute error {report.mean_absolute_error:.3e}")
    print(f"Max relative error  {report.max_relative_error:.3e}")
    print("Mismatches", report.mismatches)
    print(
        "Evaluations (shift, central)",
        report.shift_evaluations,
        report.finite_difference_evaluations,
    )


def step_sweep(model: VariationalCircuit) -> None:
    print("\n8. Finite-difference step size at θ = π/3")
    theta = np.pi / 3
    steps = np.logspace(-13, 0, 27)
    results = [
        finite_difference(lambda p: model.expectations(p, Z), [[[theta]]], step=h)
        for h in steps
    ]
    errors = np.abs(np.array([r.gradient.item() for r in results]) + np.sin(theta))
    best = np.argmin(errors)
    for i in (0, best, -1):
        print(f"h = {steps[i]:.3e}   absolute error = {errors[i]:.3e}")
    print("Total calls", sum(r.evaluations for r in results))

    ax = chart(
        "Central difference error at θ = π/3",
        "Step size h",
        "Absolute derivative error",
    )
    ax.loglog(steps, errors, "o-", color=TEAL, markersize=5, lw=1.8)
    ax.scatter(
        steps[best], errors[best], color=ORANGE, edgecolor="white", s=100, zorder=3
    )
    ax.annotate(
        f"Smallest sampled error\nh = {steps[best]:.2g}",
        (steps[best], errors[best]),
        xytext=(-65, 5),
        ha="right",
        arrowprops={"arrowstyle": "->", "color": ORANGE},
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
        textcoords="offset points",
        color=ORANGE,
        fontweight="bold",
    )
    save(ax, "finite_difference_error.png")


def evaluation_sweep() -> None:
    print("\n9. Model evaluations for two simultaneous outputs")
    counts = []
    print("Parameters    Shift    Central    Both")
    for layers in (1, 2, 4, 8, 12, 16):
        model = VariationalCircuit(1, layers, rotations=("RY",))
        params = initialize_parameters(model.parameter_shape, "small", seed=7)
        report = check_gradients(model, params, [("Z", 0), ("X", 0)])
        p = model.parameter_count
        shift, fd = report.shift_evaluations, report.finite_difference_evaluations
        counts.append((p, shift, fd))
        print(f"{p:10} {shift:8} {fd:10} {shift + fd:7}")

    p, shift, fd = np.array(counts).T
    ax = chart(
        "Model calls for a two-output Jacobian",
        "Trainable parameters P",
        "Measured model calls",
    )
    ax.plot(p, shift + fd, "o-", color=NAVY, label="Combined calls")
    ax.plot(
        p, fd, "s-", color=TEAL, ms=9, mfc="white", mew=1.6, label="Central difference"
    )
    ax.plot(p, shift, "o", color=ORANGE, ms=5, label="Parameter-shift")
    ax.set_xticks(p)
    ax.set_yticks(np.arange(0, 65, 8))
    ax.legend(loc="upper left", edgecolor="none", framealpha=1)
    save(ax, "evaluation_counts.png")


if __name__ == "__main__":
    with np.printoptions(precision=8, suppress=True):
        single = VariationalCircuit(1, rotations=("RY",))
        polynomial_example()
        rotation_example(single)
        entangled_example()
        multilayer_example()
        step_sweep(single)
        evaluation_sweep()
