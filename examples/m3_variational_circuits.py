"""Run with uv run python examples/m3_variational_circuits.py."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from qnn.quantum import (
    VariationalCircuit,
    angle_encode,
    entanglement_edges,
    initialize_parameters,
)

PLOT = Path(__file__).resolve().parents[1] / "artifacts" / "m3" / "ry_sweep.png"


def show(model: VariationalCircuit, params: np.ndarray) -> None:
    """Print a gate diagram and exact predictions without rounding the inputs."""
    print(f"Parameter count = {model.parameter_count}, shape = {model.parameter_shape}")
    print(model.draw(params))
    print("Probabilities", model.probabilities(params))
    print(
        "⟨Z⟩ by active wire",
        model.expectations(params, [("Z", w) for w in model.layer.wires]),
    )


def plot_sweep(model: VariationalCircuit) -> None:
    """Compare exact backend evaluations with the single-qubit prediction."""
    angles = np.linspace(0, 2 * np.pi, 33)
    measured = np.array(
        [model.expectations([[[theta]]], [("Z", 0)])[0] for theta in angles]
    )
    error = np.max(np.abs(measured - np.cos(angles)))
    print(f"Max |⟨Z⟩ − cos(θ)| over {angles.size} angles = {error:.2e}")

    # A standalone Figure writes a PNG without opening a window.
    fig = Figure(figsize=(8, 4.6), layout="constrained")
    ax = fig.subplots()
    smooth = np.linspace(0, 2 * np.pi, 401)
    ax.plot(smooth, np.cos(smooth), color="#26578c", linewidth=2.4, label="cos(θ)")
    ax.scatter(
        angles,
        measured,
        color="#b74921",
        edgecolors="white",
        s=40,
        label="QuantumBackend",
        zorder=3,
    )
    ax.set_title(
        "Pauli-Z expectation after a single Y rotation",
        loc="left",
        pad=14,
        fontsize=15,
        fontweight="bold",
    )
    ax.set_xlabel("RY angle θ (radians)")
    ax.set_ylabel("Pauli-Z expectation ⟨Z⟩")
    ax.set_xticks(np.linspace(0, 2 * np.pi, 5), ["0", "π/2", "π", "3π/2", "2π"])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_ylim(-1.12, 1.12)
    ax.axhline(0, color="#8692a1", linewidth=0.9)
    ax.grid(color="#dce3ea", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", framealpha=1, edgecolor="none")
    PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOT, dpi=160)
    print(f"Saved {PLOT}")


def main() -> None:
    """Demonstrate architecture, initialization and the forward pass."""
    print("1. One trainable RY at π/3")
    single = VariationalCircuit(1, rotations=("RY",))
    show(single, np.array([[[np.pi / 3]]]))

    print("\n2. The same two rotations with and without a CNOT")
    pair = np.array([[[np.pi / 2], [0.0]]])
    for pattern in ("none", "linear"):
        model = VariationalCircuit(2, rotations=("RY",), entanglement=pattern)
        print(f"\n{pattern}")
        show(model, pair)
        print("State", np.real_if_close(model.state(pair)))

    print("\n3. Four qubits, two layers of RX, RY, RZ and a CZ ring")
    four = VariationalCircuit(4, 2, entanglement="ring", entangling_gate="CZ")
    show(four, initialize_parameters(four.parameter_shape, "uniform", seed=7))

    print("\n4. Ordered connections for four wires")
    for pattern in ("none", "linear", "ring", "full"):
        print(f"{pattern:6} {entanglement_edges(range(4), pattern)}")

    print("\n5. Initial angles on the first wire of the first layer (seed 7)")
    for strategy in ("zeros", "uniform", "normal", "small"):
        params = initialize_parameters(four.parameter_shape, strategy, seed=7)
        print(f"{strategy:7} {params[0, 0]}")

    print("\n6. Change only the RY parameter. The expected output is cos(θ).")
    for theta in (0, np.pi / 2, np.pi):
        z = single.expectations([[[theta]]], [("Z", 0)])[0]
        print(f"θ = {theta:.6f} rad    ⟨Z⟩ = {z:.6f}")
    plot_sweep(single)

    print("\n7. Features → angle encoding → variational layer → ordered readout")
    pipeline = VariationalCircuit(2, rotations=("RY",), encoder=angle_encode)
    features = np.array([np.pi / 6, np.pi / 3])
    params = np.array([[[np.pi / 6], [0.0]]])
    outputs = [("Z", 1), ("X", 0), ("Z", 0)]
    print("Features", features)
    print(f"{pipeline.parameter_count} trainable angles", params.ravel())
    print(pipeline.draw(params, features))
    print("Probabilities", pipeline.probabilities(params, features))
    print(outputs, pipeline.expectations(params, outputs, features))


if __name__ == "__main__":
    with np.printoptions(precision=6, suppress=True):
        main()
