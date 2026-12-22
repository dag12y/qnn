"""Render M9 figures entirely from recorded data."""

import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from qnn.data import angular_grid, harmonic_combination

from .expressivity_study import STRATEGIES
from .plots import TITLES, _disk
from .spherical_learning import TARGETS, dataset

BLUE, TEAL, GOLD, RED = "#344d78", "#008577", "#c6870a", "#bf5142"


def _axes(n: int, title: str):
    fig = Figure(figsize=(5 * n, 4.2), layout="constrained")
    fig.suptitle(title, fontsize=14)
    axes = fig.subplots(1, n, squeeze=False)[0]
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    return fig, axes


def _dots(ax, x, values, color, label=None):
    """Seed order runs left to right, black whiskers show descriptive SD."""
    a = np.asarray(values)
    offset = np.linspace(-0.085, 0.085, len(a)) if len(a) > 1 else np.zeros(1)
    ax.scatter(x + offset, a, color=color, s=32, label=label, zorder=3)
    ax.errorbar(
        x, a.mean(), yerr=a.std(), fmt="_", ms=15, capsize=5, color="#172531", zorder=4
    )


def _floors(root, m8):
    fig, axes = _axes(
        2, "M8 population error and its excess above the analytical floor"
    )
    labels = []
    for i, t in enumerate(TARGETS):
        for j, m in enumerate(("single", "double")):
            group = [r for r in m8["gaps"] if r["target"] == t and r["model"] == m]
            pos = 2 * i + j
            labels.append(f"{TITLES[t]}\n{j + 1}Q")
            axes[0].bar(
                pos,
                group[0]["floor"],
                color="#d8e1ed",
                width=0.7,
                label="Floor" if pos == 0 else None,
            )
            for ax, key in zip(axes, ("observed", "excess"), strict=True):
                _dots(ax, pos, [r[key] for r in group], (BLUE, TEAL)[j])
    axes[0].legend()
    for ax, y in zip(axes, ("Sphere MSE", "Sphere MSE − floor"), strict=True):
        ax.set_xticks(range(6), labels, rotation=25, fontsize=9)
        ax.set_ylabel(y)
        ax.axhline(0, lw=0.6, color="gray")
    fig.savefig(root / "floors.png", dpi=190)


def _depth(root, rows):
    fig, axes = _axes(2, "Zonal task   /   one and two copies at matched layer counts")
    cost, plots = _axes(2, "Zonal task   /   cost per fit versus population error")
    for j, m in enumerate(("single", "double")):
        color = (BLUE, TEAL)[j]
        label = ("One copy", "Two copies")[j]
        for d in range(1, 4):
            group = [r for r in rows if r["model"] == f"{m}-{d}"]
            error = [r["sphere_mse"] for r in group]
            for ax, values in zip(
                axes, (error, [r["power"][2] for r in group]), strict=True
            ):
                _dots(
                    ax, d + (j - 0.5) * 0.27, values, color, label if d == 1 else None
                )
            for ax, key in zip(plots, ("training", "fit_seconds"), strict=True):
                x = [r[key] for r in group]
                ax.scatter(
                    x,
                    error,
                    color=color,
                    marker=["o", "^", "s"][d - 1],
                    s=48,
                    label=f"{label}, {d}L",
                    alpha=0.8,
                )
                ax.scatter(np.mean(x), np.mean(error), marker="+", color="black", s=70)
    for ax, y in zip(axes, ("Sphere MSE", "Degree-two power"), strict=True):
        ax.set(xticks=[1, 2, 3], xlabel="Variational layers", ylabel=y)
        ax.set_ylim(bottom=-0.02)
    axes[0].legend(loc="center")
    axes[1].set_ylim(-0.08, 2.7)
    axes[1].axhline(4 * np.pi / 5, ls="--", color=GOLD, label="Target")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 0.93))
    for ax, x in zip(
        plots, ("Logical training evaluations", "Fit time (s)"), strict=True
    ):
        ax.set(xlabel=x, ylabel="Sphere MSE", ylim=(0, 0.6))
    cost.legend(
        *plots[0].get_legend_handles_labels(), loc="outside lower center", ncols=3
    )
    fig.savefig(root / "depth.png", dpi=190)
    cost.savefig(root / "cost.png", dpi=190)


def _initialization(root, rows):
    fig, axes = _axes(
        3, "Two-copy initialization   /   full training gradient and validation MSE"
    )
    for j, (strategy, color) in enumerate(
        zip(STRATEGIES, (BLUE, TEAL, RED), strict=True)
    ):
        group = [r for r in rows if r["model"] == strategy]
        for ax, key in zip(
            axes[:2], ("initial_gradient", "final_validation"), strict=True
        ):
            _dots(ax, j, [r[key] for r in group], color)
            ax.set_xticks(range(3), STRATEGIES)
        for k, r in enumerate(group):
            path = root / str(r["seed"]) / f"2-1-{strategy}" / "result.json"
            history = json.loads(path.read_text())["history"]
            axes[2].plot(
                [e["validation"]["loss"] for e in history],
                color=color,
                lw=1.4,
                alpha=0.8,
                ls=["-", "--", ":"][k],
                label=strategy if k == 0 else None,
            )
    for ax in axes[:2]:
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Initial gradient norm")
    axes[1].set_ylabel("Last-epoch validation MSE")
    axes[2].set(xlabel="Epoch", ylabel="Validation MSE", yscale="log")
    axes[2].legend()
    fig.savefig(root / "initialization.png", dpi=180)


def _measurements(root, data):
    fig = Figure(figsize=(9, 4), layout="constrained")
    ax = fig.subplots()
    labels = [
        "1Q Z",
        "2Q ZZ",
        "3Q ZII",
        "3Q ZIZ",
        "3Q ZZZ",
        "CNOT\ncontrol Z",
        "CNOT\ntarget Z",
    ]
    base = np.zeros(len(data))
    for i, (title, color) in enumerate(
        zip(
            ("Constant", "Degree 1", "Degree 2", "Residual"),
            (BLUE, TEAL, GOLD, RED),
            strict=True,
        )
    ):
        v = np.array([(*r["power"], r["residual_energy"])[i] for r in data.values()])
        ax.bar(labels, v, bottom=base, color=color, label=title, width=0.62)
        base += v
    ax.set(
        ylabel="Integrated squared amplitude", title="Measurement and harmonic content"
    )
    ax.set_ylim(0, 5.1)
    ax.legend(ncols=4, loc="upper center")
    fig.savefig(root / "measurements.png", dpi=190)


def _readouts(root, rows):
    fig, axes = _axes(2, "Matched data   /   sphere MSE by readout and target")
    for i, t in enumerate(TARGETS):
        for j, m in enumerate(("fixed", "joint", "least_squares")):
            group = [
                r["sphere_mse"] for r in rows if r["target"] == t and r["model"] == m
            ]
            ax = axes[int(j == 2)]
            _dots(
                ax,
                i + (-0.16, 0.16, 0)[j],
                group,
                (BLUE, TEAL, RED)[j],
                m if i == 0 else None,
            )
    for ax, title in zip(
        axes, ("Quantum features", "Classical harmonic basis"), strict=True
    ):
        ax.set_xticks(range(3), TITLES.values())
        ax.set(title=title, ylabel="Sphere MSE")
        ax.set_ylim(bottom=min(ax.get_ylim()[0], 0))
        ax.legend(loc="upper right")
    fig.savefig(root / "readouts.png", dpi=190)


def _surfaces(root, rows, optimum):
    # For these Bloch models degree <= 2 is complete. Use saved projections.
    seed = rows[0]["seed"]
    panels = {
        "Target": dataset("zonal", 1, 0).coefficients,
        "Optimal 1-layer pair": optimum,
    }
    for r in rows:
        if r["seed"] == seed and "-" in r["model"]:
            name, d = r["model"].split("-")
            panels[
                f"{1 if name == 'single' else 2}Q   /   {d} layer"
                + ("s" if d != "1" else "")
            ] = r["coefficients"]
    fig = Figure(figsize=(11, 5.6), layout="constrained")
    axes = fig.subplots(2, 4)
    angles = angular_grid(81, 160)
    for ax, (title, c) in zip(axes.flat, panels.items(), strict=True):
        values = harmonic_combination(angles, c, coordinates="spherical")
        artist = ax.imshow(_disk(values), cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_title(title)
        ax.axis("off")
    fig.colorbar(artist, ax=axes, shrink=0.8, label="Prediction or target")
    fig.suptitle(f"Zonal functions   /   seed {seed}   /   −45° azimuth, 30° elevation")
    fig.savefig(root / "spheres.png", dpi=180)


def render(root: Path) -> None:
    """Generate all study plots without executing any circuits."""

    def read(name):
        return json.loads((root / f"{name}.json").read_text())

    saved = read("m8")
    controls = read("controls")
    rows = read("summary")["rows"]
    _floors(root, saved)
    _depth(root, rows)
    _measurements(root, controls["measurements"])
    _initialization(root, rows)
    _readouts(root, saved["rows"] + read("classical")["rows"])
    _surfaces(root, rows, controls["optima"]["zonal"]["coefficients"])
