"""Headless M8 figures from recorded predictions, with no additional scoring."""

import json
from pathlib import Path

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, PowerNorm
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from qnn.data import angular_grid, harmonic_combination

NAMES = dict(
    single="Single", double="Two copies", angle="Angles", joint="Joint", fixed="Fixed"
)
TITLES = dict(zonal="Zonal", non_zonal="Non-zonal", combination="Mixed")
COLORS = dict(
    zip(NAMES, ("#334968", "#008273", "#ce602b", "#84418c", "#267acc"), strict=True)
)


def _disk(field):
    """Orthographic view from azimuth −45°, elevation 30°. Interpolate for display."""
    u, v = np.meshgrid(np.linspace(-1, 1, 301), np.linspace(1, -1, 301))
    r2 = u * u + v * v
    w = np.sqrt(np.maximum(0, 1 - r2))
    z = np.sqrt(3) / 2 * v + w / 2
    horizontal = np.sqrt(3) / 2 * w - v / 2
    theta = np.arccos(np.clip(z, -1, 1)) / np.pi * (field.shape[0] - 1)
    phi = (
        (np.arctan2(u, horizontal) - np.pi / 4)
        % (2 * np.pi)
        * field.shape[1]
        / (2 * np.pi)
    )
    i, j = theta.astype(int), phi.astype(int)
    padded = np.pad(field, ((0, 1), (0, 1)), mode="wrap")
    a, b = theta - i, phi - j
    result = (1 - a) * ((1 - b) * padded[i, j] + b * padded[i, j + 1]) + a * (
        (1 - b) * padded[i + 1, j] + b * padded[i + 1, j + 1]
    )
    return np.where(r2 <= 1, result, np.nan)


def _surfaces(root, targets, models, seed, refs):
    angles = angular_grid(41, 80)
    panels, errors = {}, {}
    for t in targets:
        truth = harmonic_combination(
            angles, refs[t]["coefficients"], coordinates="spherical"
        )
        panels[t] = [truth]
        errors[t] = []
        for m in models:
            surface = np.load(
                root / t / m / str(seed) / "surface.npy", allow_pickle=False
            )
            panels[t].append(surface)
            errors[t].append(abs(surface - truth))
    for data, name, cmap, title in [
        (panels, "surfaces", "RdBu_r", "Target and selected predictions"),
        (errors, "errors", "magma", "Absolute prediction error"),
    ]:
        bound = max(
            1 if data is panels else 0.01, max(np.abs(v).max() for v in data.values())
        )
        norm = Normalize(-bound, bound) if data is panels else PowerNorm(0.4, 0, bound)
        labels = (["Target"] if data is panels else []) + [NAMES[m] for m in models]
        fig = Figure(
            figsize=(max(5, 2.25 * len(labels) + 1.5), 2.2 * len(targets) + 1),
            layout="constrained",
        )
        axes = fig.subplots(len(targets), len(labels), squeeze=False)
        for i, t in enumerate(targets):
            for j, field in enumerate(data[t]):
                ax = axes[i, j]
                ax.imshow(_disk(field), cmap=cmap, norm=norm)
                ax.set(xticks=[], yticks=[])
                ax.spines[:].set_visible(False)
                if not i:
                    ax.set_title(labels[j])
                if not j:
                    ax.set_ylabel(TITLES[t], fontsize=12)
        fig.suptitle(
            f"{title}  ·  seed {seed}\n−45° azimuth, 30° elevation  ·  north up"
        )
        bar = fig.colorbar(
            ScalarMappable(norm, cmap), ax=axes, label="Function units", shrink=0.8
        )
        if data is errors:
            bar.set_ticks(np.array([0, 0.002, 0.015, 0.06, 0.2, 0.5, 1]) * bound)
            bar.set_ticklabels([f"{tick:.2g}" for tick in bar.get_ticks()])
        fig.savefig(root / f"{name}.png", dpi=200)


def _panels(root, targets, models, seeds, records):
    for loss in [True, False]:
        fig = Figure(
            figsize=(max(6, 2.8 * len(models) + 1), 2.55 * len(targets) + 0.7),
            layout="constrained",
        )
        axes = fig.subplots(
            len(targets), len(models), squeeze=False, sharey=True, sharex=True
        )
        for i, t in enumerate(targets):
            for j, m in enumerate(models):
                ax = axes[i, j]
                for seed in seeds:
                    d = records[t, m, seed]
                    if loss:
                        for key, color in [
                            ("train", "#126476"),
                            ("validation", "#cc5527"),
                        ]:
                            ax.semilogy(
                                [e[key]["loss"] for e in d["history"]["history"]],
                                color=color,
                                alpha=0.72,
                                lw=1.35,
                            )
                        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                    else:
                        ax.scatter(
                            d["test_targets"],
                            d["predictions"],
                            s=17,
                            alpha=0.75,
                            color=COLORS[m],
                        )
                if not loss:
                    ax.plot([-1, 1], [-1, 1], ls="--", color="#626262", lw=1)
                    ax.set_aspect("equal", adjustable="box")
                ax.grid(alpha=0.2)
                if not i:
                    ax.set_title(NAMES[m])
                if not j:
                    ax.set_ylabel(TITLES[t] + ("\nMSE" if loss else "\nPrediction"))
                if i == len(targets) - 1:
                    ax.set_xlabel("Epoch" if loss else "Test target")
        if loss:
            fig.legend(
                axes[0, 0].lines[:2],
                ["Training", "Validation"],
                loc="outside upper right",
                ncols=2,
            )
        fig.suptitle(
            "Loss by seed" if loss else "Held-out predictions  ·  all seeds",
            x=0.04,
            ha="left",
        )
        fig.savefig(root / ("loss.png" if loss else "predictions.png"), dpi=180)


def render(root: Path) -> None:
    """Plot all completed configurations in their requested order."""
    cfg = json.loads((root / "experiment.json").read_text())["settings"]
    refs = json.loads((root / "references.json").read_text())["targets"]
    targets, models, seeds = cfg["targets"], cfg["models"], cfg["seeds"]
    records = {
        (t, m, s): json.loads((root / t / m / str(s) / "result.json").read_text())
        for t in targets
        for m in models
        for s in seeds
    }
    _surfaces(root, targets, models, seeds[0], refs)
    _panels(root, targets, models, seeds, records)
    for key, title, labels in [
        ("rmse", "Held-out RMSE", None),
        (
            "coefficients",
            "Real harmonic coefficients",
            ["0,0", "1,−1", "1,0", "1,1", "2,−2", "2,−1", "2,0", "2,1", "2,2"],
        ),
        ("power", "Harmonic power", ["0", "1", "2"]),
    ]:
        fig = Figure(figsize=(5.4 * len(targets), 4.35), layout="constrained")
        axes = fig.subplots(1, len(targets), squeeze=False, sharey=True)[0]
        for ax, t in zip(axes, targets, strict=True):
            if labels:
                x = np.arange(len(labels))
                width = 0.86 / (len(models) + 1)
                values = refs[t]["measured"][key]
                ax.bar(
                    x - 0.43 + width / 2, values, width, label="Target", color="#242729"
                )
                ax.set_xticks(x, labels, rotation=30 if len(labels) > 3 else 0)
                ax.set_xlabel("Degree, order" if key == "coefficients" else "Degree")
            for j, m in enumerate(models):
                a = np.array([records[t, m, s]["summary"][key] for s in seeds])
                if labels:
                    ax.bar(
                        x - 0.43 + (j + 1.5) * width,
                        a.mean(0),
                        width,
                        yerr=a.std(0),
                        error_kw={"lw": 0.8},
                        label=NAMES[m],
                        color=COLORS[m],
                    )
                else:
                    ax.scatter(
                        j + np.linspace(-0.16, 0.16, len(a)), a, color=COLORS[m], s=36
                    )
                    ax.errorbar(
                        j,
                        a.mean(),
                        yerr=a.std(),
                        color="black",
                        capsize=4,
                        fmt="_",
                        ms=13,
                    )
                    ax.set_xticks(
                        range(len(models)), [NAMES[k] for k in models], rotation=30
                    )
            ax.set_title(TITLES[t])
            if labels:
                ax.axhline(0, color="black", lw=0.6)
            else:
                ax.set_yscale("symlog", linthresh=0.001)
            ax.grid(axis="y", alpha=0.2)
        axes[0].set_ylabel(title if labels else "RMSE (log above 0.001)")
        if labels:
            fig.legend(
                *axes[0].get_legend_handles_labels(),
                ncols=3,
                loc="outside lower center",
            )
        fig.suptitle(
            title + "  ·  mean ± SD" + ("" if labels else " with individual seeds")
        )
        fig.savefig(root / f"{key}.png", dpi=200)
