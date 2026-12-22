"""Fixed spherical readouts and numerical harmonic analysis, without fitting."""

import json
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from qnn.analysis import harmonic_gram, project_harmonics
from qnn.data import (
    HARMONIC_ORDER,
    angular_grid,
    cartesian_to_spherical,
    make_spherical_dataset,
    real_harmonics,
    sample_sphere,
    sphere_quadrature,
    spherical_to_cartesian,
)
from qnn.learning import QNNRegressor, RegressorConfig
from qnn.quantum import (
    QuantumBackend,
    bloch_encode,
    parallel_bloch_encode,
    spherical_angle_encode,
)

OUT = Path("artifacts/m7")
SEED, SAMPLES = 7, 4096
QUADRATURE = (6, 12)
MIX = [0.6, -0.4, 0.7, 0.5, -0.3]
LABELS = [f"({d},{m})" for d, m in HARMONIC_ORDER]


def maximum(a: np.ndarray) -> float:
    """Maximum absolute residual, including for complex amplitudes."""
    return float(np.max(np.abs(a)))


def preparations(point: np.ndarray) -> dict:
    """Compare simulated preparations with independent tensor products."""
    angles = cartesian_to_spherical(point)
    theta, phi = angles
    psi = np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)])
    expected = np.array([1.0])
    records = {}
    print(
        "Cartesian → angles → Cartesian", point, angles, spherical_to_cartesian(angles)
    )
    for n in (1, 2, 3):
        backend = QuantumBackend(n)
        circuit = partial(parallel_bloch_encode, angles, range(n))
        state = backend.state(circuit)
        expected = np.kron(expected, psi)
        # RZ contributes a global phase exp(-iφ/2) per copy.
        error = maximum(state - np.exp(-1j * n * phi / 2) * expected)
        np.testing.assert_allclose(error, 0, atol=1e-12)
        axes = [(axis, i) for i in range(n) for axis in "XYZ"]
        local = backend.expectations(circuit, axes).reshape(n, 3)
        np.testing.assert_allclose(local, np.tile(point, (n, 1)), atol=1e-12, rtol=0)
        records[n] = dict(
            state_real=state.real.tolist(),
            state_imag=state.imag.tolist(),
            state_error=error,
            local_xyz=local.tolist(),
            pauli_error=maximum(local - point),
        )
        print(f"Copies {n} · state", state, "\nLocal X, Y, Z", local)
        print("Maximum state and Pauli errors", error, records[n]["pauli_error"])

    comparison = []
    for pair in (angles, [0, 0], [0, np.pi]):
        single = QuantumBackend(1).expectations(
            partial(bloch_encode, pair, [0]), [("X", 0), ("Y", 0), ("Z", 0)]
        )
        separate = QuantumBackend(2).expectations(
            partial(spherical_angle_encode, pair, [0, 1]), [("Z", 0), ("Z", 1)]
        )
        comparison.append(
            dict(
                angles=list(pair),
                bloch_xyz=single.tolist(),
                separate_z=separate.tolist(),
            )
        )
        print("Angles", pair, "Bloch XYZ", single, "separate Z", separate)
    return dict(point=point.tolist(), copies=records, comparison=comparison)


def projections(points: np.ndarray, weights: np.ndarray) -> dict:
    """Project fixed M3 readouts and independent two-copy reference measurements."""
    angles = cartesian_to_spherical(points)
    x, y, z = points.T
    basis = real_harmonics(points)
    records = {}

    def record(name, measured, exact, config=None):
        c = project_harmonics(points, measured, weights)
        np.testing.assert_allclose(measured, exact, atol=1e-12, rtol=0)
        np.testing.assert_allclose(basis @ c, measured, atol=1e-12, rtol=0)
        records[name] = dict(
            configuration=config,
            coefficients=c.tolist(),
            degree_power=[float(np.sum(c[d**2 : (d + 1) ** 2] ** 2)) for d in range(3)],
            analytical_error=maximum(measured - exact),
            reconstruction_error=maximum(basis @ c - measured),
        )
        print(
            name, "coefficients", c, "degree-2 power", records[name]["degree_power"][2]
        )

    for name, params, wire, exact in (
        ("One copy · rotated Z", [np.pi / 4], 0, (z - x) / np.sqrt(2)),
        ("Two copies · control Z", [0.0, 0.0], 0, z),
        ("Two copies · target Z", [0.0, 0.0], 1, z * z),
        ("Two copies · rotated target Z", [-np.pi / 2, 0.0], 1, x * z),
    ):
        cfg = RegressorConfig(len(params), encoding="bloch", wire=wire)
        model = QNNRegressor(cfg, np.array(params).reshape(cfg.parameter_shape))
        record(
            name,
            model.predict(angles),
            exact,
            dict(architecture=asdict(cfg), angles=params),
        )

    backend = QuantumBackend(2)
    products = {}
    errors = {}
    for axes, exact in zip(
        ("XX", "YY", "ZZ", "XY"), (x * x, y * y, z * z, x * y), strict=True
    ):
        factors = [(axes[0], 0), (axes[1], 1)]
        values = np.array(
            [
                backend.pauli_product(
                    partial(parallel_bloch_encode, a, [0, 1]), factors
                )
                for a in angles
            ]
        )
        products[axes] = values
        errors[axes] = maximum(values - exact)
        np.testing.assert_allclose(values, exact, atol=1e-12, rtol=0)
    print("Pauli correlation maximum errors", errors)
    record("Reference · XX − YY", products["XX"] - products["YY"], x * x - y * y)
    record("Reference · (3ZZ − 1)/2", (3 * products["ZZ"] - 1) / 2, (3 * z * z - 1) / 2)
    return dict(
        readouts=records,
        correlation_errors=errors,
        correlations={key: v.tolist() for key, v in products.items()},
    )


def sphere_axis(fig, rows, cols, i):
    ax = fig.add_subplot(rows, cols, i, projection="3d")
    ax.set_box_aspect((1, 1, 1), zoom=1.18)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
    ax.set_axis_off()
    ax.set_proj_type("ortho")
    ax.view_init(elev=22, azim=35)
    return ax


def sphere_maps(
    name: str, titles: list[str], coefficients: np.ndarray, limit: float
) -> None:
    """Color all maps on the same signed scale. Close the drawing seam only."""
    a = angular_grid(65, 128)
    xyz = spherical_to_cartesian(np.concatenate((a, a[:, :1]), axis=1))
    values = real_harmonics(xyz) @ coefficients.T
    rows = len(titles) // 3
    fig = Figure(figsize=(10, 3.1 * rows + 1), layout="constrained")
    cmap = colormaps["RdBu_r"]
    norm = Normalize(-limit, limit)
    axes = []
    for i, title in enumerate(titles):
        ax = sphere_axis(fig, rows, 3, i + 1)
        axes.append(ax)
        v = values[..., i]
        faces = (v[:-1, :-1] + v[1:, :-1] + v[1:, 1:] + v[:-1, 1:]) / 4
        ax.plot_surface(
            *np.moveaxis(xyz, -1, 0),
            rstride=1,
            cstride=1,
            facecolors=cmap(norm(faces)),
            shade=False,
            antialiased=False,
        )
        ax.text2D(0.5, 0.95, title, transform=ax.transAxes, ha="center", fontsize=12)
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        ax=axes,
        location="bottom",
        shrink=0.72,
        aspect=40,
        label="Function value   ·   blue negative, red positive",
    )
    fig.savefig(OUT / f"{name}.png", dpi=145)


def geometry_plots(samples: np.ndarray, r: np.ndarray) -> None:
    fig = Figure(figsize=(9, 4), layout="constrained")
    ax = sphere_axis(fig, 1, 2, 1)
    ax.scatter(*samples.T, s=2, c=samples[:, 2], cmap="viridis")
    ax.set_title(f"{len(samples):,} uniform-area points")
    hist = fig.add_subplot(122)
    hist.hist(
        samples[:, 2],
        bins=20,
        range=(-1, 1),
        color="#14768a",
        edgecolor="white",
        density=True,
    )
    hist.axhline(0.5, color="#ac381e", ls="--", label="Uniform density 1/2")
    hist.set(
        xlabel="z = cos θ",
        ylabel="Density",
        ylim=(0, 0.75),
        title="Equal-area latitude bands",
    )
    hist.legend()
    fig.savefig(OUT / "sampling.png", dpi=145)

    fig = Figure(figsize=(6, 5.6), layout="constrained")
    ax = sphere_axis(fig, 1, 1, 1)
    ax.view_init(elev=18, azim=-125)
    mesh = spherical_to_cartesian(angular_grid(17, 40))
    mesh = np.concatenate((mesh, mesh[:, :1]), axis=1)
    ax.plot_wireframe(
        *np.moveaxis(mesh, -1, 0),
        rstride=2,
        cstride=4,
        color="#7398aa",
        alpha=0.42,
        lw=0.7,
    )
    for unit, label in zip(np.eye(3), "xyz", strict=True):
        ax.plot(*np.stack((-unit, unit)).T, color="#355464", lw=1)
        ax.text(*(1.1 * unit), label, fontsize=13)
    foot = r * [1, 1, 0]
    ax.plot(*np.array([[0, 0, 0], foot, r]).T, ls="--", color="#355464")
    ax.quiver(0, 0, 0, *r, color="#bf3916", lw=2.8, arrow_length_ratio=0.12)
    ax.text(*(r * 1.09), " r", color="#bf3916", fontsize=14)
    ax.set_title("Bloch vector from measured Pauli expectations")
    fig.text(
        0.5,
        0.025,
        "(⟨X⟩, ⟨Y⟩, ⟨Z⟩) = " + str(tuple(round(float(v), 4) for v in r)),
        ha="center",
    )
    fig.savefig(OUT / "bloch.png", dpi=145)


def matrix_plots(gram: np.ndarray, records: dict) -> None:
    fig = Figure(figsize=(6.5, 5.7), layout="constrained")
    ax = fig.subplots()
    im = ax.imshow(gram, cmap="Blues", vmin=0, vmax=1)
    ax.set(
        xticks=range(9),
        xticklabels=LABELS,
        yticks=range(9),
        yticklabels=LABELS,
        title="Surface inner products of the nine harmonics",
        xlabel="(degree, order)",
    )
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(OUT / "gram.png", dpi=145)

    fig = Figure(figsize=(11, 4.8), layout="constrained")
    ax = fig.subplots()
    c = np.array([v["coefficients"] for v in records.values()])
    ax.imshow(c, cmap="RdBu_r", vmin=-2.1, vmax=2.1, aspect="auto")
    ax.set(
        xticks=range(9),
        xticklabels=LABELS,
        yticks=range(len(c)),
        yticklabels=list(records),
        title="Signed harmonic coefficients of fixed readouts",
        xlabel="(degree, order)   ·   dots indicate magnitude below 10⁻¹²",
    )
    for (i, j), v in np.ndenumerate(c):
        ax.text(
            j,
            i,
            f"{v:.3f}" if abs(v) > 1e-12 else "·",
            ha="center",
            va="center",
            color="white" if abs(v) > 1.15 else "#334455",
        )
    for col in (0.5, 3.5):
        ax.axvline(col, lw=1, color="#94a0ad")
    ax.axhline(3.5, color="#94a0ad")
    fig.savefig(OUT / "coefficients.png", dpi=145)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    np.set_printoptions(precision=6, suppress=True)
    samples = sample_sphere(SAMPLES, seed=SEED)
    point = np.array([2.0, -3.0, 6.0]) / 7
    p, w = sphere_quadrature(*QUADRATURE)
    basis = real_harmonics(p)
    gram = harmonic_gram(p, w)
    values = real_harmonics(point)
    print(
        "Uniform means",
        samples.mean(axis=0),
        "second moments",
        (samples**2).mean(axis=0),
    )
    print("Harmonics", HARMONIC_ORDER, "\n", values, "\nGram matrix\n", gram)
    np.testing.assert_allclose(gram, np.eye(9), atol=1e-12, rtol=0)
    parity = np.array([(-1) ** d for d, _ in HARMONIC_ORDER])
    parity_error = maximum(real_harmonics(-p) - basis * parity)
    sample_basis = real_harmonics(samples)
    targets = {}
    for name in ("Y00", "Y10", "Y20", "Y22", "zonal", "non_zonal", "combination"):
        data = make_spherical_dataset(
            name,
            SAMPLES,
            seed=SEED,
            coefficients=MIX if name == "combination" else None,
        )
        c = data.coefficients
        recovered = project_harmonics(p, basis @ c, w)
        np.testing.assert_allclose(recovered, c, atol=1e-12, rtol=0)
        targets[name] = dict(
            coefficients=c.tolist(),
            bounds=data.target_range,
            coefficient_error=maximum(recovered - c),
            reconstruction_error=maximum(sample_basis @ recovered - data.targets),
        )
        print(name, "range", data.target_range, "first targets", data.targets[:3])
    config = dict(
        seed=SEED,
        samples=SAMPLES,
        quadrature=QUADRATURE,
        order=HARMONIC_ORDER,
        mix=MIX,
        coordinates="polar angle and azimuth in radians",
    )
    results = dict(
        radius_error=maximum(np.linalg.norm(samples, axis=1) - 1),
        parity_error=parity_error,
        sample_mean=samples.mean(axis=0).tolist(),
        second_moments=(samples**2).mean(axis=0).tolist(),
        gram=gram.tolist(),
        gram_error=maximum(gram - np.eye(9)),
        harmonics_at_point=values.tolist(),
        degree_two_mean=(w @ basis[:, 4:] / (4 * np.pi)).tolist(),
        targets=targets,
        preparations=preparations(point),
        **projections(p, w),
    )
    print("Maximum Gram error", results["gram_error"])
    print("Parity error", parity_error, "degree-two means", results["degree_two_mean"])
    for name, record in (("experiment", config), ("metrics", results)):
        (OUT / f"{name}.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
    geometry_plots(
        samples, np.array(results["preparations"]["copies"][1]["local_xyz"][0])
    )
    sphere_maps(
        "harmonics", [f"Y({d}, {m})" for d, m in HARMONIC_ORDER], np.eye(9), 0.65
    )
    sphere_maps(
        "targets",
        ["Zonal   (3z² − 1)/2", "Non-zonal   x² − y²", "Degree-two mixture"],
        np.array(
            [targets[k]["coefficients"] for k in ("zonal", "non_zonal", "combination")]
        ),
        1,
    )
    matrix_plots(gram, results["readouts"])
    print("Saved", OUT)


if __name__ == "__main__":
    main()
