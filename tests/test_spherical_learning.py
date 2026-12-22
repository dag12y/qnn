"""Controlled M8 geometry, model families and experiment bookkeeping."""

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.data import cartesian_to_spherical, sphere_quadrature
from qnn.experiments.spherical_learning import (
    MODELS,
    TARGETS,
    Settings,
    aggregate,
    dataset,
    make_model,
    references,
    resources,
    run_matrix,
    sphere_metrics,
)
from qnn.learning import GradientDescent, Trainer, TrainingConfig, load_checkpoint


@pytest.mark.parametrize("target", TARGETS)
def test_targets_and_reference_bounds(target):
    data = dataset(target, 31, 19)
    x, y, z = data.points.T
    a, b = (3 * z * z - 1) / 2, x * x - y * y
    k = np.sqrt(15 / (4 * np.pi))
    mixed = (
        k * (0.6 * x * y - 0.4 * y * z + 0.5 * x * z - 0.15 * b)
        + 0.7 * np.sqrt(5 / (4 * np.pi)) * a
    )
    truth = dict(zonal=a, non_zonal=b, combination=mixed)
    assert_allclose(data.targets, truth[target], atol=1e-14)
    assert data.target_scale == 1
    assert np.all(
        (data.targets >= data.target_range[0]) & (data.targets <= data.target_range[1])
    )
    for other in TARGETS:
        assert_array_equal(dataset(other, 31, 19).angles, data.angles)
    ref = references(6)["targets"][target]
    assert ref["max_error"] < 1e-14
    assert_allclose(ref["measured"]["coefficients"], data.coefficients, atol=1e-14)


@pytest.mark.parametrize(
    "target,zero", list(zip(TARGETS, [1 / 5, 4 / 15, 1.35 / (4 * np.pi)], strict=True))
)
def test_measured_single_copy_population_error(target, zero):
    xyz, w = sphere_quadrature(5, 10)
    model = make_model("single", ("RZ", "RX", "RY"), 31)
    pred = model.predict(cartesian_to_spherical(xyz))
    metrics = sphere_metrics(xyz, w, pred, dataset(target, 10, 9).coefficients)
    assert_allclose(metrics["sphere_mse"], zero + 1 / 3, atol=1e-14, rtol=0)
    assert_allclose(metrics["power"], [0, 4 * np.pi / 3, 0], atol=1e-14)
    assert metrics["residual_energy"] < 1e-27


def test_weighted_projection_and_residual():
    xyz, w = sphere_quadrature(8, 16)
    z = xyz[:, 2]
    # Legendre P3 is orthogonal to every degree through two.
    p3 = (5 * z**3 - 3 * z) / 2
    result = sphere_metrics(xyz, w, p3 + z, np.zeros(9))
    assert_allclose(result["sphere_mse"], 1 / 7 + 1 / 3)
    assert_allclose(result["residual_energy"], 4 * np.pi / 7)
    assert_allclose(
        result["coefficients"], np.eye(9)[2] * np.sqrt(4 * np.pi / 3), atol=1e-14
    )
    with pytest.raises(ValueError):
        sphere_metrics(xyz, w / 2, p3, np.zeros(9))


def test_all_quadratics_in_rotated_feature_span():
    xyz, _ = sphere_quadrature(5, 11)
    x, y, z = xyz.T
    v = np.column_stack([x * x, y * y, z * z, x * y, x * z, y * z])
    model = make_model("joint", Settings.rotations, 42)
    columns = model.circuit.batch_expectations(
        model.quantum_parameters, model.products, cartesian_to_spherical(xyz)
    )
    assert np.linalg.matrix_rank(columns) == 6
    assert np.linalg.matrix_rank(np.column_stack([columns, v])) == 6


def test_resources_and_fairness():
    models = {name: make_model(name, Settings.rotations, 10) for name in MODELS}
    assert_array_equal(models["double"].parameters, models["angle"].parameters)
    assert_array_equal(models["joint"].quantum_parameters, models["double"].parameters)
    assert_array_equal(models["joint"].weights, models["fixed"].weights)
    for key, counts in dict(
        quantum=[3, 6, 6, 6, 0],
        classical=[0, 0, 0, 10, 10],
        encoding_gates=[2, 4, 2, 4, 4],
        depth=[5, 6, 5, 5, 2],
        gates=[5, 11, 9, 10, 4],
        observables=[1, 1, 1, 9, 9],
    ).items():
        assert [resources(model)[key] for model in models.values()] == counts
    assert Settings().training_budget == 355320


def test_validation_only_restores_epoch_zero():
    x = np.array([[0.0, 0.0]])
    model = make_model("fixed", ("RY",), 0)
    trainer = Trainer(model, GradientDescent(0.1), TrainingConfig(epochs=3, loss="mse"))
    result = trainer.fit(x, [1.0], x, [-1.0])
    assert result.history[-1].train.loss < result.history[0].train.loss
    assert result.best_epoch == result.selected_epoch == trainer.optimizer.steps == 0
    assert_array_equal(model.parameters, np.zeros(10))


def test_paired_deterministic_smoke_and_evaluation_counts(tmp_path):
    cfg = Settings(
        samples=13, epochs=1, batch_size=5, nodes=3, seeds=(17,), targets=("zonal",)
    )
    a, b = [run_matrix(cfg, tmp_path / path) for path in ["first", "second"]]
    assert len(a) == len(MODELS)
    assert sum(r["training"] for r in a) == cfg.training_budget
    indices = []
    for row, repeat in zip(a, b, strict=True):
        for key in row.keys() - {"seconds", "fit_seconds"}:
            assert row[key] == repeat[key]
        path = tmp_path / "first" / "zonal" / row["model"] / "17"
        config = json.loads((path / "config.json").read_text())
        result = json.loads((path / "result.json").read_text())
        indices.append(config["indices"])
        p = config["resources"]["quantum"]
        m = config["resources"]["observables"]
        assert row["training"] == 9 * (1 + 2 * p)
        assert row["updates"] == 2 and row["training_batches"] == 2 * (1 + 2 * p)
        assert row["logical"] == sum(result["phases"].values())
        assert row["observables"] == row["logical"] * m
        assert row["batches"] == row["training_batches"] + 8 + (row["model"] == "angle")
        assert result["checkpoint_verified"]
        checkpoint = load_checkpoint(path / "checkpoint.npz")
        assert checkpoint.progress["selected_epoch"] == row["best_epoch"]
        assert checkpoint.trainer.optimizer.steps == 2 * row["best_epoch"]
    assert all(split == indices[0] for split in indices)
    assert sorted(sum(indices[0].values(), [])) == list(range(13))


def test_aggregate_retains_negative_r2_and_spread():
    rows = [
        dict(target="zonal", model="angle", seed=7, r2=-3.0),
        dict(target="zonal", model="angle", seed=19, r2=1.0),
    ]
    assert aggregate(rows)[0]["stats"]["r2"] == dict(mean=-1.0, sd=2.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"samples": 2},
        {"seeds": (7, 7)},
        {"seeds": (-1,)},
        {"models": ("unknown",)},
        {"targets": ("unknown",)},
        {"learning_rate": np.inf},
        {"epochs": 0},
        {"nodes": 2},
    ],
)
def test_invalid_protocol(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


def test_cnot_floor_for_zonal_target_is_attainable():
    # Opposite transverse components give t=1/4 and eigenvectors Z, X.
    model = make_model("double", ("RY",), 0)
    angle = np.arccos(np.sqrt(5 / 8))
    model.parameters = [[[angle], [-angle]]]
    xyz, w = sphere_quadrature(7, 16)
    pred = model.predict(cartesian_to_spherical(xyz))
    assert_allclose(pred, (5 * xyz[:, 2] ** 2 - 3 * xyz[:, 0] ** 2) / 8, atol=1e-14)
    err = pred - (3 * xyz[:, 2] ** 2 - 1) / 2
    assert_allclose(w @ err**2 / (4 * np.pi), 7 / 120, atol=1e-14)


def test_separate_angles_have_no_zonal_or_second_frequency_overlap():
    model = make_model("angle", Settings.rotations, 19)
    xyz, w = sphere_quadrature(9, 20)
    x, y, z = xyz.T
    pred = model.predict(cartesian_to_spherical(xyz))
    assert_allclose(
        (w * pred) @ np.stack([3 * z * z - 1, x * x - y * y, x * y], axis=1),
        0,
        atol=1e-14,
    )
    assert np.max(abs(pred)) > 0.1
