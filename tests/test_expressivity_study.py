"""Check matched comparisons, cost reconciliation and training isolation."""

import json
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.data import random_split, sphere_quadrature
from qnn.experiments.expressivity_study import (
    budget,
    classical,
    protocol,
    reanalyze,
    study,
)
from qnn.experiments.spherical_learning import TARGETS, dataset, run_matrix
from qnn.learning import load_checkpoint


@pytest.mark.parametrize("target", TARGETS)
def test_known_classical_coefficients_and_no_holdout_leakage(target):
    data = dataset(target, 80, 7)
    split = random_split(80, seed=8)
    grid = sphere_quadrature(5, 10)
    result = classical(data, split, *grid)
    assert_allclose(result["fitted"], data.coefficients[4:], atol=1e-14)
    for key in ["validation", "mse", "sphere_mse"]:
        assert result[key] < 1e-26
    assert result["logical"] == 0
    altered = data.targets.copy()
    altered[split.validation] += 10
    altered[split.test] -= 10
    new = classical(replace(data, targets=altered), split, *grid)
    assert_array_equal(result["fitted"], new["fitted"])
    assert_allclose([new["validation"], new["mse"]], 100)


@pytest.mark.parametrize(
    "mode,count,training,total",
    [("smoke", 7, 1064, 3882), ("standard", 21, 335160, 430044)],
)
def test_frozen_plan(mode, count, training, total):
    cfg = protocol(mode)
    assert cfg == protocol(mode)
    plan = budget(cfg)
    assert plan["fits"] == count
    assert plan["training"] == training
    assert plan["logical"] == total


def test_end_to_end_miniature_study_and_source_preservation(tmp_path):
    cfg = protocol("smoke")
    source = tmp_path / "source"
    original = run_matrix(cfg, source)
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    root = tmp_path / "study"
    report = study(source, root, cfg)
    assert not report["failures"] and len(report["rows"]) == 9
    assert report["cost"] == dict(batches=341, logical=3882, observables=7554)
    assert all(p.read_bytes() == content for p, content in before.items())
    for m in ("single", "double"):
        reused = next(r for r in report["rows"] if r["model"] == m + "-1")
        assert reused["fit_seconds"] == next(
            r["fit_seconds"]
            for r in original
            if r["target"] == "zonal" and r["model"] == m
        )
    assert len(list(root.rglob("checkpoint.npz"))) == 7
    for path in root.rglob("checkpoint.npz"):
        rec = json.loads((path.parent / "result.json").read_text())
        best = np.argmin([epoch["validation"]["loss"] for epoch in rec["history"]])
        assert load_checkpoint(path).progress["selected_epoch"] == best
        assert rec["row"]["updates"] == 1
    paired = json.loads((root / "m8.json").read_text())["paired"]
    assert len(paired) == 30
    assert_allclose(
        paired[0]["sphere_mse"], original[0]["sphere_mse"] - original[1]["sphere_mse"]
    )
    with pytest.raises(ValueError):
        study(source, source / "extra", cfg)
    with pytest.raises(ValueError):
        study(source, root, cfg)
    path = source / "zonal" / "double" / "101" / "config.json"
    info = json.loads(path.read_text())
    info["indices"]["test"].reverse()
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="split"):
        reanalyze(source, cfg)
