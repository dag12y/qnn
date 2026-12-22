import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qnn.data import Preprocessor
from qnn.learning import ClassifierConfig, QNNClassifier


@pytest.mark.parametrize("wire", [0, 1])
def test_analytical_cnot_readouts_and_batch(wire):
    x = np.array([[0.1, 0.6], [1.9, -0.1], [1.2, 2.9]])
    before = x.copy()
    params = np.array([[[0.3], [0.1]]])
    prep = Preprocessor([0.5, 0], [1, 2], 2)
    model = QNNClassifier(ClassifierConfig(wire=wire), params, preprocessing=prep)
    z = np.cos(2 * (x[:, 0] - 0.5) + 0.3)
    if wire:
        z *= np.cos(x[:, 1] + 0.1)
    p = (1 - z) / 2
    assert_allclose(model.expectation(x[0]), z[0], atol=1e-12)
    assert_allclose(model.predict_proba(x), p, atol=1e-12)
    assert_allclose([model.forward(row) for row in x], p, atol=1e-12)
    assert_array_equal(model.predict(x), p >= 0.5)
    assert_array_equal(before, x)


def test_inclusive_threshold_at_exact_half():
    model = QNNClassifier(ClassifierConfig(1, observable="X"), [[[0]]])
    assert model.forward([0]) == 0.5
    assert_array_equal(model.predict([[0], [1], [-1]]), [1, 0, 1])


def test_sigmoid_and_custom_threshold():
    model = QNNClassifier(ClassifierConfig(1, output="sigmoid", threshold=0.8), [[[0]]])
    assert model.forward([0]) == pytest.approx(1 / (1 + np.exp(-1)))
    assert_array_equal(model.predict([[0]]), [0])


@pytest.mark.parametrize(
    ("config", "sample", "expected"),
    [
        (ClassifierConfig(2, encoding="basis", wire=1), [1, 0], 1),
        (ClassifierConfig(1, encoding="amplitude", observable="Y"), [1, 1j], 0),
        (ClassifierConfig(2, encoding="amplitude", pad=True), [3, 0, 4], 16 / 25),
        (ClassifierConfig(1, angle_axis="RX"), [np.pi / 3], 0.25),
    ],
)
def test_encoder_readouts(config, sample, expected):
    model = QNNClassifier(config, np.zeros(config.parameter_shape))
    assert model.forward(sample) == pytest.approx(expected, abs=1e-12)


def test_parameter_snapshots_and_validation():
    params = np.ones((2, 2, 3))
    config = ClassifierConfig(2, 2, ("RY", "RX", "RZ"), entangling_gate="CZ")
    model = QNNClassifier(config, params)
    model.parameters[:] = 2
    params[:] = 3
    assert_array_equal(model.parameters, 1)
    for invalid in (np.ones(12), params * np.inf, params * 1j):
        with pytest.raises((ValueError, TypeError)):
            model.parameters = invalid
        assert_array_equal(model.parameters, 1)
    model.parameters = params
    assert_array_equal(model.parameters, 3)


@pytest.mark.parametrize(
    "options",
    [
        dict(wire=-1),
        dict(wire=2),
        dict(observable="W"),
        dict(output="raw"),
        dict(threshold=1.1),
        dict(encoding="custom"),
        dict(pad=True),
        dict(angle_axis="Z"),
        dict(rotations=()),
        dict(num_layers=0),
    ],
)
def test_invalid_classifier_config(options):
    with pytest.raises(ValueError):
        ClassifierConfig(**options)


@pytest.mark.parametrize("bad", [[], [1, 2], [[1]], [[1, np.inf]]])
def test_invalid_prediction(bad):
    model = QNNClassifier(ClassifierConfig(), np.zeros((1, 2, 1)))
    with pytest.raises(ValueError):
        model.predict_proba(bad)
