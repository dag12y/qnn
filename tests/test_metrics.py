import numpy as np
import pytest

from qnn.learning import binary_metrics


def test_hand_counted_scores():
    result = binary_metrics([0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 1, 0, 0, 1, 1, 1])
    assert result.confusion_matrix == ((2, 1), (2, 3))
    assert result.accuracy == pytest.approx(5 / 8)
    assert result.precision == pytest.approx(3 / 4)
    assert result.recall == pytest.approx(3 / 5)
    assert result.f1 == pytest.approx(6 / 9)


@pytest.mark.parametrize(("actual", "predicted"), [([0], [0]), ([0], [1]), ([1], [0])])
def test_undefined_scores(actual, predicted):
    result = binary_metrics(actual, predicted)
    assert result.precision == result.recall == result.f1 == 0


@pytest.mark.parametrize("predicted", [[], [0, 1], [2], [np.nan], [[0]], [0.3]])
def test_invalid_scores(predicted):
    with pytest.raises(ValueError):
        binary_metrics([0], predicted)
