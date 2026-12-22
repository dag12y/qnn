"""Binary classification scores with class one positive."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from qnn.data._validation import binary


@dataclass(frozen=True)
class BinaryMetrics:
    """Rows are actual classes, columns predicted classes, both ordered 0, 1."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]


def binary_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> BinaryMetrics:
    """Compute all scores from [[TN, FP], [FN, TP]]. Undefined ratios give zero."""
    actual, predicted = binary(y_true), binary(y_pred)
    if actual.shape != predicted.shape:
        raise ValueError("prediction and label shapes must match")
    tn, fp, fn, tp = map(int, np.bincount(2 * actual + predicted, minlength=4))
    return BinaryMetrics(
        accuracy=(tn + tp) / len(actual),
        precision=tp / (tp + fp) if tp + fp else 0.0,
        recall=tp / (tp + fn) if tp + fn else 0.0,
        f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        confusion_matrix=((tn, fp), (fn, tp)),
    )
