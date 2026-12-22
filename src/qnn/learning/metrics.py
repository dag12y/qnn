"""Binary classification and scalar regression metrics."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import scalar
from qnn.data._validation import binary, continuous

from .losses import mae, mse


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


@dataclass(frozen=True)
class RegressionMetrics:
    """Errors in the supplied units. R² is undefined for constant targets."""

    mse: float
    rmse: float
    mae: float
    r2: float | None


def regression_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> RegressionMetrics:
    """Compare equal-length vectors against a constant mean predictor."""
    actual, predicted = continuous(y_true), continuous(y_pred)
    squared = mse(predicted, actual).value
    absolute = mae(predicted, actual).value
    # Explicit equality also detects repeated decimals whose mean rounds differently.
    r2 = None
    if not np.all(actual == actual[0]):
        # Normalizing both sums by the same scale avoids squaring tiny
        # differences before forming their ratio.
        scale = np.max(np.abs(actual))
        centered = actual / scale
        centered -= centered.mean()
        with np.errstate(over="ignore"):
            relative = (predicted - actual) / scale
            r2 = scalar(1 - (relative @ relative) / (centered @ centered), "R²")
    return RegressionMetrics(squared, float(np.sqrt(squared)), absolute, r2)
