"""Training-set statistics and a fixed feature-to-angle scale."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from qnn._numeric import FloatArray, real_array, scalar


@dataclass(frozen=True)
class Preprocessor:
    """Transform real features as scale * (x - mean) / std, without clipping."""

    mean: FloatArray
    std: FloatArray
    scale: float = 1.0

    def __post_init__(self) -> None:
        mean = real_array(self.mean, "mean").copy()
        std = real_array(self.std, "std").copy()
        if mean.ndim != 1 or std.shape != mean.shape or np.any(std <= 0):
            raise ValueError(
                "expected matching vectors and positive standard deviations"
            )
        mean.flags.writeable = std.flags.writeable = False
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)
        object.__setattr__(self, "scale", scalar(self.scale, "scale"))

    @classmethod
    def fit(
        cls, train_x: ArrayLike, *, standardize: bool = True, scale: float = 1.0
    ) -> "Preprocessor":
        """Fit population means and deviations on training rows only."""
        x = real_array(train_x, "training features")
        if x.ndim != 2 or type(standardize) is not bool:
            raise ValueError("expected a feature matrix and boolean standardize")
        if not standardize:
            return cls(np.zeros(x.shape[1]), np.ones(x.shape[1]), scale)
        constant = np.all(x == x[0], axis=0)
        std = x.std(axis=0)
        return cls(
            np.where(constant, x[0], x.mean(axis=0)),
            np.where(constant | (std == 0), 1, std),
            scale,
        )

    def transform(self, x: ArrayLike) -> FloatArray:
        """Apply the same fitted map to one sample or a batch."""
        x = real_array(x, "features")
        if x.ndim not in (1, 2) or x.shape[-1] != self.mean.size:
            raise ValueError("feature dimension differs from training data")
        return real_array((x - self.mean) / self.std * self.scale, "scaled features")
