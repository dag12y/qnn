"""Synthetic datasets and preprocessing for classification and regression."""

from .batching import iter_minibatches, shuffle_dataset
from .datasets import make_dataset
from .harmonics import (
    HARMONIC_ORDER,
    harmonic_combination,
    real_harmonic,
    real_harmonics,
)
from .preprocessing import Preprocessor, TargetScaler
from .sphere import (
    angular_grid,
    cartesian_to_spherical,
    sample_sphere,
    sphere_quadrature,
    spherical_to_cartesian,
)
from .spherical_datasets import (
    SphericalDataset,
    degree_two_matrix,
    make_spherical_dataset,
)
from .splitting import Split, random_split, stratified_split

__all__ = [
    "HARMONIC_ORDER",
    "Preprocessor",
    "SphericalDataset",
    "Split",
    "TargetScaler",
    "angular_grid",
    "cartesian_to_spherical",
    "degree_two_matrix",
    "harmonic_combination",
    "iter_minibatches",
    "make_dataset",
    "make_spherical_dataset",
    "random_split",
    "real_harmonic",
    "real_harmonics",
    "sample_sphere",
    "shuffle_dataset",
    "sphere_quadrature",
    "spherical_to_cartesian",
    "stratified_split",
]
