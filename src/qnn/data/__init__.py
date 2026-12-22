"""Synthetic datasets and preprocessing for classification and regression."""

from .batching import iter_minibatches, shuffle_dataset
from .datasets import make_dataset
from .preprocessing import Preprocessor, TargetScaler
from .splitting import Split, random_split, stratified_split

__all__ = [
    "Preprocessor",
    "Split",
    "TargetScaler",
    "iter_minibatches",
    "make_dataset",
    "random_split",
    "shuffle_dataset",
    "stratified_split",
]
