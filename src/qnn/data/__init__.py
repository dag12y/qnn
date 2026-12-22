"""Synthetic datasets and preprocessing for binary classification."""

from .batching import iter_minibatches, shuffle_dataset
from .datasets import make_dataset
from .preprocessing import Preprocessor
from .splitting import Split, stratified_split

__all__ = [
    "Preprocessor",
    "Split",
    "iter_minibatches",
    "make_dataset",
    "shuffle_dataset",
    "stratified_split",
]
