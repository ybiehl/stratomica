"""SUBSTRA: supervised Bayesian patient stratification on binary data.

Python implementation of SUBSTRA (Khakabimamaghani et al., 2019): a
Dirichlet-process biclustering model with a Bernoulli emission that learns
feature weights favouring phenotype-relevant structure. The priors, update
equations and two-phase sampling scheme follow the original method; the Gibbs
sweeps are compiled with Numba and independent chains run in parallel.

Entry points: :func:`train`, :func:`predict`, :func:`split_dataset`,
:func:`tune`, :func:`tune_grid`, :func:`aggregate`, :func:`train_consensus`.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from .aggregate import aggregate
from .core import predict, split_dataset, train
from .train_consensus import train_consensus
from .tune import tune, tune_grid

try:
    __version__ = version("stratomica")
except PackageNotFoundError:  # running from a source checkout
    __version__ = "0.0.0"

__all__ = [
    "train",
    "predict",
    "split_dataset",
    "aggregate",
    "tune",
    "tune_grid",
    "train_consensus",
    "__version__",
]
