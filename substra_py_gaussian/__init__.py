"""Gaussian SUBSTRA: supervised Bayesian patient stratification on continuous data.

Extension of SUBSTRA (Khakabimamaghani et al., 2019) from binary to
continuous features such as standardised expression values. The clustering
priors, phenotype model, two-phase sampling scheme and consensus training are
those of :mod:`substra_py`; the Bernoulli emission is replaced by a Gaussian
emission with a Normal-Inverse-Gamma prior, whose Student-t posterior
predictive enters the Gibbs updates.

The interface is identical to :mod:`substra_py`. Instead of the Beta
concentration ``alpha_e``, :func:`train` takes the prior hyperparameters
``mu0``, ``kappa0``, ``alpha0`` and ``beta0``, whose defaults suit input that
is standardised per feature.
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
