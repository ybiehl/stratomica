"""Supervised Integrative Biclustering (SIB).

SIB jointly identifies subsets of samples and the sparse, view-specific
features that characterise them, using a sample-level outcome to guide the
discovery. One or more data views may be supplied (method: Yang, Chekouo &
Safo, 2025).

Entry points: :func:`train`, :func:`predict`, :func:`summary`.
"""

from importlib.metadata import PackageNotFoundError, version

from .core import predict, summary, train

try:
    __version__ = version("stratomica")
except PackageNotFoundError:  # running from a source checkout
    __version__ = "0.0.0"

__all__ = ["train", "predict", "summary", "__version__"]
