substra_py_gaussian — SUBSTRA (continuous data)
===============================================

.. currentmodule:: substra_py_gaussian

Gaussian-emission extension of SUBSTRA for continuous feature matrices with
phenotype labels. Same interface as :mod:`substra_py`; input matrices are
``(features × samples)`` and should be standardised per feature.

.. autofunction:: train

.. autofunction:: predict

.. autofunction:: split_dataset

.. autofunction:: aggregate

.. autofunction:: tune

.. autofunction:: tune_grid

.. autofunction:: train_consensus
