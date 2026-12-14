# Third-party code

Stratomica is released under GPL-3.0-or-later (see `LICENSE.txt`). Two of its
packages build on software written by others.

## Supervised Integrative Biclustering (SIB)

`src/sib_py_fast/SIB_fast.py` is adapted from the Python engine of the
`SupervisedIntegrativeBic` R package by Kaifeng Yang, Thierry Chekouo and
Sandra E. Safo (https://github.com/KevenY/SupervisedIntegrativeBiclustering),
and is included with the authors' permission. Changes made for Stratomica:
batched tensor operations, in-place parameter updates and fused objective
evaluations.

Yang, K., Chekouo, T., Safo, S. E. (2025). Supervised Integrative Biclustering
with applications to Alzheimer's Disease. arXiv:2505.04830.

## SUBSTRA

`src/substra_py` is a Python reimplementation of the SUBSTRA R code by Sahand
Khakabimamaghani and co-authors (https://github.com/sahandk/SUBSTRA, GPL-3.0).
`src/substra_py_gaussian` extends that model with a Gaussian emission.

Khakabimamaghani, S., Kelkar, Y. D., Grande, B. M., Morin, R. D., Ester, M.,
Ziemek, D. (2019). SUBSTRA: Supervised Bayesian Patient Stratification.
Bioinformatics 35(18), 3263-3272.
