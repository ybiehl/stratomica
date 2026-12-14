# Algorithms

Stratomica implements three related supervised biclustering methods. This page
explains what each one does and which data it expects; the per-function
contracts are in the {doc}`api/index`.

## Choosing a method

| You have | Use |
|---|---|
| One or more data views (for example expression and proteomics) measured on the same samples, plus an outcome that may be continuous, binary or a count | `sib_py_fast` |
| One binary feature matrix (for example thresholded expression or mutation calls) and a class label per sample | `substra_py` |
| One continuous feature matrix (for example standardised log-expression) and a class label per sample | `substra_py_gaussian` |

Note the input orientation: SIB takes each view as a `(samples × features)`
array, while both SUBSTRA packages take a single `(features × samples)` matrix.

## SIB — Supervised Integrative Biclustering

`sib_py_fast` implements SIB (Yang, Chekouo & Safo, 2025). SIB fits a
supervised, low-rank factorisation: each sample receives membership weights
over `ncom` biclusters, each bicluster is characterised by sparse,
view-specific feature loadings, and a sample-level outcome `y` guides which
biclusters are found. The outcome and each view can follow a Gaussian,
binomial, Poisson or negative-binomial observation model.

Fitting is a projected gradient descent with simplex and sparsity constraints,
implemented on batched PyTorch tensor operations. `train` returns the
memberships, loadings, view offsets and outcome coefficients; `summary` turns
them into sample and feature assignments; `predict` assigns new samples with
the loadings held fixed and returns an outcome score.

## SUBSTRA — supervised Bayesian stratification of binary data

`substra_py` implements SUBSTRA (Khakabimamaghani et al., 2019). SUBSTRA is a
Dirichlet-process (Chinese restaurant process) biclustering model: samples and
features are each partitioned into an unbounded number of clusters, every
sample-cluster × feature-cluster block has its own Bernoulli emission
probability, and a Dirichlet-categorical phenotype model links sample clusters
to the labels. Learned feature weights favour features whose structure is
phenotype-relevant.

Inference runs in two phases. Phase I is pure Gibbs sampling until the sample
clustering stabilises (Rand-index convergence); Phase II alternates Gibbs
sweeps with gradient steps on the feature weights, accepting a step when the
training AUC improves. The sweeps are compiled with Numba, and
`train_consensus` fits several independent chains in parallel and aggregates
them into a consensus clustering.

## Gaussian SUBSTRA — the same model for continuous data

`substra_py_gaussian` keeps the SUBSTRA model and inference scheme but replaces
the Bernoulli emission with a Gaussian one: each block has its own mean and
variance with a Normal-Inverse-Gamma prior. Integrating the block parameters
out gives a Student-t posterior predictive, which takes the place of the
Bernoulli probability in the Gibbs and feature-weight updates. Each block is
summarised by three sufficient statistics (count, sum, sum of squares), so the
sampler never revisits the raw data.

Use it on data standardised per feature; the default hyperparameters
(`mu0=0`, `kappa0=1`, `alpha0=2`, `beta0=1`) assume centred, unit-variance
input. The interface, including `tune`, `tune_grid` and `train_consensus`, is
identical to `substra_py`.

## References

- Yang, K., Chekouo, T., Safo, S. E. (2025). Supervised Integrative
  Biclustering with applications to Alzheimer's Disease. arXiv:2505.04830.
- Khakabimamaghani, S., Kelkar, Y. D., Grande, B. M., Morin, R. D., Ester, M.,
  Ziemek, D. (2019). SUBSTRA: Supervised Bayesian Patient Stratification.
  *Bioinformatics* 35(18), 3263–3272.
