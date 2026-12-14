# Stratomica documentation

**Stratomica** is a Python library for supervised biclustering: finding groups
of samples that share a pattern over a subset of features while a sample-level
outcome or phenotype label guides the search. It is aimed at patient
stratification and feature discovery on molecular data.

The library bundles three algorithms behind the same small interface
(`train`, `predict`, and helpers):

- **`sib_py_fast`** — Supervised Integrative Biclustering (SIB; Yang, Chekouo
  & Safo, 2025) for one or more data views and a continuous or discrete
  outcome.
- **`substra_py`** — SUBSTRA (Khakabimamaghani et al., 2019), a Bayesian
  biclustering model for binary data with phenotype supervision.
- **`substra_py_gaussian`** — an extension of SUBSTRA to continuous data such
  as standardised expression values, using a Gaussian emission model.

All three run in-process on NumPy arrays. Start with {doc}`installation` and
{doc}`quickstart`; {doc}`algorithms` explains what each method does and when
to use it.

```{toctree}
:maxdepth: 2
:caption: Getting started

installation
quickstart
```

```{toctree}
:maxdepth: 2
:caption: Guides

algorithms
```

```{toctree}
:maxdepth: 2
:caption: API reference

api/index
```

## Indices

- {ref}`genindex`
- {ref}`modindex`
- {ref}`search`
