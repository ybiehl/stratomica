# Stratomica

Supervised biclustering for patient stratification, in Python.

Stratomica finds groups of samples that share a pattern over a subset of
features (biclusters) while using a sample-level outcome or phenotype label to
guide the search. It bundles three algorithms behind the same small interface:

| Package | Algorithm | Input |
|---|---|---|
| `sib_py_fast` | Supervised Integrative Biclustering (SIB; Yang, Chekouo & Safo, 2025) for one or more data views and a continuous or discrete outcome | views as `(samples × features)` arrays + outcome `y` |
| `substra_py` | SUBSTRA (Khakabimamaghani et al., 2019), a Bayesian biclustering model for binary data with phenotype supervision | one `(features × samples)` binary matrix + class labels |
| `substra_py_gaussian` | Gaussian extension of SUBSTRA for continuous data such as z-scored expression values | one `(features × samples)` real matrix + class labels |

All three run in-process on NumPy arrays: SIB on a PyTorch solver, SUBSTRA on
Numba-compiled Gibbs sampling.

## Installation

Requires Python 3.10 or newer.

```bash
pip install git+https://github.com/ybiehl/stratomica.git
```

The dependencies (NumPy, SciPy, pandas, scikit-learn, PyTorch, Numba, joblib)
are installed automatically. The first SUBSTRA call in a session takes a few
seconds longer while Numba compiles the samplers.

## Usage

### SIB: multi-view biclustering with an outcome

```python
import numpy as np
from sib_py_fast import train, predict, summary

rng = np.random.default_rng(0)
n = 60
y = rng.normal(size=n)                                  # outcome, one value per sample
view_1 = rng.normal(size=(n, 200))                      # samples x features
view_2 = rng.normal(size=(n, 50))
view_1[:, :10] += 1.5 * y[:, None]                      # plant an outcome-related signal

model = train(
    [view_1, view_2], y,
    ncom=2,                       # number of biclusters
    lambda_v=[0.1, 0.1],          # sparsity penalty per view
    X_dist=("Gaussian", "Gaussian"),
    y_dist="Gaussian",            # or "Binomial", "Poisson", "NegBinomial"
)

clusters = summary(model)         # {"sample_cluster": {...}, "var_cluster": [...]}
scores = predict(model, [view_1, view_2])["pred_y"]
```

### SUBSTRA: binary data with class labels

```python
import numpy as np
import substra_py

rng = np.random.default_rng(0)
data = rng.integers(0, 2, size=(500, 80))              # features x samples, values in {0, 1}
labels = rng.integers(0, 2, size=80)                   # one class label per sample

model = substra_py.train(data, labels, magnitude=1.0)
probabilities = substra_py.predict(model, data)        # (samples, classes)

model["column_clusters"]                               # sample clusters
model["row_clusters"]                                  # feature clusters
model["row_weights"]                                   # phenotype relevance of each feature
```

### Gaussian SUBSTRA: continuous data with class labels

```python
import numpy as np
import substra_py_gaussian

# expression: features x samples, standardised per feature on the training data
expression = (expression - expression.mean(axis=1, keepdims=True)) / expression.std(axis=1, keepdims=True)

model = substra_py_gaussian.train(expression, labels, magnitude=0.1)
probabilities = substra_py_gaussian.predict(model, new_expression)
```

`substra_py` and `substra_py_gaussian` share one interface. Both also provide
`tune` and `tune_grid` (cross-validated selection of `magnitude` and the
clustering concentrations), `split_dataset`, and `train_consensus`, which fits
several independent chains in parallel and aggregates them into a consensus
model. SUBSTRA is stochastic; pass `rng=np.random.default_rng(seed)` for
reproducible fits.

Three runnable scripts with synthetic data are in `examples/`.

## Documentation

User guide and API reference: https://stratomica.readthedocs.io

## Citing

If you use Stratomica in your research, please cite the software (see
`CITATION.cff`) together with the method papers:

- Yang, K., Chekouo, T., Safo, S. E. (2025). Supervised Integrative
  Biclustering with applications to Alzheimer's Disease. arXiv:2505.04830.
- Khakabimamaghani, S. et al. (2019). SUBSTRA: Supervised Bayesian Patient
  Stratification. *Bioinformatics* 35(18), 3263–3272.

## License

GPL-3.0-or-later. See `LICENSE.txt`. The SIB and SUBSTRA packages build on the original
authors' code; see `NOTICE.md` for the credits.
