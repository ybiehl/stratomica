# Quickstart

Every algorithm exposes the same high-level entry points: `train` to fit a
model and `predict` to score new samples; SIB adds `summary` to extract
cluster assignments. All functions take and return NumPy arrays (models are
plain dictionaries).

## SIB: multi-view data with an outcome

`sib_py_fast.train` fits a model on a list of views, each a
`(samples × features)` matrix, and an outcome vector `y` with one value per
sample.

```python
import numpy as np
from sib_py_fast import train, predict, summary

rng = np.random.default_rng(0)
n = 60
y = rng.normal(size=n)                      # outcome, one value per sample
view_1 = rng.normal(size=(n, 200))          # samples x features
view_2 = rng.normal(size=(n, 50))
view_1[:, :10] += 1.5 * y[:, None]          # plant an outcome-related signal

model = train(
    [view_1, view_2], y,
    ncom=2,                                 # number of biclusters
    lambda_v=[0.1, 0.1],                    # sparsity penalty per view
    X_dist=("Gaussian", "Gaussian"),
    y_dist="Gaussian",                      # or "Binomial", "Poisson", "NegBinomial"
)

clusters = summary(model)
clusters["sample_cluster"]                  # bicluster -> sample indices
clusters["var_cluster"]                     # per view: bicluster -> feature indices

scores = predict(model, [view_1, view_2])["pred_y"]
```

`lambda_v` takes one entry per view; each entry is either a scalar (one
penalty for all biclusters) or a sequence of length `ncom` (one penalty per
bicluster). See {func}`sib_py_fast.train` for the full parameter list.

## SUBSTRA: binary data with class labels

`substra_py.train` takes one `(features × samples)` binary matrix and an
integer class label per sample.

```python
import numpy as np
import substra_py

rng = np.random.default_rng(0)
data = rng.integers(0, 2, size=(500, 80))      # features x samples, values in {0, 1}
labels = rng.integers(0, 2, size=80)           # one class label per sample

model = substra_py.train(data, labels, magnitude=1.0, rng=rng)
probabilities = substra_py.predict(model, data)   # (samples, classes)

model["column_clusters"]                       # sample clusters
model["row_clusters"]                          # feature clusters
model["row_weights"]                           # phenotype relevance of each feature
```

SUBSTRA is stochastic: pass `rng=np.random.default_rng(seed)` for reproducible
fits. `magnitude` (the feature-weight step size) is the main parameter to
tune; `tune` and `tune_grid` select it by cross-validation, and
`train_consensus` fits several chains and aggregates them.

## Gaussian SUBSTRA: continuous data with class labels

`substra_py_gaussian` has the same interface and expects a
`(features × samples)` matrix of continuous values, standardised per feature
using statistics of the training samples only.

```python
import numpy as np
import substra_py_gaussian

mean = train_expression.mean(axis=1, keepdims=True)
std = train_expression.std(axis=1, keepdims=True)
train_z = (train_expression - mean) / std
test_z = (test_expression - mean) / std

model = substra_py_gaussian.train(train_z, train_labels, magnitude=0.1)
probabilities = substra_py_gaussian.predict(model, test_z)
```

## Runnable examples

The repository's `examples/` folder contains one script per algorithm with
small synthetic data and short iteration budgets. They show the complete
fit-and-predict flow and finish in seconds, but are not meant to produce
meaningful models.
