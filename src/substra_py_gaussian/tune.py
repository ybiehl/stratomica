"""CV tuning for substra_py_gaussian.

API mirrors substra_py.tune but: (a) accepts continuous data (no int
cast), (b) drops ``alpha_e`` from the worker signature in favour of
NIG hyperparameters ``mu0, kappa0, alpha0, beta0``.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Iterable, List

import numpy as np

from .core import train, predict, split_dataset


def _cv_fold_worker(job):
    """Run one (magnitude, alpha_p, alpha_t, fold) combination — returns held-out AUC."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    (tr_data, tr_lab, te_data, te_lab, mg, ap, at,
     phase_1_ite, phase_2_ite,
     alpha_l,
     mu0, kappa0, alpha0, beta0,
     extra, combo_idx,
     seed) = job

    kw = dict(magnitude=mg, phase_1_ite=phase_1_ite, phase_2_ite=phase_2_ite,
              alpha_l=alpha_l, alpha_p=ap, alpha_t=at,
              mu0=mu0, kappa0=kappa0, alpha0=alpha0, beta0=beta0)
    kw.update(extra or {})                       # emission / Dirichlet overrides for this combo

    rng = np.random.default_rng(seed)
    model = train(tr_data, tr_lab, rng=rng, verbose=False, auc_on_train=True, **kw)
    preds = predict(model, te_data)
    te_lab_shift = te_lab + (1 - int(np.asarray(te_lab).min()))
    Nv = int(np.asarray(te_lab_shift).max())

    from sklearn.metrics import roc_auc_score
    auc = 0.0
    used = 0
    for v in range(1, Nv + 1):
        t = (te_lab_shift == v).astype(int)
        if t.sum() == 0 or t.sum() == t.size:
            continue
        auc += roc_auc_score(t, preds[:, v - 1])
        used += 1
    auc = auc / max(used, 1)
    return combo_idx, len(te_lab), auc


def tune(data, labels,
         magnitudes=(0.001, 0.01, 0.1, 1.0),
         nfolds=3,
         phase_1_ite=100, phase_2_ite=50,
         parallel=True, ncores=3,
         alpha_l=1e-100, alpha_p=1.0, alpha_t=1.0,
         mu0=0.0, kappa0=1.0, alpha0=2.0, beta0=1.0,
         seed=42):
    """Return the magnitude with the best mean held-out AUC."""
    magnitudes = list(magnitudes)
    if len(magnitudes) == 1:
        return magnitudes[0]

    res = tune_grid(data, labels,
                    magnitudes=magnitudes, alphas=(alpha_p,),
                    nfolds=nfolds,
                    phase_1_ite=phase_1_ite, phase_2_ite=phase_2_ite,
                    parallel=parallel, ncores=ncores,
                    alpha_l=alpha_l, alpha_t=alpha_t,
                    mu0=mu0, kappa0=kappa0, alpha0=alpha0, beta0=beta0,
                    seed=seed)
    best = max(res, key=lambda r: r["cv_auc"])
    return best["magnitude"]


def tune_grid(data, labels,
              magnitudes=(0.001, 0.01, 0.1, 1.0),
              alphas=(1.0,),
              alpha_ts=None,
              param_sets=None,
              nfolds=3,
              phase_1_ite=100, phase_2_ite=50,
              parallel=True, ncores=3,
              alpha_l=1e-100, alpha_t=1.0,
              mu0=0.0, kappa0=1.0, alpha0=2.0, beta0=1.0,
              seed=42) -> List[dict]:
    """Joint (magnitude, alpha_p, alpha_t) x ``param_sets`` grid CV. One row per combo.

    ``alpha_ts=None`` keeps the scalar ``alpha_t`` fixed (previous behaviour).
    ``param_sets`` is an optional list of dicts of extra ``train`` kwargs (e.g. NIG priors
    ``kappa0/alpha0/beta0`` or the phenotype Dirichlet ``alpha_l``); each is crossed with the
    rest of the grid and echoed back on its row under ``"params"``.
    """
    data = np.asarray(data, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(seed)
    data_parts, label_parts = split_dataset(data, labels, nfolds, rng=rng)
    at_grid = [float(alpha_t)] if alpha_ts is None else [float(a) for a in alpha_ts]
    extras = list(param_sets) if param_sets else [{}]

    combos = [(float(mg), float(ap), float(at), ex)
              for mg in magnitudes for ap in alphas for at in at_grid for ex in extras]

    jobs = []
    for fold in range(nfolds):
        tr_mask = [i for i in range(nfolds) if i != fold]
        tr_data = np.concatenate([data_parts[i] for i in tr_mask], axis=1)
        tr_lab = np.concatenate([label_parts[i] for i in tr_mask])
        te_data = data_parts[fold]
        te_lab = label_parts[fold]
        for idx, (mg, ap, at, ex) in enumerate(combos):
            tag = (mg, ap, at) + tuple(sorted((k, float(v)) for k, v in ex.items()))
            jobs.append((tr_data, tr_lab, te_data, te_lab,
                         mg, ap, at,
                         int(phase_1_ite), int(phase_2_ite),
                         float(alpha_l),
                         float(mu0), float(kappa0), float(alpha0), float(beta0),
                         ex, idx,
                         int(seed + fold * 100000 + hash(tag) % 100)))

    fold_results: dict = {}
    if parallel and ncores > 1:
        with ProcessPoolExecutor(max_workers=ncores) as ex_pool:
            futs = [ex_pool.submit(_cv_fold_worker, job) for job in jobs]
            for fut in as_completed(futs):
                idx, n_te, auc = fut.result()
                fold_results.setdefault(idx, []).append((n_te, auc))
    else:
        for job in jobs:
            idx, n_te, auc = _cv_fold_worker(job)
            fold_results.setdefault(idx, []).append((n_te, auc))

    rows = []
    for idx, parts in fold_results.items():
        mg, ap, at, ex = combos[idx]
        num = sum(n * a for n, a in parts)
        den = sum(n for n, _ in parts)
        rows.append({"magnitude": mg, "alpha_p": ap, "alpha_t": at, "params": dict(ex),
                     "cv_auc": float(num / den if den else 0.0)})
    return rows
