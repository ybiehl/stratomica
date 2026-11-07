"""Multi-chain training + consensus — port of ``SUBSTRA.train_consensus``.

Replaces R's ``foreach`` + ``doParallel`` with
``concurrent.futures.ProcessPoolExecutor``.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Optional

import numpy as np

from .aggregate import aggregate
from .core import train
from .tune import tune_grid


def _chain_worker(job):
    """Run a single SUBSTRA.train chain. Lives at module level for spawn-safety."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    (data, labels, magnitude,
     phase_1_ite, phase_2_ite,
     alpha_l, alpha_p, alpha_t, alpha_e,
     seed, chain_idx) = job
    rng = np.random.default_rng(seed)
    model = train(data, labels,
                  magnitude=magnitude,
                  phase_1_ite=phase_1_ite, phase_2_ite=phase_2_ite,
                  alpha_l=alpha_l, alpha_p=alpha_p,
                  alpha_t=alpha_t, alpha_e=alpha_e,
                  rng=rng, verbose=False, auc_on_train=True)
    return chain_idx, model


def train_consensus(data, labels,
                    ntimes=5, parallel=True, ncores=5,
                    magnitudes=(0.001, 0.01, 0.1, 1.0, 10.0),
                    alphas=(1.0,),
                    alpha_ts=None,
                    nfolds_tune=3,
                    phase_1_ite_tune=100, phase_2_ite_tune=50,
                    phase_1_ite_train=100, phase_2_ite_train=50,
                    alpha_l=1e-100, alpha_p=1.0,
                    alpha_t=1.0, alpha_e=1.0,
                    seed=42, verbose=True, pretuned=None):
    """Tune → train ``ntimes`` chains → aggregate. Mirrors SUBSTRA.R 695-761.

    ``pretuned=(magnitude, alpha_p[, alpha_t])`` skips the CV grid entirely and trains at
    that combination — for callers that already resolved the grid themselves and only need
    the consensus fit.
    """
    # ── Tune ────────────────────────────────────────────────────────────────
    if pretuned is not None:
        rows = []
        magnitude, alpha_p_best = float(pretuned[0]), float(pretuned[1])
        alpha_t_best = float(pretuned[2]) if len(pretuned) > 2 else float(alpha_t)
        if verbose:
            print(f"[substra_py] Pre-tuned: magnitude={magnitude} alpha_p={alpha_p_best} "
                  f"alpha_t={alpha_t_best} (CV grid skipped)")
    else:
        if verbose:
            print("[substra_py] Tuning joint (magnitude, alpha_p, alpha_t) grid ...")
        rows = tune_grid(data, labels,
                         magnitudes=magnitudes, alphas=alphas, alpha_ts=alpha_ts,
                         nfolds=nfolds_tune,
                         phase_1_ite=phase_1_ite_tune,
                         phase_2_ite=phase_2_ite_tune,
                         parallel=parallel,
                         ncores=min(ncores, nfolds_tune),
                         alpha_l=alpha_l, alpha_t=alpha_t, alpha_e=alpha_e,
                         seed=seed)
        best = max(rows, key=lambda r: r["cv_auc"])
        magnitude = best["magnitude"]
        alpha_p_best = best["alpha_p"]
        alpha_t_best = best["alpha_t"]
        if verbose:
            print(f"[substra_py] Tuned: magnitude={magnitude} alpha_p={alpha_p_best} "
                  f"alpha_t={alpha_t_best} cv_auc={best['cv_auc']:.4f}")

    # ── Train chains ────────────────────────────────────────────────────────
    jobs = []
    for i in range(ntimes):
        jobs.append((data, labels, magnitude,
                     int(phase_1_ite_train), int(phase_2_ite_train),
                     float(alpha_l), float(alpha_p_best),
                     float(alpha_t_best), float(alpha_e),
                     int(seed + i * 1000), i))

    models = [None] * ntimes
    if parallel and ncores > 1 and ntimes > 1:
        with ProcessPoolExecutor(max_workers=ncores) as ex:
            futs = [ex.submit(_chain_worker, job) for job in jobs]
            for fut in as_completed(futs):
                idx, model = fut.result()
                models[idx] = model
    else:
        for job in jobs:
            idx, model = _chain_worker(job)
            models[idx] = model

    aucs = np.array([m.get("train_auc", float("nan")) for m in models])
    best_idx = int(np.nanargmax(aucs))
    best_model = models[best_idx]

    # ── Aggregate ───────────────────────────────────────────────────────────
    agg = None
    if ntimes > 1:
        results_kp = np.stack([m["column_clusters"] for m in models], axis=0)
        results_kt = np.stack([m["row_clusters"] for m in models], axis=0)
        results_w = np.stack([m["row_weights"] for m in models], axis=0)
        agg = aggregate(results_kp, results_kt, results_w)

    return {
        "best_model": best_model,
        "best_idx": best_idx,
        "aucs": aucs,
        "tuned_magnitude": magnitude,
        "tuned_alpha_p": alpha_p_best,
        "tuned_alpha_t": alpha_t_best,
        "tune_grid": rows,
        "consensus": agg,
        "models": models,
    }
