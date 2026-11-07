"""Public interface to the SIB solver.

The numerical engine lives in :mod:`sib_py_fast.SIB_fast`; this module wraps
its entry points so that a fit, a prediction, and a cluster summary are each a
single call on NumPy arrays.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from . import SIB_fast as _engine


def _to_numpy_list(X):
    return [np.ascontiguousarray(x, dtype=np.float64) for x in X]


def _is_simple_lambda(lambda_v, n_views: int, ncom: int) -> bool:
    if len(lambda_v) != n_views:
        raise ValueError("lambda_v must have the same length as X (one entry per view)")
    per_view_lengths = []
    for lv in lambda_v:
        if np.isscalar(lv):
            per_view_lengths.append(1)
        else:
            per_view_lengths.append(len(lv))
    if all(pl == 1 for pl in per_view_lengths):
        return True
    if all(pl == ncom for pl in per_view_lengths):
        return False
    raise ValueError(
        "Each element of lambda_v must be a scalar or a sequence of length ncom"
    )


def train(
    X,
    y,
    ncom: int,
    lambda_v,
    rho: float = 0.5,
    maxit_large: int = 50000,
    tol: float = 1e-5,
    step: float = 1e-2,
    seed: int = 1729,
    r_x=(0,),
    r_y: float = 0,
    X_dist: Sequence[str] = ("Gaussian",),
    y_dist: str = "Gaussian",
    verbose: bool = False,
) -> dict:
    """Fit a supervised integrative bicluster model.

    Args:
        X: List with one ``(n_samples, n_features_d)`` array per data view.
        y: Outcome vector of length ``n_samples``.
        ncom: Number of biclusters (components) to estimate.
        lambda_v: Sparsity penalty on the feature loadings, one entry per
            view. Each entry is either a scalar, applied to every component,
            or a sequence of length ``ncom`` with one penalty per component.
        rho: Weight of the outcome term relative to the data-reconstruction
            term.
        maxit_large: Maximum number of optimisation iterations.
        tol: Convergence tolerance on the relative change of the objective.
        step: Gradient step size.
        seed: Seed of the random initialisation.
        r_x: Dispersion parameters of the views, used by the negative-binomial
            observation model.
        r_y: Dispersion parameter of the outcome, used by the negative-binomial
            outcome model.
        X_dist: Observation model per view: ``"Gaussian"``, ``"Binomial"``,
            ``"Poisson"`` or ``"NegBinomial"``.
        y_dist: Observation model of the outcome, same choices as ``X_dist``.
        verbose: Print the objective during optimisation.

    Returns:
        Dict with the fitted parameters: ``w`` (sample memberships,
        ``n_samples × ncom``), ``v`` (feature loadings per view), ``mu`` (view
        offsets), ``beta`` (outcome coefficients per bicluster), and ``loss``
        (objective trace). Pass it to :func:`predict` and :func:`summary`.
    """
    X_np = _to_numpy_list(X)
    y_np = np.ascontiguousarray(np.asarray(y), dtype=np.float64)

    lambda_v_list = list(lambda_v)
    simple = _is_simple_lambda(lambda_v_list, len(X_np), ncom)

    if simple:
        lambda_arg = [float(lv if np.isscalar(lv) else lv[0]) for lv in lambda_v_list]
        res = _engine.solve_bicluster_v0(
            X=X_np,
            y=y_np,
            ncom=int(ncom),
            lambda_v=lambda_arg,
            rho=rho,
            maxit_large=int(maxit_large),
            tol=tol,
            step=step,
            seed=int(seed),
            r_x=list(r_x),
            r_y=r_y,
            X_dist=list(X_dist),
            y_dist=y_dist,
            verbose=verbose,
        )
    else:
        lambda_arg = [list(lv) for lv in lambda_v_list]
        res = _engine.solve_bicluster_v0_change_lambda(
            X=X_np,
            y=y_np,
            ncom=int(ncom),
            lambda_v=lambda_arg,
            rho=rho,
            maxit_large=int(maxit_large),
            tol=tol,
            step=step,
            seed=int(seed),
            r_x=list(r_x),
            r_y=r_y,
            X_dist=list(X_dist),
            y_dist=y_dist,
            verbose=verbose,
        )
    return res


def _predict_from_params(
    X,
    ncom: int,
    v_hat,
    mu_hat,
    beta_hat=None,
    maxit_large: int = 50000,
    tol: float = 1e-5,
    step: float = 1e-2,
    seed: int = 1729,
    r_x=(0,),
    X_dist: Sequence[str] = ("Gaussian",),
    verbose: bool = False,
) -> dict:
    """Infer memberships for new samples from learned loadings and offsets."""
    X_np = _to_numpy_list(X)
    v_np = _to_numpy_list(v_hat)
    mu_np = [np.ascontiguousarray(np.asarray(m), dtype=np.float64).ravel() for m in mu_hat]

    pred = _engine.predict_uw(
        X=X_np,
        ncom=int(ncom),
        v_hat=v_np,
        mu_hat=mu_np,
        maxit_large=int(maxit_large),
        tol=tol,
        step=step,
        seed=int(seed),
        r_x=list(r_x),
        X_dist=list(X_dist),
        verbose=verbose,
    )
    out = {"u": pred["u"], "w": pred["w"], "loss": pred["loss"], "loss_change": pred["loss_change"]}
    out["samp"] = np.argmax(pred["w"], axis=1)
    if beta_hat is not None:
        beta_np = np.ascontiguousarray(np.asarray(beta_hat), dtype=np.float64).ravel()
        out["pred_y"] = pred["w"] @ beta_np
    return out


def predict(
    model: dict,
    X,
    ncom: int | None = None,
    maxit_large: int = 50000,
    tol: float = 1e-5,
    step: float = 1e-2,
    seed: int = 1729,
    r_x=(0,),
    X_dist: Sequence[str] = ("Gaussian",),
    verbose: bool = False,
) -> dict:
    """Assign new samples to the biclusters of a fitted model.

    The feature loadings and offsets of ``model`` are held fixed while the
    memberships of the new samples are optimised.

    Args:
        model: Dict returned by :func:`train`.
        X: List with one ``(n_new_samples, n_features_d)`` array per view, in
            the same view order as used for training.
        ncom: Number of biclusters; inferred from ``model`` when omitted.
        maxit_large: Maximum number of optimisation iterations.
        tol: Convergence tolerance on the relative change of the objective.
        step: Gradient step size.
        seed: Seed of the random initialisation.
        r_x: Dispersion parameters of the views (negative-binomial model).
        X_dist: Observation model per view, as in :func:`train`.
        verbose: Print the objective during optimisation.

    Returns:
        Dict with ``w`` (membership weights, ``n_new_samples × ncom``), ``samp``
        (hard bicluster assignment per sample), ``u``, ``loss``,
        ``loss_change``, and, when the model carries outcome coefficients,
        ``pred_y`` (predicted outcome score per sample).
    """
    v_hat = model["v"]
    mu_hat = model["mu"]
    beta_hat = model.get("beta")
    if ncom is None:
        first = np.asarray(v_hat[0])
        ncom = int(first.shape[1]) if first.ndim == 2 else len(v_hat)
    return _predict_from_params(
        X=X,
        ncom=int(ncom),
        v_hat=v_hat,
        mu_hat=mu_hat,
        beta_hat=beta_hat,
        maxit_large=maxit_large,
        tol=tol,
        step=step,
        seed=seed,
        r_x=r_x,
        X_dist=X_dist,
        verbose=verbose,
    )


def summary(model: dict) -> dict:
    """Extract sample and feature assignments from a fitted model.

    Args:
        model: Dict returned by :func:`train`.

    Returns:
        Dict with ``sample_cluster`` (mapping from bicluster index to the
        0-based indices of its samples) and ``var_cluster`` (per view, the
        0-based indices of the features selected for each bicluster).
    """
    return {
        "sample_cluster": _engine.assign_sample_cluster(model["w"]),
        "var_cluster": _engine.assign_var_cluster(model["v"]),
    }
