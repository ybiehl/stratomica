"""SUBSTRA-Gaussian core sampler.

Continuous-feature variant of ``substra_py.core``. The sampler skeleton
(CRP priors, two-phase scheme, Phase-II gradient descent on gene
weights, Rand-index convergence, log-sum-exp stabilisation) is
identical to the Bernoulli reference; only the emission distribution
and its sufficient statistics change.

In short,
$$e_{ij} \\mid c^p_i=k, c^t_j=l \\sim \\mathcal{N}(\\mu_{kl}, \\sigma^2_{kl}),
  \\quad (\\mu_{kl}, \\sigma^2_{kl}) \\sim \\text{NIG}(\\mu_0, \\kappa_0, \\alpha_0, \\beta_0),$$
collapsed via NIG-Normal conjugacy gives a Student-t posterior
predictive
$$p(e^\\star \\mid \\text{bicluster}) = t_{2\\alpha_n}(\\mu_n, \\beta_n(\\kappa_n+1)/(\\alpha_n\\kappa_n)).$$

Per-bicluster sufficient stats: ``(N, S1=sum x, S2=sum x^2)``.
"""

from __future__ import annotations

import math
import sys
from typing import Optional

import numpy as np
from scipy.special import gammaln
from sklearn.metrics import roc_auc_score
from sklearn.metrics.cluster import rand_score

try:
    from numba import njit
    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]
        def deco(f):
            return f
        return deco


_LOG_DBL_MAX = math.log(sys.float_info.max)


# ── small numba helpers ─────────────────────────────────────────────────────

@njit(cache=True)
# Gibbs helper: draw a cluster index from unnormalised probabilities (§2.3 sampling).
def _sample_categorical(weights, rand_u):
    total = 0.0
    for v in weights:
        total += v
    u = rand_u * total
    cum = 0.0
    for i in range(weights.shape[0]):
        cum += weights[i]
        if u <= cum:
            return i
    return weights.shape[0] - 1


@njit(cache=True)
# Numerical guard: rescale log-probs by log(DBLMAX)-max-log(n) so exp() can't over/underflow.
def _log_sum_exp_stabilise(logs, log_dbl_max):
    m = logs[0]
    for i in range(1, logs.shape[0]):
        if logs[i] > m:
            m = logs[i]
    shift = log_dbl_max - m - math.log(logs.shape[0])
    for i in range(logs.shape[0]):
        logs[i] = math.exp(logs[i] + shift)


# ── NIG / Student-t helpers ─────────────────────────────────────────────────

@njit(cache=True)
# Emission posterior (Gaussian variant of Eq. 5): NIG-Normal conjugacy → posterior
# (mu_n, kappa_n, alpha_n, beta_n) for a bicluster from its (N, Σx, Σx²) suff stats.
def _nig_posterior(N, S1, S2, mu0, kappa0, alpha0, beta0):
    """Return posterior (mu_n, kappa_n, alpha_n, beta_n) from suff stats.

    Falls back to the prior when ``N <= 0`` (empty bicluster).
    """
    if N <= 0:
        return mu0, kappa0, alpha0, beta0
    Nf = float(N)
    mean = S1 / Nf
    SS = S2 - Nf * mean * mean
    if SS < 0.0:
        SS = 0.0  # numerical guard for tiny negative values
    kappa_n = kappa0 + Nf
    mu_n = (kappa0 * mu0 + S1) / kappa_n
    alpha_n = alpha0 + 0.5 * Nf
    diff = mean - mu0
    beta_n = beta0 + 0.5 * SS + (kappa0 * Nf) / (2.0 * kappa_n) * diff * diff
    return mu_n, kappa_n, alpha_n, beta_n


@njit(cache=True)
# Emission likelihood (Gaussian variant): Student-t posterior-predictive log density,
# the continuous replacement for the Bernoulli/θ term in Eq. 2 / Eq. 3.
def _log_t_pdf(x, mu_n, kappa_n, alpha_n, beta_n):
    """Student-t posterior-predictive log density at scalar ``x``."""
    tau = beta_n * (kappa_n + 1.0) / (alpha_n * kappa_n)
    diff = x - mu_n
    return (math.lgamma(alpha_n + 0.5) - math.lgamma(alpha_n)
            - 0.5 * math.log(2.0 * alpha_n * tau * math.pi)
            - (alpha_n + 0.5) * math.log1p(diff * diff / (2.0 * alpha_n * tau)))


# ── Phase-0 sufficient-stats initialisation ─────────────────────────────────

# §2.3.1 Phase 0 (Initialization): random clusters + initial sufficient statistics.
def _initialise(data, labels, magnitude, rng):
    """Random seed of kp, kt and full sufficient-stat initialisation.

    Mirrors ``substra_py._initialise`` but builds Gaussian sufficient
    statistics ``(N, S1, S2)`` per bicluster / per-patient-per-row /
    per-gene-per-column instead of binary count buckets.
    """
    Nt, Np = data.shape
    Nv = int(labels.max())
    Kp = Np
    Kt = Nt

    # Phase 0: seed each patient's column-cluster only among IDs that encode its
    # phenotype (candidates spaced by Nv) so two different-phenotype patients never
    # co-seed a cluster — enforces Assumption 3 (§2, §2.3.1).
    kp = np.zeros(Np, dtype=np.int64)
    cap_p = max(1, int(round(math.sqrt(Np))))
    for i in range(Np):
        li = int(labels[i])
        cands = list(range(li, cap_p + 1, Nv))
        if not cands:
            cands = [li]
        kp[i] = cands[int(rng.integers(0, len(cands)))]

    # Phase 0: seed each transcript's row-cluster uniformly at random.
    cap_t = max(1, int(round(math.sqrt(Nt))))
    kt = rng.integers(1, cap_t + 1, size=Nt, dtype=np.int64)

    npINkp = np.zeros(Kp + 1, dtype=np.int64)
    ntINkt = np.zeros(Kt + 1, dtype=np.int64)
    # Bicluster sufficient stats — last axis is unused, we just stack scalars
    N_kpkt = np.zeros((Kp + 1, Kt + 1), dtype=np.int64)
    S1_kpkt = np.zeros((Kp + 1, Kt + 1), dtype=np.float64)
    S2_kpkt = np.zeros((Kp + 1, Kt + 1), dtype=np.float64)
    # Per-patient sums grouped by current row-cluster of each gene
    S1_pkt = np.zeros((Np, Kt + 1), dtype=np.float64)
    S2_pkt = np.zeros((Np, Kt + 1), dtype=np.float64)
    # Per-gene sums grouped by current column-cluster of each patient
    S1_tkp = np.zeros((Nt, Kp + 1), dtype=np.float64)
    S2_tkp = np.zeros((Nt, Kp + 1), dtype=np.float64)

    nvsINKp = np.zeros((Kp + 1, Nv), dtype=np.int64)
    row_weights = np.full(Nt, float(magnitude), dtype=np.float64)

    for p in range(Np):
        npINkp[kp[p]] += 1
        nvsINKp[kp[p], int(labels[p]) - 1] += 1
    for t in range(Nt):
        ntINkt[kt[t]] += 1

    # Phase 0: accumulate Gaussian sufficient statistics (N, Σx, Σx²) per bicluster
    # and per row/column marginal that the Gibbs sweeps later maintain incrementally.
    for t in range(Nt):
        ktt = kt[t]
        for p in range(Np):
            kpp = kp[p]
            v = float(data[t, p])
            v2 = v * v
            N_kpkt[kpp, ktt] += 1
            S1_kpkt[kpp, ktt] += v
            S2_kpkt[kpp, ktt] += v2
            S1_pkt[p, ktt] += v
            S2_pkt[p, ktt] += v2
            S1_tkp[t, kpp] += v
            S2_tkp[t, kpp] += v2

    return (kp, kt, npINkp, ntINkt,
            N_kpkt, S1_kpkt, S2_kpkt,
            S1_pkt, S2_pkt,
            S1_tkp, S2_tkp,
            nvsINKp, row_weights, Nv)


# ── Phase I sweep (no weight learning) ──────────────────────────────────────

@njit(cache=True)
# §2.3.2 Phase I: one full Gibbs sweep over all cluster labels; gene weights FIXED.
def _phase_1_sweep(data, labels,
                   kp, kt,
                   npINkp, ntINkt,
                   N_kpkt, S1_kpkt, S2_kpkt,
                   S1_pkt, S2_pkt,
                   S1_tkp, S2_tkp,
                   nvsINKp,
                   row_weights,
                   alpha_l, alpha_p, alpha_t,
                   mu0, kappa0, alpha0, beta0,
                   Nv, log_dbl_max,
                   rand_rows, rand_cols):
    """One Phase-I Gibbs sweep (rows then columns) — Gaussian-NIG emission."""
    Nt = data.shape[0]
    Np = data.shape[1]
    Kp = npINkp.shape[0] - 1
    Kt = ntINkt.shape[0] - 1

    buf = np.empty(max(Kp, Kt) + 1, dtype=np.float64)
    sig_buf = np.empty(max(Kp, Kt) + 1, dtype=np.int64)

    # ── row (gene) sweep: resample each transcript cluster c^t — Eq. 3 (§2.3.2) ──
    #    score per candidate = CRP prior (Eq. 4) × expression fit; rows carry no
    #    phenotype term and are not weighted.
    for t in range(Nt):
        # occupied column clusters
        n_occ_kp = 0
        for k in range(1, Kp + 1):
            if npINkp[k] > 0:
                sig_buf[n_occ_kp] = k
                n_occ_kp += 1

        # take gene t out of its current row-cluster K_old
        K_old = kt[t]
        ntINkt[K_old] -= 1
        for ki in range(n_occ_kp):
            kk = sig_buf[ki]
            N_kpkt[kk, K_old] -= npINkp[kk]
            S1_kpkt[kk, K_old] -= S1_tkp[t, kk]
            S2_kpkt[kk, K_old] -= S2_tkp[t, kk]
        for p in range(Np):
            v = data[t, p]
            S1_pkt[p, K_old] -= v
            S2_pkt[p, K_old] -= v * v

        # build sig.kt = occupied + one empty
        n_occ_kt = 0
        for k in range(1, Kt + 1):
            if ntINkt[k] > 0:
                n_occ_kt += 1
        sig_kt = np.empty(n_occ_kt + 1, dtype=np.int64)
        idx = 0
        empty_kt = 0
        for k in range(1, Kt + 1):
            if ntINkt[k] > 0:
                sig_kt[idx] = k
                idx += 1
            elif empty_kt == 0:
                empty_kt = k
        if empty_kt == 0:
            empty_kt = Kt
        sig_kt[n_occ_kt] = empty_kt

        # log-likelihood per candidate row-cluster
        for j in range(sig_kt.shape[0]):
            ktc = sig_kt[j]
            s = 0.0
            for ki in range(n_occ_kp):
                kpc = sig_buf[ki]
                # Posterior hyperparams of bicluster (kpc, ktc) — *without* gene t
                N_b = N_kpkt[kpc, ktc]
                S1_b = S1_kpkt[kpc, ktc]
                S2_b = S2_kpkt[kpc, ktc]
                mu_n, k_n, a_n, b_n = _nig_posterior(
                    N_b, S1_b, S2_b, mu0, kappa0, alpha0, beta0)
                # Sum log-density over all patients in column-cluster kpc
                for p in range(Np):
                    if kp[p] == kpc:
                        s += _log_t_pdf(data[t, p], mu_n, k_n, a_n, b_n)
            # CRP prior on kt
            if j < n_occ_kt:
                s += math.log(float(ntINkt[ktc]))
            else:
                s += math.log(alpha_t)
            buf[j] = s

        _log_sum_exp_stabilise(buf[:sig_kt.shape[0]], log_dbl_max)
        draw = _sample_categorical(buf[:sig_kt.shape[0]], rand_rows[t])
        K_new = sig_kt[draw]

        # put gene t back into K_new
        kt[t] = K_new
        ntINkt[K_new] += 1
        for ki in range(n_occ_kp):
            kk = sig_buf[ki]
            N_kpkt[kk, K_new] += npINkp[kk]
            S1_kpkt[kk, K_new] += S1_tkp[t, kk]
            S2_kpkt[kk, K_new] += S2_tkp[t, kk]
        for p in range(Np):
            v = data[t, p]
            S1_pkt[p, K_new] += v
            S2_pkt[p, K_new] += v * v

    # ── column (patient) sweep: resample each patient cluster c^p — Eq. 2 (§2.3.2) ──
    #    score per candidate = CRP prior (Eq. 4) × ψ label fit (Eq. 5) × weighted
    #    expression fit.
    for p in range(Np):
        # occupied row clusters
        n_occ_kt = 0
        for k in range(1, Kt + 1):
            if ntINkt[k] > 0:
                n_occ_kt += 1

        # take patient p out of its current column-cluster L_old
        L_old = kp[p]
        lbl = int(labels[p])
        npINkp[L_old] -= 1
        nvsINKp[L_old, lbl - 1] -= 1
        # occupied kt array (used for bicluster suff-stat updates)
        idx = 0
        occ_kt = np.empty(n_occ_kt, dtype=np.int64)
        for k in range(1, Kt + 1):
            if ntINkt[k] > 0:
                occ_kt[idx] = k
                idx += 1
        for ki in range(n_occ_kt):
            kk = occ_kt[ki]
            N_kpkt[L_old, kk] -= ntINkt[kk]
            S1_kpkt[L_old, kk] -= S1_pkt[p, kk]
            S2_kpkt[L_old, kk] -= S2_pkt[p, kk]
        for t in range(Nt):
            v = data[t, p]
            S1_tkp[t, L_old] -= v
            S2_tkp[t, L_old] -= v * v

        # sig.kp = occupied + empty
        n_occ_kp = 0
        for k in range(1, Kp + 1):
            if npINkp[k] > 0:
                n_occ_kp += 1
        sig_kp = np.empty(n_occ_kp + 1, dtype=np.int64)
        idx = 0
        empty_kp = 0
        for k in range(1, Kp + 1):
            if npINkp[k] > 0:
                sig_kp[idx] = k
                idx += 1
            elif empty_kp == 0:
                empty_kp = k
        if empty_kp == 0:
            empty_kp = Kp
        sig_kp[n_occ_kp] = empty_kp

        # candidate-cluster log-likelihood
        for j in range(sig_kp.shape[0]):
            kpc = sig_kp[j]
            s = 0.0
            # expression fit — sum weighted log-density over genes
            for t in range(Nt):
                ktt = kt[t]
                N_b = N_kpkt[kpc, ktt]
                S1_b = S1_kpkt[kpc, ktt]
                S2_b = S2_kpkt[kpc, ktt]
                mu_n, k_n, a_n, b_n = _nig_posterior(
                    N_b, S1_b, S2_b, mu0, kappa0, alpha0, beta0)
                s += row_weights[t] * _log_t_pdf(data[t, p], mu_n, k_n, a_n, b_n)
            # label fit (Psi)
            s += math.log((nvsINKp[kpc, lbl - 1] + alpha_l / Nv)
                          / (npINkp[kpc] + alpha_l))
            # CRP prior on kp
            if j < n_occ_kp:
                s += math.log(float(npINkp[kpc]))
            else:
                s += math.log(alpha_p)
            buf[j] = s

        _log_sum_exp_stabilise(buf[:sig_kp.shape[0]], log_dbl_max)
        draw = _sample_categorical(buf[:sig_kp.shape[0]], rand_cols[p])
        L_new = sig_kp[draw]

        # put patient p back into L_new
        kp[p] = L_new
        npINkp[L_new] += 1
        nvsINKp[L_new, lbl - 1] += 1
        for ki in range(n_occ_kt):
            kk = occ_kt[ki]
            N_kpkt[L_new, kk] += ntINkt[kk]
            S1_kpkt[L_new, kk] += S1_pkt[p, kk]
            S2_kpkt[L_new, kk] += S2_pkt[p, kk]
        for t in range(Nt):
            v = data[t, p]
            S1_tkp[t, L_new] += v
            S2_tkp[t, L_new] += v * v


# ── Phase II sweep (with gradient-descent weight updates) ───────────────────

@njit(cache=True)
# §2.3.3 Phase II: Gibbs sweep + gradient-descent learning of gene weights.
def _phase_2_sweep(data, labels,
                   kp, kt,
                   npINkp, ntINkt,
                   N_kpkt, S1_kpkt, S2_kpkt,
                   S1_pkt, S2_pkt,
                   S1_tkp, S2_tkp,
                   nvsINKp,
                   row_weights,
                   magnitude,
                   alpha_l, alpha_p, alpha_t,
                   mu0, kappa0, alpha0, beta0,
                   Nv, log_dbl_max,
                   rand_rows, rand_cols):
    """One Phase-II sweep: row Gibbs + column Gibbs with weight learning."""
    Nt = data.shape[0]
    Np = data.shape[1]
    Kp = npINkp.shape[0] - 1
    Kt = ntINkt.shape[0] - 1

    buf = np.empty(max(Kp, Kt) + 1, dtype=np.float64)
    sig_buf = np.empty(max(Kp, Kt) + 1, dtype=np.int64)

    # ── row sweep: resample c^t exactly as in Phase I — Eq. 3 (weights unused here) ──
    for t in range(Nt):
        n_occ_kp = 0
        for k in range(1, Kp + 1):
            if npINkp[k] > 0:
                sig_buf[n_occ_kp] = k
                n_occ_kp += 1

        K_old = kt[t]
        ntINkt[K_old] -= 1
        for ki in range(n_occ_kp):
            kk = sig_buf[ki]
            N_kpkt[kk, K_old] -= npINkp[kk]
            S1_kpkt[kk, K_old] -= S1_tkp[t, kk]
            S2_kpkt[kk, K_old] -= S2_tkp[t, kk]
        for p in range(Np):
            v = data[t, p]
            S1_pkt[p, K_old] -= v
            S2_pkt[p, K_old] -= v * v

        n_occ_kt = 0
        for k in range(1, Kt + 1):
            if ntINkt[k] > 0:
                n_occ_kt += 1
        sig_kt = np.empty(n_occ_kt + 1, dtype=np.int64)
        idx = 0
        empty_kt = 0
        for k in range(1, Kt + 1):
            if ntINkt[k] > 0:
                sig_kt[idx] = k
                idx += 1
            elif empty_kt == 0:
                empty_kt = k
        if empty_kt == 0:
            empty_kt = Kt
        sig_kt[n_occ_kt] = empty_kt

        for j in range(sig_kt.shape[0]):
            ktc = sig_kt[j]
            s = 0.0
            for ki in range(n_occ_kp):
                kpc = sig_buf[ki]
                N_b = N_kpkt[kpc, ktc]
                S1_b = S1_kpkt[kpc, ktc]
                S2_b = S2_kpkt[kpc, ktc]
                mu_n, k_n, a_n, b_n = _nig_posterior(
                    N_b, S1_b, S2_b, mu0, kappa0, alpha0, beta0)
                for p in range(Np):
                    if kp[p] == kpc:
                        s += _log_t_pdf(data[t, p], mu_n, k_n, a_n, b_n)
            if j < n_occ_kt:
                s += math.log(float(ntINkt[ktc]))
            else:
                s += math.log(alpha_t)
            buf[j] = s

        _log_sum_exp_stabilise(buf[:sig_kt.shape[0]], log_dbl_max)
        draw = _sample_categorical(buf[:sig_kt.shape[0]], rand_rows[t])
        K_new = sig_kt[draw]

        kt[t] = K_new
        ntINkt[K_new] += 1
        for ki in range(n_occ_kp):
            kk = sig_buf[ki]
            N_kpkt[kk, K_new] += npINkp[kk]
            S1_kpkt[kk, K_new] += S1_tkp[t, kk]
            S2_kpkt[kk, K_new] += S2_tkp[t, kk]
        for p in range(Np):
            v = data[t, p]
            S1_pkt[p, K_new] += v
            S2_pkt[p, K_new] += v * v

    # ── column sweep: learn gene weights (Eq. 8) then resample c^p (Eq. 2) per patient ──
    logDens = np.empty((Kp + 1, Nt), dtype=np.float64)
    values = np.empty(Kp + 1, dtype=np.float64)
    psi_lbl = np.empty(Kp + 1, dtype=np.float64)
    pi_arr = np.empty(Kp + 1, dtype=np.float64)
    dA = np.empty(Nt, dtype=np.float64)
    dB = np.empty(Nt, dtype=np.float64)
    temp_weights = np.empty(Nt, dtype=np.float64)

    for p in range(Np):
        L_old = kp[p]
        lbl = int(labels[p])
        npINkp[L_old] -= 1
        nvsINKp[L_old, lbl - 1] -= 1

        n_occ_kt = 0
        for k in range(1, Kt + 1):
            if ntINkt[k] > 0:
                n_occ_kt += 1
        occ_kt = np.empty(n_occ_kt, dtype=np.int64)
        idx = 0
        for k in range(1, Kt + 1):
            if ntINkt[k] > 0:
                occ_kt[idx] = k
                idx += 1
        for ki in range(n_occ_kt):
            kk = occ_kt[ki]
            N_kpkt[L_old, kk] -= ntINkt[kk]
            S1_kpkt[L_old, kk] -= S1_pkt[p, kk]
            S2_kpkt[L_old, kk] -= S2_pkt[p, kk]
        for t in range(Nt):
            v = data[t, p]
            S1_tkp[t, L_old] -= v
            S2_tkp[t, L_old] -= v * v

        # §2.3.3 weight update for patient p, computed with p held OUT of the clusters
        # (take-out above) to avoid over-fitting; objective = squared phenotype-
        # prediction error [1 - p(f_p = x_p)]^2 (Eq. 6-7).
        # ── weight update for this patient ──
        n_occ_kp = 0
        for k in range(1, Kp + 1):
            if npINkp[k] > 0:
                n_occ_kp += 1
        occ_kp = np.empty(n_occ_kp, dtype=np.int64)
        idx = 0
        for k in range(1, Kp + 1):
            if npINkp[k] > 0:
                occ_kp[idx] = k
                idx += 1

        # Per-cluster, per-gene Student-t log-density at data[t, p]
        total_patients = Np
        for ki in range(n_occ_kp):
            kpc = occ_kp[ki]
            pi_arr[ki] = npINkp[kpc] / total_patients
            psi_lbl[ki] = ((nvsINKp[kpc, lbl - 1] + alpha_l / Nv)
                           / (npINkp[kpc] + alpha_l))
            for t in range(Nt):
                ktt = kt[t]
                N_b = N_kpkt[kpc, ktt]
                S1_b = S1_kpkt[kpc, ktt]
                S2_b = S2_kpkt[kpc, ktt]
                mu_n, k_n, a_n, b_n = _nig_posterior(
                    N_b, S1_b, S2_b, mu0, kappa0, alpha0, beta0)
                logDens[ki, t] = _log_t_pdf(data[t, p], mu_n, k_n, a_n, b_n)

        # BOerr (before-update error): predict cluster membership for p,
        # compute label MSE.
        for ki in range(n_occ_kp):
            s = 0.0
            for t in range(Nt):
                s += logDens[ki, t] * row_weights[t]
            values[ki] = s + math.log(pi_arr[ki])
        m = values[0]
        for ki in range(1, n_occ_kp):
            if values[ki] > m:
                m = values[ki]
        shift = log_dbl_max - m - math.log(float(n_occ_kp))
        s_total = 0.0
        for ki in range(n_occ_kp):
            values[ki] = math.exp(values[ki] + shift)
            s_total += values[ki]
        for ki in range(n_occ_kp):
            values[ki] /= s_total

        pred_lbl = 0.0
        for ki in range(n_occ_kp):
            pred_lbl += values[ki] * psi_lbl[ki]
        BOerr = 0.0
        for vv in range(1, Nv + 1):
            tlab = 1.0 if lbl == vv else 0.0
            if vv == lbl:
                pred = pred_lbl
            else:
                pred = 0.0
                for ki in range(n_occ_kp):
                    kpc = occ_kp[ki]
                    psi_v = ((nvsINKp[kpc, vv - 1] + alpha_l / Nv)
                             / (npINkp[kpc] + alpha_l))
                    pred += values[ki] * psi_v
            BOerr += (tlab - pred) * (tlab - pred)
        BOerr /= Nv

        # Gradient of the prediction p(f_p = x_p) w.r.t. each gene weight — Eq. 9-11.
        # Derivative of pred_lbl w.r.t. row_weights[t]
        A = pred_lbl
        B = 1.0
        for t in range(Nt):
            sa = 0.0
            sb = 0.0
            for ki in range(n_occ_kp):
                sa += values[ki] * psi_lbl[ki] * logDens[ki, t]
                sb += values[ki] * logDens[ki, t]
            dA[t] = sa
            dB[t] = sb
        f = A / B
        for t in range(Nt):
            df_t = (dA[t] * B - dB[t] * A) / (B * B)
            # Gradient-descent weight step (learning rate ν = magnitude), clamped ≥0 — Eq. 8.
            w_new = row_weights[t] + magnitude * 2.0 * (1.0 - f) * df_t
            if w_new < 0.0:
                w_new = 0.0
            temp_weights[t] = w_new

        # AOerr with proposed weights
        for ki in range(n_occ_kp):
            s = 0.0
            for t in range(Nt):
                s += logDens[ki, t] * temp_weights[t]
            values[ki] = s + math.log(pi_arr[ki])
        m = values[0]
        for ki in range(1, n_occ_kp):
            if values[ki] > m:
                m = values[ki]
        shift = log_dbl_max - m - math.log(float(n_occ_kp))
        s_total = 0.0
        for ki in range(n_occ_kp):
            values[ki] = math.exp(values[ki] + shift)
            s_total += values[ki]
        for ki in range(n_occ_kp):
            values[ki] /= s_total
        pred_lbl_ao = 0.0
        for ki in range(n_occ_kp):
            pred_lbl_ao += values[ki] * psi_lbl[ki]
        AOerr = 0.0
        for vv in range(1, Nv + 1):
            tlab = 1.0 if lbl == vv else 0.0
            if vv == lbl:
                pred = pred_lbl_ao
            else:
                pred = 0.0
                for ki in range(n_occ_kp):
                    kpc = occ_kp[ki]
                    psi_v = ((nvsINKp[kpc, vv - 1] + alpha_l / Nv)
                             / (npINkp[kpc] + alpha_l))
                    pred += values[ki] * psi_v
            AOerr += (tlab - pred) * (tlab - pred)
        AOerr /= Nv

        # Accept the proposed weights only if they reduce patient p's error (§2.3.3).
        if AOerr < BOerr:
            for t in range(Nt):
                row_weights[t] = temp_weights[t]

        # Gibbs: resample patient p's cluster c^p with the updated weights — Eq. 2.
        # ── Gibbs sample new column-cluster for p ──
        sig_kp = np.empty(n_occ_kp + 1, dtype=np.int64)
        idx = 0
        empty_kp = 0
        for k in range(1, Kp + 1):
            if npINkp[k] > 0:
                sig_kp[idx] = k
                idx += 1
            elif empty_kp == 0:
                empty_kp = k
        if empty_kp == 0:
            empty_kp = Kp
        sig_kp[n_occ_kp] = empty_kp

        for j in range(sig_kp.shape[0]):
            kpc = sig_kp[j]
            s = 0.0
            for t in range(Nt):
                ktt = kt[t]
                N_b = N_kpkt[kpc, ktt]
                S1_b = S1_kpkt[kpc, ktt]
                S2_b = S2_kpkt[kpc, ktt]
                mu_n, k_n, a_n, b_n = _nig_posterior(
                    N_b, S1_b, S2_b, mu0, kappa0, alpha0, beta0)
                s += row_weights[t] * _log_t_pdf(
                    data[t, p], mu_n, k_n, a_n, b_n)
            s += math.log((nvsINKp[kpc, lbl - 1] + alpha_l / Nv)
                          / (npINkp[kpc] + alpha_l))
            if j < n_occ_kp:
                s += math.log(float(npINkp[kpc]))
            else:
                s += math.log(alpha_p)
            buf[j] = s

        _log_sum_exp_stabilise(buf[:sig_kp.shape[0]], log_dbl_max)
        draw = _sample_categorical(buf[:sig_kp.shape[0]], rand_cols[p])
        L_new = sig_kp[draw]

        kp[p] = L_new
        npINkp[L_new] += 1
        nvsINKp[L_new, lbl - 1] += 1
        for ki in range(n_occ_kt):
            kk = occ_kt[ki]
            N_kpkt[L_new, kk] += ntINkt[kk]
            S1_kpkt[L_new, kk] += S1_pkt[p, kk]
            S2_kpkt[L_new, kk] += S2_pkt[p, kk]
        for t in range(Nt):
            v = data[t, p]
            S1_tkp[t, L_new] += v
            S2_tkp[t, L_new] += v * v


# ── finalise → model dict ───────────────────────────────────────────────────

# Finalise: per-bicluster NIG posterior (μ_n,κ_n,α_n,β_n) replaces θ; ψ (Eq. 5), π; pack dict.
def _build_model(kp, kt, npINkp, ntINkt,
                 N_kpkt, S1_kpkt, S2_kpkt,
                 nvsINKp,
                 row_weights,
                 mu0, kappa0, alpha0, beta0,
                 alpha_l, Nv, Np):
    """Pack current state into a model dict.

    Output keys mirror ``substra_py._build_model`` where possible; the
    Bernoulli ``Theta`` is replaced by the four NIG posterior arrays
    plus convenience ``mu_hat`` / ``sigma2_hat`` derived from them.
    """
    occ_kp = np.flatnonzero(npINkp[1:]) + 1
    occ_kt = np.flatnonzero(ntINkt[1:]) + 1
    n_cc = occ_kp.size
    n_rc = occ_kt.size

    kp_remap = np.zeros(npINkp.shape[0], dtype=np.int64)
    for i, k in enumerate(occ_kp, start=1):
        kp_remap[k] = i
    kt_remap = np.zeros(ntINkt.shape[0], dtype=np.int64)
    for i, k in enumerate(occ_kt, start=1):
        kt_remap[k] = i

    column_clusters = kp_remap[kp]
    row_clusters = kt_remap[kt]

    # Per-bicluster NIG posterior parameters, shape (n_cc, n_rc)
    Nb = N_kpkt[np.ix_(occ_kp, occ_kt)].astype(np.float64)
    S1b = S1_kpkt[np.ix_(occ_kp, occ_kt)]
    S2b = S2_kpkt[np.ix_(occ_kp, occ_kt)]

    # Vectorised NIG posterior — same formula as _nig_posterior, broadcast.
    nonempty = Nb > 0
    Nf = np.where(nonempty, Nb, 1.0)  # placeholder for empty cells
    mean = S1b / Nf
    SS = np.maximum(S2b - Nf * mean * mean, 0.0)
    kappa_n = kappa0 + Nb
    mu_n = (kappa0 * mu0 + S1b) / np.where(kappa_n > 0, kappa_n, 1.0)
    alpha_n = alpha0 + 0.5 * Nb
    diff_mu = mean - mu0
    beta_n = beta0 + 0.5 * SS + (kappa0 * Nb) / (2.0 * np.where(kappa_n > 0, kappa_n, 1.0)) * diff_mu * diff_mu

    # For empty cells fall back to prior
    mu_n = np.where(nonempty, mu_n, mu0)
    kappa_n = np.where(nonempty, kappa_n, kappa0)
    alpha_n = np.where(nonempty, alpha_n, alpha0)
    beta_n = np.where(nonempty, beta_n, beta0)

    # Convenience point estimates
    mu_hat = mu_n
    sigma2_hat = beta_n / np.maximum(alpha_n - 1.0, 1e-12)

    # Transpose to (n_rc, n_cc) to match the original ``Theta`` shape
    Mu = mu_n.T.copy()
    Kappa = kappa_n.T.copy()
    Alpha = alpha_n.T.copy()
    Beta = beta_n.T.copy()
    SigmaSq = sigma2_hat.T.copy()
    MuHat = mu_hat.T.copy()

    Psi = ((nvsINKp[occ_kp] + alpha_l / Nv)
           / (npINkp[occ_kp][:, None] + alpha_l))
    Pi = npINkp[occ_kp].astype(np.float64) / Np

    return {
        "column_clusters": column_clusters.astype(np.int64),
        "row_clusters": row_clusters.astype(np.int64),
        # NIG posterior tuple per bicluster, shape (n_rc, n_cc)
        "mu": Mu,
        "kappa": Kappa,
        "alpha": Alpha,
        "beta": Beta,
        # Convenience: posterior mean & variance, shape (n_rc, n_cc)
        "mu_hat": MuHat,
        "sigma2_hat": SigmaSq,
        "Psi": Psi,
        "Pi": Pi,
        "row_weights": row_weights.copy(),
        # Raw sufficient stats per bicluster (n_cc, n_rc)
        "bicluster_N": Nb.astype(np.int64),
        "bicluster_S1": S1b,
        "bicluster_S2": S2b,
        "counts_for_labels": nvsINKp[occ_kp].copy(),
        # NIG hyperparameters used at fit time, for predict() to match
        "_nig_prior": np.array([mu0, kappa0, alpha0, beta0], dtype=np.float64),
    }


# ── public predict ──────────────────────────────────────────────────────────

# Predict step: label posterior p(f=v) by marginalising over patient clusters — Eq. 6.
def predict(model, data):
    """Predict label posteriors for new samples.

    ``data`` is shape ``(n_genes, n_samples)`` of continuous values
    (same scale as the training matrix — caller is responsible for
    z-scoring with the **training** scaler before passing in).
    Returns ``(n_samples, Nv)`` rounded to 6 decimals.
    """
    data = np.asarray(data, dtype=np.float64)

    Mu = np.asarray(model["mu"], dtype=np.float64)         # (n_rc, n_cc)
    Kappa = np.asarray(model["kappa"], dtype=np.float64)
    Alpha = np.asarray(model["alpha"], dtype=np.float64)
    Beta = np.asarray(model["beta"], dtype=np.float64)
    Psi = np.asarray(model["Psi"], dtype=np.float64)       # (n_cc, Nv)
    Pi = np.asarray(model["Pi"], dtype=np.float64)         # (n_cc,)
    rc = np.asarray(model["row_clusters"], dtype=np.int64)
    w = np.asarray(model["row_weights"], dtype=np.float64)

    # Per-gene posterior parameters: pick row-cluster of each gene.
    # rc is 1-indexed; convert to 0-indexed before fancy-indexing.
    rc0 = rc - 1
    mu_g = Mu[rc0, :]            # (Nt, n_cc)
    kappa_g = Kappa[rc0, :]
    alpha_g = Alpha[rc0, :]
    beta_g = Beta[rc0, :]

    Nt = data.shape[0]
    Ns = data.shape[1]
    Kp = Pi.shape[0]
    Nv = Psi.shape[1]

    tau_g = beta_g * (kappa_g + 1.0) / (alpha_g * kappa_g)            # (Nt, Kp)
    log_const = (gammaln(alpha_g + 0.5) - gammaln(alpha_g)
                 - 0.5 * np.log(2.0 * alpha_g * tau_g * np.pi))         # (Nt, Kp)
    df_factor = -(alpha_g + 0.5)                                       # (Nt, Kp)

    log_pi = np.log(Pi)
    log_dbl = _LOG_DBL_MAX
    log_Kp = math.log(Kp) if Kp > 0 else 0.0

    probs = np.empty((Ns, Nv), dtype=np.float64)
    for s in range(Ns):
        x_s = data[:, s][:, None]                                       # (Nt, 1)
        diff = x_s - mu_g                                               # (Nt, Kp)
        log_pdf = log_const + df_factor * np.log1p(
            (diff * diff) / (2.0 * alpha_g * tau_g))                    # (Nt, Kp)
        weighted = (log_pdf * w[:, None]).sum(axis=0) + log_pi          # (Kp,)
        weighted = weighted + log_dbl - weighted.max() - log_Kp
        vals = np.exp(weighted)
        q = vals / vals.sum()
        probs[s] = q @ Psi

    return np.round(probs, 6)


# ── public train ────────────────────────────────────────────────────────────

# Orchestration: Phase 0 init → Phase I (until Rand>0.95) → Phase II (keep best-AUC model).
def train(data, labels,
          magnitude=1.0,
          phase_1_ite=100, phase_2_ite=50,
          alpha_l=1e-100, alpha_p=1.0, alpha_t=1.0,
          mu0=0.0, kappa0=1.0, alpha0=2.0, beta0=1.0,
          verbose=False,
          rng: Optional[np.random.Generator] = None,
          auc_on_train=True):
    """Fit a Gaussian SUBSTRA model to continuous data with phenotype labels.

    Parameters
    ----------
    data : array_like, shape (n_genes, n_samples)
        Continuous expression values (e.g. z-scored logCPM). Will be
        cast to float64. **No** binarisation or shift.
    labels : array_like, shape (n_samples,)
        Integer phenotype labels in any contiguous integer set;
        internally shifted so labels start at 1.
    magnitude : float
        Phase-II step size / initial gene weight. Tune via CV.
    phase_1_ite, phase_2_ite : int
        Max sweeps in each phase.
    alpha_l : float
        Dirichlet concentration on the phenotype side.
    alpha_p, alpha_t : float
        CRP concentrations for column / row clusters respectively.
    mu0, kappa0, alpha0, beta0 : float
        Normal-Inverse-Gamma prior hyperparameters: prior mean of the
        bicluster means, its pseudo-observation count, and the shape and
        scale of the variance prior. Defaults assume input standardised per
        feature (centred at 0, unit variance).
    rng : np.random.Generator, optional
    auc_on_train : bool

    Returns
    -------
    model : dict
        Keys ``column_clusters``, ``row_clusters``, ``mu``, ``kappa``,
        ``alpha``, ``beta`` (all shape ``(n_rc, n_cc)``), ``mu_hat``,
        ``sigma2_hat``, ``Pi``, ``Psi``, ``row_weights``,
        ``bicluster_N``, ``bicluster_S1``, ``bicluster_S2``,
        ``counts_for_labels``, ``_nig_prior``, ``train_auc``.
    """
    data = np.asarray(data, dtype=np.float64)
    labels = np.asarray(labels)
    labels = labels + (1 - int(labels.min()))     # → {1, …, Nv}
    labels = labels.astype(np.int64)

    if rng is None:
        rng = np.random.default_rng()

    (kp, kt, npINkp, ntINkt,
     N_kpkt, S1_kpkt, S2_kpkt,
     S1_pkt, S2_pkt,
     S1_tkp, S2_tkp,
     nvsINKp, row_weights, Nv) = _initialise(data, labels, magnitude, rng)
    Nt, Np = data.shape

    # ── Phase I ─────────────────────────────────────────────────────────────
    for ite in range(phase_1_ite):
        prev_kp = kp.copy()
        prev_kt = kt.copy()
        rand_rows = rng.random(Nt)
        rand_cols = rng.random(Np)
        _phase_1_sweep(data, labels,
                       kp, kt,
                       npINkp, ntINkt,
                       N_kpkt, S1_kpkt, S2_kpkt,
                       S1_pkt, S2_pkt,
                       S1_tkp, S2_tkp,
                       nvsINKp,
                       row_weights,
                       float(alpha_l), float(alpha_p), float(alpha_t),
                       float(mu0), float(kappa0), float(alpha0), float(beta0),
                       Nv, _LOG_DBL_MAX,
                       rand_rows, rand_cols)

        rkp = rand_score(kp, prev_kp)
        rkt = rand_score(kt, prev_kt)
        if verbose:
            print(f"[substra_g] Phase I ite {ite+1}: "
                  f"rand(kp)={rkp:.3f} rand(kt)={rkt:.3f} "
                  f"n_cc={(npINkp > 0).sum()} n_rc={(ntINkt > 0).sum()}")
        # §2.3.2 convergence: stop Phase I once consecutive clusterings agree
        # (Rand index > 0.95 for both patients and transcripts), then enter Phase II.
        if rkp > 0.95 and rkt > 0.95:
            if verbose:
                print("[substra_g] Phase I converged, entering Phase II.")
            break

    # ── Phase II ────────────────────────────────────────────────────────────
    best_model = _build_model(kp, kt, npINkp, ntINkt,
                              N_kpkt, S1_kpkt, S2_kpkt, nvsINKp,
                              row_weights,
                              mu0, kappa0, alpha0, beta0,
                              alpha_l, Nv, Np)
    best_auc = -math.inf
    best_err = math.inf
    if auc_on_train:
        preds0 = predict(best_model, data)
        try:
            best_auc = _mean_auc(labels, preds0, Nv)
            best_err = _mean_sq_err(labels, preds0, Nv)
        except ValueError:
            best_auc = 0.0
            best_err = 1.0

    for ite in range(phase_2_ite):
        rand_rows = rng.random(Nt)
        rand_cols = rng.random(Np)
        _phase_2_sweep(data, labels,
                       kp, kt,
                       npINkp, ntINkt,
                       N_kpkt, S1_kpkt, S2_kpkt,
                       S1_pkt, S2_pkt,
                       S1_tkp, S2_tkp,
                       nvsINKp,
                       row_weights,
                       float(magnitude),
                       float(alpha_l), float(alpha_p), float(alpha_t),
                       float(mu0), float(kappa0), float(alpha0), float(beta0),
                       Nv, _LOG_DBL_MAX,
                       rand_rows, rand_cols)

        model = _build_model(kp, kt, npINkp, ntINkt,
                             N_kpkt, S1_kpkt, S2_kpkt, nvsINKp,
                             row_weights,
                             mu0, kappa0, alpha0, beta0,
                             alpha_l, Nv, Np)
        if auc_on_train:
            preds = predict(model, data)
            try:
                auc = _mean_auc(labels, preds, Nv)
                err = _mean_sq_err(labels, preds, Nv)
            except ValueError:
                auc, err = 0.0, 1.0
            if verbose:
                print(f"[substra_g] Phase II ite {ite+1}: "
                      f"AUC={auc:.3f} MSE={err:.3f} "
                      f"n_cc={model['Pi'].shape[0]} "
                      f"w∈[{row_weights.min():.3g},{row_weights.max():.3g}]")
            # Model selection: keep the sweep with best training AUC, MSE as tie-break (§3.1).
            if auc > best_auc or (auc == best_auc and err <= best_err):
                best_model = model
                best_auc = auc
                best_err = err

    if not auc_on_train:
        best_model = _build_model(kp, kt, npINkp, ntINkt,
                                  N_kpkt, S1_kpkt, S2_kpkt, nvsINKp,
                                  row_weights,
                                  mu0, kappa0, alpha0, beta0,
                                  alpha_l, Nv, Np)

    best_model["train_auc"] = best_auc if auc_on_train else float("nan")
    return best_model


def _mean_auc(labels, preds, Nv):
    total = 0.0
    used = 0
    for v in range(1, Nv + 1):
        t = (labels == v).astype(np.int64)
        if t.sum() == 0 or t.sum() == t.size:
            continue
        total += roc_auc_score(t, preds[:, v - 1])
        used += 1
    return total / max(used, 1)


def _mean_sq_err(labels, preds, Nv):
    total = 0.0
    for v in range(1, Nv + 1):
        t = (labels == v).astype(np.float64)
        total += np.mean((t - preds[:, v - 1]) ** 2)
    return total / Nv


# ── dataset split (mirrors substra_py.split_dataset) ────────────────────────

# Stratified CV fold split used by tuning (mirrors SUBSTRA.split_dataset).
def split_dataset(data, labels, nfolds, rng=None):
    """Stratified fold split — same as substra_py.split_dataset."""
    if rng is None:
        rng = np.random.default_rng()
    data = np.asarray(data)
    labels = np.asarray(labels)
    data_parts = [None] * nfolds
    label_parts = [None] * nfolds

    for v in np.unique(labels):
        cases = np.where(labels == v)[0]
        stops = np.round(np.arange(nfolds + 1) * len(cases) / nfolds).astype(int)
        for i in range(nfolds):
            idx = cases[stops[i]:stops[i + 1]]
            if data_parts[i] is None:
                data_parts[i] = data[:, idx]
                label_parts[i] = labels[idx]
            else:
                data_parts[i] = np.concatenate([data[:, idx], data_parts[i]],
                                               axis=1)
                label_parts[i] = np.concatenate([labels[idx], label_parts[i]])

    return data_parts, label_parts
