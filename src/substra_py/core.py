"""SUBSTRA core: Gibbs sampler, feature-weight updates and prediction.

Variable names mirror the original R implementation (``kp``, ``kt``,
``npINkp``, ``nesINkpkt`` …) so that the update equations can be compared
line by line with the published method.

Indexing convention
-------------------
R is 1-indexed, Python is 0-indexed. Inside this module cluster IDs live in
``{1, …, Kmax}`` so the port can use the R equations verbatim; slot 0 of the
count arrays is unused. The model dict returned at the end re-indexes to
``{1, …, n_occupied}`` matching R's ``match(kp, occupied.kp)`` / ``match(kt,
occupied.kt)``.
"""

from __future__ import annotations

import math
import sys
from typing import Optional

import numpy as np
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
    """Draw an index in ``[0, len(weights))`` with probability ``weights/sum``.

    ``weights`` need not be normalised; ``rand_u`` is a U(0, 1) draw.
    """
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
    """Apply R's stabilisation: ``logs += log(DBLMAX) - max(logs) - log(n)``.

    After exp() the values fit in double precision without under/overflow.
    """
    m = logs[0]
    for i in range(1, logs.shape[0]):
        if logs[i] > m:
            m = logs[i]
    shift = log_dbl_max - m - math.log(logs.shape[0])
    for i in range(logs.shape[0]):
        logs[i] = math.exp(logs[i] + shift)


# ── Phase-0 counts initialisation ────────────────────────────────────────────

# §2.3.1 Phase 0 (Initialization): random clusters + initial sufficient statistics.
def _initialise(data, labels, magnitude, rng):
    """Random seed of kp, kt and full count-array initialisation.

    Matches R SUBSTRA.R lines 93-130. Cluster IDs start at 1; slot 0 in the
    count arrays is unused so the maths can be read straight from the paper.
    """
    Nt, Np = data.shape
    Nv = int(labels.max())  # labels are in {1..Nv}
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
    nesINkpkt = np.zeros((Kp + 1, Kt + 1, 2), dtype=np.int64)
    neINpFORkt = np.zeros((Np, Kt + 1, 2), dtype=np.int64)
    neINtFORkp = np.zeros((Nt, Kp + 1, 2), dtype=np.int64)
    nvsINKp = np.zeros((Kp + 1, Nv), dtype=np.int64)
    row_weights = np.full(Nt, float(magnitude), dtype=np.float64)

    for p in range(Np):
        npINkp[kp[p]] += 1
        nvsINKp[kp[p], int(labels[p]) - 1] += 1
    for t in range(Nt):
        ntINkt[kt[t]] += 1

    # Phase 0: tally per-bicluster 0/1 count buckets and the row/column marginals
    # that the Gibbs sweeps later maintain incrementally (Bernoulli sufficient stats).
    for t in range(Nt):
        ktt = kt[t]
        for p in range(Np):
            kpp = kp[p]
            v = data[t, p]
            if v == 1:
                nesINkpkt[kpp, ktt, 0] += 1
                neINpFORkt[p, ktt, 0] += 1
                neINtFORkp[t, kpp, 0] += 1
            else:  # == 2
                nesINkpkt[kpp, ktt, 1] += 1
                neINpFORkt[p, ktt, 1] += 1
                neINtFORkp[t, kpp, 1] += 1

    return (kp, kt, npINkp, ntINkt, nesINkpkt,
            neINpFORkt, neINtFORkp, nvsINKp, row_weights, Nv)


def _occupied_and_empty(sizes):
    """Return ``(occupied, empty)`` — active cluster IDs and one free slot.

    ``sizes`` is 1-indexed (slot 0 unused). Empty is the minimum zero-count
    slot ``>= 1`` or ``0`` if none.
    """
    occ = np.flatnonzero(sizes[1:]) + 1  # indices with count > 0
    empties = np.flatnonzero(sizes[1:] == 0) + 1
    empty = int(empties[0]) if empties.size else 0
    return occ.astype(np.int64), empty


# ── Phase I sweep (no weight learning) ──────────────────────────────────────

@njit(cache=True)
# §2.3.2 Phase I: one full Gibbs sweep over all cluster labels; gene weights FIXED.
def _phase_1_sweep(data, labels,
                   kp, kt,
                   npINkp, ntINkt,
                   nesINkpkt, neINpFORkt, neINtFORkp,
                   nvsINKp,
                   row_weights,
                   alpha_l, alpha_p, alpha_t, alpha_e,
                   Nv, log_dbl_max,
                   rand_rows, rand_cols):
    """One full Phase-I Gibbs sweep (rows then columns), in place.

    ``rand_rows[t]`` / ``rand_cols[p]`` are pre-generated U(0,1) draws used as
    the seed for categorical sampling — this lets the caller own the RNG.
    """
    Nt = data.shape[0]
    Np = data.shape[1]
    Kp = npINkp.shape[0] - 1
    Kt = ntINkt.shape[0] - 1

    # Buffer sized to maximum possible candidates.
    buf = np.empty(max(Kp, Kt) + 1, dtype=np.float64)
    sig_buf = np.empty(max(Kp, Kt) + 1, dtype=np.int64)

    # ── row (gene) sweep: resample each transcript cluster c^t — Eq. 3 (§2.3.2) ──
    #    score per candidate = CRP prior (Eq. 4) × expression fit; rows carry no
    #    phenotype term and are not weighted.
    for t in range(Nt):
        # occupied column clusters (built fresh each step — cheap for small K)
        n_occ_kp = 0
        for k in range(1, Kp + 1):
            if npINkp[k] > 0:
                sig_buf[n_occ_kp] = k
                n_occ_kp += 1

        # take out
        tempkt = kt[t]
        ntINkt[tempkt] -= 1
        for ki in range(n_occ_kp):
            kk = sig_buf[ki]
            nesINkpkt[kk, tempkt, 0] -= neINtFORkp[t, kk, 0]
            nesINkpkt[kk, tempkt, 1] -= neINtFORkp[t, kk, 1]
        for p in range(Np):
            v = data[t, p]
            if v == 1:
                neINpFORkt[p, tempkt, 0] -= 1
            else:
                neINpFORkt[p, tempkt, 1] -= 1

        # build sig.kt = occupied row clusters (after take-out) + one empty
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
            empty_kt = Kt  # should not happen with Kt=Nt but keep safe
        sig_kt[n_occ_kt] = empty_kt

        # t.prob[kt_candidate] = sum_kp (n^(1)*log(1-Theta) + n^(2)*log(Theta))
        # + log prior on kt
        for j in range(sig_kt.shape[0]):
            ktc = sig_kt[j]
            s = 0.0
            for ki in range(n_occ_kp):
                kpc = sig_buf[ki]
                n1 = nesINkpkt[kpc, ktc, 0]
                n2 = nesINkpkt[kpc, ktc, 1]
                theta = (n2 + alpha_e * 0.5) / (n1 + n2 + alpha_e)
                # log(1-theta) weighted by neINtFORkp[t, kpc, 0];
                # log(theta)   weighted by neINtFORkp[t, kpc, 1].
                s += neINtFORkp[t, kpc, 0] * math.log(1.0 - theta)
                s += neINtFORkp[t, kpc, 1] * math.log(theta)
            if j < n_occ_kt:
                s += math.log(float(ntINkt[ktc]))
            else:
                s += math.log(alpha_t)
            buf[j] = s

        _log_sum_exp_stabilise(buf[:sig_kt.shape[0]], log_dbl_max)
        draw = _sample_categorical(buf[:sig_kt.shape[0]], rand_rows[t])
        tempkt = sig_kt[draw]

        # put back
        kt[t] = tempkt
        ntINkt[tempkt] += 1
        for ki in range(n_occ_kp):
            kk = sig_buf[ki]
            nesINkpkt[kk, tempkt, 0] += neINtFORkp[t, kk, 0]
            nesINkpkt[kk, tempkt, 1] += neINtFORkp[t, kk, 1]
        for p in range(Np):
            v = data[t, p]
            if v == 1:
                neINpFORkt[p, tempkt, 0] += 1
            else:
                neINpFORkt[p, tempkt, 1] += 1

    # ── column (patient) sweep: resample each patient cluster c^p — Eq. 2 (§2.3.2) ──
    #    score per candidate = CRP prior (Eq. 4) × ψ label fit (Eq. 5) × weighted
    #    expression fit.
    for p in range(Np):
        # occupied row clusters
        n_occ_kt = 0
        for k in range(1, Kt + 1):
            if ntINkt[k] > 0:
                n_occ_kt += 1

        # take out
        tempkp = kp[p]
        lbl = int(labels[p])
        npINkp[tempkp] -= 1
        nvsINKp[tempkp, lbl - 1] -= 1
        # occupied kt array
        idx = 0
        occ_kt = np.empty(n_occ_kt, dtype=np.int64)
        for k in range(1, Kt + 1):
            if ntINkt[k] > 0:
                occ_kt[idx] = k
                idx += 1
        for ki in range(n_occ_kt):
            kk = occ_kt[ki]
            nesINkpkt[tempkp, kk, 0] -= neINpFORkt[p, kk, 0]
            nesINkpkt[tempkp, kk, 1] -= neINpFORkt[p, kk, 1]
        for t in range(Nt):
            v = data[t, p]
            if v == 1:
                neINtFORkp[t, tempkp, 0] -= 1
            else:
                neINtFORkp[t, tempkp, 1] -= 1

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

        # per-candidate column cluster probability
        for j in range(sig_kp.shape[0]):
            kpc = sig_kp[j]
            s = 0.0
            # expression fit
            for t in range(Nt):
                ktt = kt[t]
                n1 = nesINkpkt[kpc, ktt, 0]
                n2 = nesINkpkt[kpc, ktt, 1]
                theta = (n2 + alpha_e * 0.5) / (n1 + n2 + alpha_e)
                reverse = 2 - data[t, p]  # {1,0} for data ∈ {1,2}
                term = abs(reverse - theta)
                if term <= 0.0:
                    term = 1e-300
                s += row_weights[t] * math.log(term)
            # label fit (Psi)
            s += math.log((nvsINKp[kpc, lbl - 1] + alpha_l / Nv)
                          / (npINkp[kpc] + alpha_l))
            # CRP prior
            if j < n_occ_kp:
                s += math.log(float(npINkp[kpc]))
            else:
                s += math.log(alpha_p)
            buf[j] = s

        _log_sum_exp_stabilise(buf[:sig_kp.shape[0]], log_dbl_max)
        draw = _sample_categorical(buf[:sig_kp.shape[0]], rand_cols[p])
        tempkp = sig_kp[draw]

        # put back
        kp[p] = tempkp
        npINkp[tempkp] += 1
        nvsINKp[tempkp, lbl - 1] += 1
        for ki in range(n_occ_kt):
            kk = occ_kt[ki]
            nesINkpkt[tempkp, kk, 0] += neINpFORkt[p, kk, 0]
            nesINkpkt[tempkp, kk, 1] += neINpFORkt[p, kk, 1]
        for t in range(Nt):
            v = data[t, p]
            if v == 1:
                neINtFORkp[t, tempkp, 0] += 1
            else:
                neINtFORkp[t, tempkp, 1] += 1


# ── Phase II sweep (with gradient-descent weight updates) ───────────────────

@njit(cache=True)
# §2.3.3 Phase II: Gibbs sweep + gradient-descent learning of gene weights.
def _phase_2_sweep(data, labels,
                   kp, kt,
                   npINkp, ntINkt,
                   nesINkpkt, neINpFORkt, neINtFORkp,
                   nvsINKp,
                   row_weights,
                   magnitude,
                   alpha_l, alpha_p, alpha_t, alpha_e,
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

        tempkt = kt[t]
        ntINkt[tempkt] -= 1
        for ki in range(n_occ_kp):
            kk = sig_buf[ki]
            nesINkpkt[kk, tempkt, 0] -= neINtFORkp[t, kk, 0]
            nesINkpkt[kk, tempkt, 1] -= neINtFORkp[t, kk, 1]
        for p in range(Np):
            v = data[t, p]
            if v == 1:
                neINpFORkt[p, tempkt, 0] -= 1
            else:
                neINpFORkt[p, tempkt, 1] -= 1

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
                n1 = nesINkpkt[kpc, ktc, 0]
                n2 = nesINkpkt[kpc, ktc, 1]
                theta = (n2 + alpha_e * 0.5) / (n1 + n2 + alpha_e)
                s += neINtFORkp[t, kpc, 0] * math.log(1.0 - theta)
                s += neINtFORkp[t, kpc, 1] * math.log(theta)
            if j < n_occ_kt:
                s += math.log(float(ntINkt[ktc]))
            else:
                s += math.log(alpha_t)
            buf[j] = s

        _log_sum_exp_stabilise(buf[:sig_kt.shape[0]], log_dbl_max)
        draw = _sample_categorical(buf[:sig_kt.shape[0]], rand_rows[t])
        tempkt = sig_kt[draw]

        kt[t] = tempkt
        ntINkt[tempkt] += 1
        for ki in range(n_occ_kp):
            kk = sig_buf[ki]
            nesINkpkt[kk, tempkt, 0] += neINtFORkp[t, kk, 0]
            nesINkpkt[kk, tempkt, 1] += neINtFORkp[t, kk, 1]
        for p in range(Np):
            v = data[t, p]
            if v == 1:
                neINpFORkt[p, tempkt, 0] += 1
            else:
                neINpFORkt[p, tempkt, 1] += 1

    # ── column sweep: learn gene weights (Eq. 8) then resample c^p (Eq. 2) per patient ──
    logTheta = np.empty((Kp + 1, Nt), dtype=np.float64)
    values = np.empty(Kp + 1, dtype=np.float64)
    psi_lbl = np.empty(Kp + 1, dtype=np.float64)
    pi_arr = np.empty(Kp + 1, dtype=np.float64)
    dA = np.empty(Nt, dtype=np.float64)
    dB = np.empty(Nt, dtype=np.float64)
    temp_weights = np.empty(Nt, dtype=np.float64)

    for p in range(Np):
        tempkp = kp[p]
        lbl = int(labels[p])
        npINkp[tempkp] -= 1
        nvsINKp[tempkp, lbl - 1] -= 1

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
            nesINkpkt[tempkp, kk, 0] -= neINpFORkt[p, kk, 0]
            nesINkpkt[tempkp, kk, 1] -= neINpFORkt[p, kk, 1]
        for t in range(Nt):
            v = data[t, p]
            if v == 1:
                neINtFORkp[t, tempkp, 0] -= 1
            else:
                neINtFORkp[t, tempkp, 1] -= 1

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

        # Per-cluster, per-gene log|reverse - Theta|
        N_total = Np - 1 if (Np - 1) > 0 else 1  # matches R's Pi = npINkp / Np (uses full Np)
        total_patients = Np
        for ki in range(n_occ_kp):
            kpc = occ_kp[ki]
            pi_arr[ki] = npINkp[kpc] / total_patients
            psi_lbl[ki] = ((nvsINKp[kpc, lbl - 1] + alpha_l / Nv)
                           / (npINkp[kpc] + alpha_l))
            for t in range(Nt):
                ktt = kt[t]
                n1 = nesINkpkt[kpc, ktt, 0]
                n2 = nesINkpkt[kpc, ktt, 1]
                theta = (n2 + alpha_e * 0.5) / (n1 + n2 + alpha_e)
                reverse = 2 - data[t, p]
                term = abs(reverse - theta)
                if term <= 0.0:
                    term = 1e-300
                logTheta[ki, t] = math.log(term)

        # BOerr (before-update error) via predict-on-single-sample
        for ki in range(n_occ_kp):
            s = 0.0
            for t in range(Nt):
                s += logTheta[ki, t] * row_weights[t]
            values[ki] = s + math.log(pi_arr[ki])
        # log-sum-exp normalise into values[:n_occ_kp]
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
        # BOerr = sum over v of (tlab(v) - predicted(v))^2 / Nv; only two terms
        # but the R code accumulates for ALL Nv labels, so we do the same.
        pred_lbl = 0.0
        for ki in range(n_occ_kp):
            pred_lbl += values[ki] * psi_lbl[ki]
        # For other v in 1..Nv we need Psi[kpc, v-1]; compute on the fly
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
        # Derivative
        A = pred_lbl
        B = 1.0
        for t in range(Nt):
            sa = 0.0
            sb = 0.0
            for ki in range(n_occ_kp):
                sa += values[ki] * psi_lbl[ki] * logTheta[ki, t]
                sb += values[ki] * logTheta[ki, t]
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

        # Re-compute AOerr with temp_weights
        for ki in range(n_occ_kp):
            s = 0.0
            for t in range(Nt):
                s += logTheta[ki, t] * temp_weights[t]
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
        # ── Gibbs: sample new kp for patient p ──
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
                n1 = nesINkpkt[kpc, ktt, 0]
                n2 = nesINkpkt[kpc, ktt, 1]
                theta = (n2 + alpha_e * 0.5) / (n1 + n2 + alpha_e)
                reverse = 2 - data[t, p]
                term = abs(reverse - theta)
                if term <= 0.0:
                    term = 1e-300
                s += row_weights[t] * math.log(term)
            s += math.log((nvsINKp[kpc, lbl - 1] + alpha_l / Nv)
                          / (npINkp[kpc] + alpha_l))
            if j < n_occ_kp:
                s += math.log(float(npINkp[kpc]))
            else:
                s += math.log(alpha_p)
            buf[j] = s

        _log_sum_exp_stabilise(buf[:sig_kp.shape[0]], log_dbl_max)
        draw = _sample_categorical(buf[:sig_kp.shape[0]], rand_cols[p])
        tempkp = sig_kp[draw]

        kp[p] = tempkp
        npINkp[tempkp] += 1
        nvsINKp[tempkp, lbl - 1] += 1
        for ki in range(n_occ_kt):
            kk = occ_kt[ki]
            nesINkpkt[tempkp, kk, 0] += neINpFORkt[p, kk, 0]
            nesINkpkt[tempkp, kk, 1] += neINpFORkt[p, kk, 1]
        for t in range(Nt):
            v = data[t, p]
            if v == 1:
                neINtFORkp[t, tempkp, 0] += 1
            else:
                neINtFORkp[t, tempkp, 1] += 1


# ── finalise → model dict ───────────────────────────────────────────────────

# Finalise: posterior-mean parameter estimates θ (Eq. 5), ψ (Eq. 5), π; pack model dict.
def _build_model(kp, kt, npINkp, ntINkt, nesINkpkt,
                 neINtFORkp, neINpFORkt, nvsINKp,
                 row_weights, alpha_e, alpha_l, Nv, Np):
    """Pack the current state into the dict shape the R reference returns.

    Matches SUBSTRA.R lines 282-287 / 504-510:
    * ``column_clusters`` / ``row_clusters`` reindexed to ``{1..n_occupied}``
    * ``Theta`` shaped ``(n_rc, n_cc)`` — the R code transposes at output time
    * ``Pi``, ``Psi`` from posterior means on the current counts.
    """
    occ_kp = np.flatnonzero(npINkp[1:]) + 1
    occ_kt = np.flatnonzero(ntINkt[1:]) + 1
    n_cc = occ_kp.size
    n_rc = occ_kt.size

    # reindex kp/kt into 1..n_cc / 1..n_rc (like R's match)
    kp_remap = np.zeros(npINkp.shape[0], dtype=np.int64)
    for i, k in enumerate(occ_kp, start=1):
        kp_remap[k] = i
    kt_remap = np.zeros(ntINkt.shape[0], dtype=np.int64)
    for i, k in enumerate(occ_kt, start=1):
        kt_remap[k] = i

    column_clusters = kp_remap[kp]
    row_clusters = kt_remap[kt]

    n1 = nesINkpkt[np.ix_(occ_kp, occ_kt, [0])].reshape(n_cc, n_rc)
    n2 = nesINkpkt[np.ix_(occ_kp, occ_kt, [1])].reshape(n_cc, n_rc)
    Theta_kp_kt = (n2 + alpha_e * 0.5) / (n1 + n2 + alpha_e)      # (n_cc, n_rc)
    Theta = Theta_kp_kt.T.copy()                                  # (n_rc, n_cc)

    Psi = ((nvsINKp[occ_kp] + alpha_l / Nv)
           / (npINkp[occ_kp][:, None] + alpha_l))                 # (n_cc, Nv)
    Pi = npINkp[occ_kp].astype(np.float64) / Np

    return {
        "column_clusters": column_clusters.astype(np.int64),
        "row_clusters": row_clusters.astype(np.int64),
        "Theta": Theta,
        "Psi": Psi,
        "Pi": Pi,
        "row_weights": row_weights.copy(),
        "bicluster_counts": np.stack([n1, n2], axis=-1),
        "counts_for_rows": neINtFORkp[:, occ_kp, :].copy(),
        "counts_for_columns": neINpFORkt[:, occ_kt, :].copy(),
        "counts_for_labels": nvsINKp[occ_kp].copy(),
    }


# ── public predict ──────────────────────────────────────────────────────────

# Predict step: label posterior p(f=v) by marginalising over patient clusters — Eq. 6.
def predict(model, data):
    """Predict phenotype probabilities for new samples.

    ``data`` is ``(n_genes, n_samples)`` in ``{0, 1}``, with the same features
    as the training matrix. Returns an ``(n_samples, Nv)`` probability matrix,
    rounded to 6 decimals.
    """
    data = np.asarray(data)
    data = data + (1 - data.min())  # shift to {1,2} just like the R entry point

    Theta = np.asarray(model["Theta"], dtype=np.float64)   # (n_rc, n_cc)
    Psi = np.asarray(model["Psi"], dtype=np.float64)       # (n_cc, Nv)
    Pi = np.asarray(model["Pi"], dtype=np.float64)         # (n_cc,)
    rc = np.asarray(model["row_clusters"], dtype=np.int64) # 1-indexed
    w = np.asarray(model["row_weights"], dtype=np.float64) # (Nt,)

    Nt = data.shape[0]
    Ns = data.shape[1]
    Kp = Pi.shape[0]
    Nv = Psi.shape[1]

    # per-gene theta for this sample: Theta[rc-1, :]  → shape (Nt, Kp)
    theta_g = Theta[rc - 1, :]                # (Nt, Kp)

    reverse = (2 - data).astype(np.float64).T  # (Ns, Nt)
    # |reverse[s,t] - theta_g[t, l]| → (Ns, Nt, Kp)
    probs = np.empty((Ns, Nv), dtype=np.float64)
    log_w = w[:, None]                         # (Nt, 1)

    log_pi = np.log(Pi)                        # (Kp,)
    log_dbl = _LOG_DBL_MAX
    log_Kp = math.log(Kp)

    for s in range(Ns):
        rev_s = reverse[s][:, None]            # (Nt, 1)
        diff = np.abs(rev_s - theta_g)         # (Nt, Kp)
        # clip zeros to avoid log(0)
        np.maximum(diff, 1e-300, out=diff)
        logs = (np.log(diff) * log_w).sum(axis=0) + log_pi  # (Kp,)
        logs = logs + log_dbl - logs.max() - log_Kp
        vals = np.exp(logs)
        q = vals / vals.sum()
        probs[s] = q @ Psi

    return np.round(probs, 6)


# ── public train ────────────────────────────────────────────────────────────

# Orchestration: Phase 0 init → Phase I (until Rand>0.95) → Phase II (keep best-AUC model).
def train(data, labels,
          magnitude=1.0,
          phase_1_ite=100, phase_2_ite=50,
          alpha_l=1e-100, alpha_p=1.0, alpha_t=1.0, alpha_e=1.0,
          verbose=False,
          rng: Optional[np.random.Generator] = None,
          auc_on_train=True):
    """Fit a SUBSTRA model to binary data with phenotype labels.

    Parameters
    ----------
    data : array_like, shape (n_genes, n_samples)
        Binary feature values in ``{0, 1}`` (any two-valued integer coding
        is accepted; it is shifted internally).
    labels : array_like, shape (n_samples,)
        Integer phenotype labels in ``{0, …, Nv-1}`` (or any contiguous
        integer set); internally shifted so labels start at 1.
    magnitude : float
        Initial feature weight and Phase-II gradient step size. Tune via
        cross-validation (see :func:`tune`).
    phase_1_ite, phase_2_ite : int
        Maximum number of Gibbs sweeps in Phase I (unsupervised burn-in,
        stopped early once the sample clustering stabilises) and Phase II
        (feature-weight updates).
    alpha_l : float
        Dirichlet concentration of the phenotype model linking sample
        clusters to labels.
    alpha_p, alpha_t : float
        Chinese-restaurant-process concentrations for the sample (column)
        and feature (row) clusterings; larger values favour more clusters.
    alpha_e : float
        Strength of the symmetric Beta prior on each bicluster's emission
        probability.
    verbose : bool
        Print per-sweep diagnostics (slower — computes training AUC).
    rng : np.random.Generator, optional
        Provide your own generator for reproducibility. If ``None`` a fresh
        one is seeded from entropy.
    auc_on_train : bool
        If True (default) compute training AUC at the end of each Phase-II
        sweep and return the best-scoring model. Set False to skip for
        speed; the final-iteration model is returned instead.

    Returns
    -------
    model : dict
        Keys ``column_clusters``, ``row_clusters``, ``Theta`` (n_rc, n_cc),
        ``Psi`` (n_cc, Nv), ``Pi`` (n_cc,), ``row_weights`` (n_genes,),
        ``bicluster_counts``, ``counts_for_rows``, ``counts_for_columns``,
        ``counts_for_labels``.
    """
    data = np.asarray(data)
    labels = np.asarray(labels)
    data = data + (1 - int(data.min()))           # → {1, 2}
    labels = labels + (1 - int(labels.min()))     # → {1, …, Nv}
    data = data.astype(np.int64)
    labels = labels.astype(np.int64)

    if rng is None:
        rng = np.random.default_rng()

    (kp, kt, npINkp, ntINkt, nesINkpkt,
     neINpFORkt, neINtFORkp, nvsINKp,
     row_weights, Nv) = _initialise(data, labels, magnitude, rng)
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
                       nesINkpkt, neINpFORkt, neINtFORkp,
                       nvsINKp,
                       row_weights,
                       float(alpha_l), float(alpha_p),
                       float(alpha_t), float(alpha_e),
                       Nv, _LOG_DBL_MAX,
                       rand_rows, rand_cols)

        rkp = rand_score(kp, prev_kp)
        rkt = rand_score(kt, prev_kt)
        if verbose:
            print(f"[substra_py] Phase I ite {ite+1}: "
                  f"rand(kp)={rkp:.3f} rand(kt)={rkt:.3f} "
                  f"n_cc={(npINkp > 0).sum()} n_rc={(ntINkt > 0).sum()}")
        # §2.3.2 convergence: stop Phase I once consecutive clusterings agree
        # (Rand index > 0.95 for both patients and transcripts), then enter Phase II.
        if rkp > 0.95 and rkt > 0.95:
            if verbose:
                print("[substra_py] Phase I converged, entering Phase II.")
            break

    # ── Phase II ────────────────────────────────────────────────────────────
    best_model = _build_model(kp, kt, npINkp, ntINkt, nesINkpkt,
                              neINtFORkp, neINpFORkt, nvsINKp,
                              row_weights, alpha_e, alpha_l, Nv, Np)
    best_auc = -math.inf
    best_err = math.inf
    if auc_on_train:
        preds0 = predict(best_model, (data - 1))  # predict expects {0,1}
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
                       nesINkpkt, neINpFORkt, neINtFORkp,
                       nvsINKp,
                       row_weights,
                       float(magnitude),
                       float(alpha_l), float(alpha_p),
                       float(alpha_t), float(alpha_e),
                       Nv, _LOG_DBL_MAX,
                       rand_rows, rand_cols)

        model = _build_model(kp, kt, npINkp, ntINkt, nesINkpkt,
                             neINtFORkp, neINpFORkt, nvsINKp,
                             row_weights, alpha_e, alpha_l, Nv, Np)
        if auc_on_train:
            preds = predict(model, (data - 1))
            try:
                auc = _mean_auc(labels, preds, Nv)
                err = _mean_sq_err(labels, preds, Nv)
            except ValueError:
                auc, err = 0.0, 1.0
            if verbose:
                print(f"[substra_py] Phase II ite {ite+1}: "
                      f"AUC={auc:.3f} MSE={err:.3f} "
                      f"n_cc={model['Pi'].shape[0]} "
                      f"w∈[{row_weights.min():.3g},{row_weights.max():.3g}]")
            # Model selection: keep the sweep with best training AUC, MSE as tie-break (§3.1).
            if auc > best_auc or (auc == best_auc and err <= best_err):
                best_model = model
                best_auc = auc
                best_err = err

    if not auc_on_train:
        best_model = _build_model(kp, kt, npINkp, ntINkt, nesINkpkt,
                                  neINtFORkp, neINpFORkt, nvsINKp,
                                  row_weights, alpha_e, alpha_l, Nv, Np)

    best_model["train_auc"] = best_auc if auc_on_train else float("nan")
    return best_model


def _mean_auc(labels, preds, Nv):
    total = 0.0
    for v in range(1, Nv + 1):
        t = (labels == v).astype(np.int64)
        if t.sum() == 0 or t.sum() == t.size:
            continue
        total += roc_auc_score(t, preds[:, v - 1])
    return total / Nv


def _mean_sq_err(labels, preds, Nv):
    total = 0.0
    for v in range(1, Nv + 1):
        t = (labels == v).astype(np.float64)
        total += np.mean((t - preds[:, v - 1]) ** 2)
    return total / Nv


# ── dataset split (mirrors SUBSTRA.split_dataset) ───────────────────────────

# Stratified CV fold split used by tuning (mirrors SUBSTRA.split_dataset).
def split_dataset(data, labels, nfolds, rng=None):
    """Split samples into stratified folds for cross-validation.

    Returns ``(data_parts, label_parts)`` as lists of arrays.
    ``data`` is shape ``(n_genes, n_samples)``.
    """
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
                # R's cbind.data.frame prepends the new idx (line 29)
                data_parts[i] = np.concatenate([data[:, idx], data_parts[i]],
                                               axis=1)
                label_parts[i] = np.concatenate([labels[idx], label_parts[i]])

    return data_parts, label_parts
