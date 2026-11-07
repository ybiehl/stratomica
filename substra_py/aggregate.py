"""Consensus aggregation — port of ``SUBSTRA.aggregate`` (SUBSTRA.R 768-819).

Also fixes the R reference's dependency on a parent-scope ``runs`` variable
(line 781 / 802) by taking ``runs`` from the input shape.
"""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


def _consensus_cluster(cooc, runs, numcl):
    """Average-linkage hierarchical cut at the smallest ``numcl``-consistent height.

    ``cooc`` is the co-occurrence count matrix (``runs - cooc`` = distance).
    Returns ``(cluster_assignments, binary_matrix, cophenetic_coefficient)``.
    """
    n = cooc.shape[0]
    dist = (runs - cooc).astype(np.float64)
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2.0
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")

    # R's cutree(h=thr) walks heights ascending; we want the smallest height
    # whose resulting clustering has <= numcl clusters.
    heights = np.sort(Z[:, 2])
    assignments = None
    for thr in heights:
        cl = fcluster(Z, t=thr, criterion="distance")
        if cl.max() <= numcl:
            assignments = cl
            break
    if assignments is None:
        assignments = fcluster(Z, t=numcl, criterion="maxclust")

    binary = np.zeros((n, n), dtype=np.float64)
    for c in np.unique(assignments):
        idx = np.where(assignments == c)[0]
        binary[np.ix_(idx, idx)] = 1.0

    a = binary.ravel()
    b = cooc.ravel().astype(np.float64)
    if a.std() == 0 or b.std() == 0:
        coph = 0.0
    else:
        coph = abs(np.corrcoef(a, b)[0, 1])

    return assignments.astype(np.int64), binary, float(coph)


def aggregate(results_kp, results_kt, results_w):
    """Aggregate cluster and weight results from ``runs`` independent chains.

    Parameters
    ----------
    results_kp : (runs, n_samples) int array
    results_kt : (runs, n_genes) int array
    results_w  : (runs, n_genes) float array

    Returns
    -------
    dict with ``column_clusters`` (n_samples,), ``row_clusters`` (n_genes,),
    ``row_weights`` (n_genes,), and two diagnostic cophenetic coefficients.
    """
    results_kp = np.asarray(results_kp, dtype=np.int64)
    results_kt = np.asarray(results_kt, dtype=np.int64)
    results_w = np.asarray(results_w, dtype=np.float64)
    runs = results_kp.shape[0]

    # column / sample clusters
    n_samp = results_kp.shape[1]
    kp_cooc = np.zeros((n_samp, n_samp), dtype=np.int64)
    for i in range(n_samp):
        row = results_kp[:, i]
        kp_cooc[i] = (results_kp == row[:, None]).sum(axis=0)
    # R: numcl = round(max(apply(results.kp, 1, function(x) length(unique(x)))))
    numcl_kp = int(round(max(len(np.unique(r)) for r in results_kp)))
    kp_cl, _, kp_coph = _consensus_cluster(kp_cooc, runs, numcl_kp)

    # row / gene clusters
    n_gene = results_kt.shape[1]
    kt_cooc = np.zeros((n_gene, n_gene), dtype=np.int64)
    for i in range(n_gene):
        row = results_kt[:, i]
        kt_cooc[i] = (results_kt == row[:, None]).sum(axis=0)
    numcl_kt = int(round(max(len(np.unique(r)) for r in results_kt)))
    kt_cl, _, kt_coph = _consensus_cluster(kt_cooc, runs, numcl_kt)

    # mean weights
    weights = results_w.mean(axis=0)

    return {
        "column_clusters": kp_cl,
        "row_clusters": kt_cl,
        "row_weights": weights,
        "kp_cophenetic": kp_coph,
        "kt_cophenetic": kt_coph,
    }
