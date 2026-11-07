"""Run a minimal SIB fit on synthetic multi-view data."""

from __future__ import annotations

import numpy as np

from sib_py_fast import train, summary


def make_synthetic_sib_data(seed: int = 1729) -> tuple[list[np.ndarray], np.ndarray]:
    """Create a tiny two-view supervised biclustering example.

    Args:
        seed: Seed for the NumPy random generator.

    Returns:
        Tuple containing ``X`` as a list of two sample-by-feature matrices and
        ``y`` as a continuous outcome vector.
    """
    rng = np.random.default_rng(seed)
    n_samples = 24
    labels = np.repeat([0.0, 1.0], n_samples // 2)
    signal = labels[:, None] * 1.5

    first_view = rng.normal(0.0, 0.6, size=(n_samples, 10))
    second_view = rng.normal(0.0, 0.6, size=(n_samples, 8))
    first_view[:, :3] += signal
    second_view[:, :2] -= signal
    outcome = labels + rng.normal(0.0, 0.15, size=n_samples)

    return [first_view, second_view], outcome


def main() -> None:
    """Fit SIB and print the discovered sample-cluster labels."""
    X, y = make_synthetic_sib_data()

    model = train(
        X,
        y,
        ncom=2,
        lambda_v=[0.1, 0.1],
        maxit_large=10,
        tol=1e-5,
        step=1e-2,
        X_dist=("Gaussian", "Gaussian"),
        y_dist="Gaussian",
        seed=1729,
        verbose=False,
    )
    cluster_summary = summary(model)
    sample_clusters = {
        int(cluster_id): [int(sample_index) for sample_index in sample_indices]
        for cluster_id, sample_indices in cluster_summary["sample_cluster"].items()
    }

    print("SIB sample clusters:", sample_clusters)
    print("Final populated loss:", float(model["loss"][np.nonzero(model["loss"])[0][-1]]))


if __name__ == "__main__":
    main()
