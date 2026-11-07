"""Run a minimal Bernoulli SUBSTRA fit on binary synthetic data."""

from __future__ import annotations

import numpy as np

import substra_py


def make_binary_substra_data(seed: int = 1729) -> tuple[np.ndarray, np.ndarray]:
    """Create binary gene-by-sample data with a planted label signal.

    Args:
        seed: Seed for the NumPy random generator.

    Returns:
        Tuple containing ``data`` with shape ``(n_genes, n_samples)`` and
        integer labels with shape ``(n_samples,)``.
    """
    rng = np.random.default_rng(seed)
    n_genes = 30
    n_samples = 24
    labels = np.repeat([0, 1], n_samples // 2)
    data = rng.integers(0, 2, size=(n_genes, n_samples), dtype=np.int64)
    data[:8, labels == 1] = 1
    data[:8, labels == 0] = 0

    return data, labels


def main() -> None:
    """Fit Bernoulli SUBSTRA and print basic model fields."""
    data, labels = make_binary_substra_data()

    model = substra_py.train(
        data,
        labels,
        magnitude=1.0,
        phase_1_ite=5,
        phase_2_ite=3,
        verbose=False,
        rng=np.random.default_rng(1729),
    )

    print("SUBSTRA column clusters:", model["column_clusters"].tolist())
    print("SUBSTRA train AUC:", round(float(model["train_auc"]), 4))


if __name__ == "__main__":
    main()
