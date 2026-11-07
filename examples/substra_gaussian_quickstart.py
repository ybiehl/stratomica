"""Run a minimal Gaussian SUBSTRA fit on continuous synthetic data."""

from __future__ import annotations

import numpy as np

import substra_py_gaussian


def make_continuous_substra_data(seed: int = 1729) -> tuple[np.ndarray, np.ndarray]:
    """Create continuous gene-by-sample data with a planted label signal.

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
    data = rng.normal(0.0, 1.0, size=(n_genes, n_samples))
    data[:8, labels == 1] += 1.5
    data[:8, labels == 0] -= 1.5
    return data, labels


def main() -> None:
    """Fit Gaussian SUBSTRA and predict held-out samples."""
    data, labels = make_continuous_substra_data()
    train_indices = np.r_[0:9, 12:21]
    test_indices = np.r_[9:12, 21:24]
    train_data = data[:, train_indices]
    test_data = data[:, test_indices]
    train_labels = labels[train_indices]
    train_means = train_data.mean(axis=1, keepdims=True)
    train_standard_deviations = np.maximum(train_data.std(axis=1, keepdims=True), 1e-8)
    train_data = (train_data - train_means) / train_standard_deviations
    test_data = (test_data - train_means) / train_standard_deviations

    model = substra_py_gaussian.train(
        train_data,
        train_labels,
        magnitude=1.0,
        phase_1_ite=5,
        phase_2_ite=3,
        verbose=False,
        rng=np.random.default_rng(1729),
    )
    probabilities = substra_py_gaussian.predict(model, test_data)

    print("Gaussian SUBSTRA column clusters:", model["column_clusters"].tolist())
    print("Gaussian SUBSTRA train AUC:", round(float(model["train_auc"]), 4))
    print("Held-out phenotype probabilities:", probabilities.tolist())


if __name__ == "__main__":
    main()
