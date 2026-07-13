"""Response-magnitude baselines (Sekcja 5).

Each baseline predicts a per-dose response *magnitude* sequence m_hat (the
quantity the monotonicity metrics operate on), for a held-out (drug, cell_line)
under a leave-drug-out split. Monotonicity is scale-invariant, so magnitude-level
baselines are sufficient to score dose ordering; accuracy is scored separately
against the ground-truth magnitude sequence (see scripts/04_run_baselines.py).

The flagship is :func:`log_dose`: m_hat ∝ log(x_k / x_ref) is monotone by
construction (DOA = 1, wMVR = 0), so a trivial, biologically-motivated baseline
already achieves perfect dose ordering — the bar any model must clear.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

__all__ = [
    "control_nochange", "log_dose", "linear_dose", "permute_dose",
    "train_mean", "nearest_transfer", "BASELINES",
]


def control_nochange(doses: Sequence[float]) -> np.ndarray:
    """delta = 0 at every dose -> flat magnitude (trivial; DOA 0.5, wMVR 0)."""
    return np.zeros(len(doses), dtype=float)


def log_dose(doses: Sequence[float], dose_ref: float) -> np.ndarray:
    """Flagship: m_hat_k ∝ log(x_k / x_ref). Monotone by construction."""
    d = np.asarray(doses, dtype=float)
    return np.log(d / dose_ref)


def linear_dose(doses: Sequence[float]) -> np.ndarray:
    """m_hat_k ∝ x_k (linear in concentration). Also monotone by construction."""
    return np.asarray(doses, dtype=float).copy()


def permute_dose(m_ground_truth: Sequence[float], rng: np.random.Generator) -> np.ndarray:
    """Negative control: the true magnitudes with dose labels shuffled."""
    m = np.asarray(m_ground_truth, dtype=float)
    return m[rng.permutation(m.size)]


def train_mean(train_magnitudes: np.ndarray) -> np.ndarray:
    """Mean magnitude at each dose over the training drugs (same cell line).

    ``train_magnitudes`` is (n_train, K). The trivial "predict the average
    training response" baseline (Ahlmann-Eltze et al.).
    """
    return np.asarray(train_magnitudes, dtype=float).mean(axis=0)


def nearest_transfer(similarity: Sequence[float], train_magnitudes: np.ndarray,
                     fallback: np.ndarray | None = None) -> np.ndarray:
    """Transfer the dose-response magnitude of the most similar training drug.

    ``similarity`` (n_train,) scores each training drug vs the query (e.g. 1 for
    same MoA/target, else 0). If all similarities are 0 and ``fallback`` is given
    (e.g. the train mean), return the fallback.
    """
    similarity = np.asarray(similarity, dtype=float)
    train_magnitudes = np.asarray(train_magnitudes, dtype=float)
    if fallback is not None and not np.any(similarity > 0):
        return np.asarray(fallback, dtype=float)
    return train_magnitudes[int(np.argmax(similarity))]


# names of baselines that need training data (others are deterministic given doses)
BASELINES = ["control_nochange", "log_dose", "linear_dose", "permute_dose",
             "train_mean", "nearest_transfer"]
