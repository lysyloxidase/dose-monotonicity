"""Dose-response monotonicity metrics.

Self-contained, importable, tested. No single-cell / GPU dependencies — only
numpy / scipy / scikit-learn. This module implements Sekcja 4 of the project
brief *exactly*:

Response magnitudes
    m_l2(k)    = ||delta_k||_2                    (see :func:`l2_magnitude`)
    m_edist(k) = E-distance(perturbed, control)   (see :func:`e_distance`)

Monotonicity metrics, over doses ordered ascending  x_1 < x_2 < ... < x_K:
    DOA   Dose Ordering Accuracy = (# pairs i<j with m(i) < m(j)) / #pairs
    MVR   Monotonicity Violation Rate = 1 - DOA
    wMVR  weighted MVR = sum_{violated} |m(i)-m(j)| / sum_{all} |m(i)-m(j)|   [FLAGSHIP]
    rho   Spearman(dose_rank, m)

Calibration (Krok 4):
    permutation_null      label-permutation null -> empirical p-value + z-score
    bootstrap_condition_metric   cell-level bootstrap -> 95% CI
    positive_control_ceiling     half-split noise ceiling

Convention throughout: a magnitude vector ``m`` is ALWAYS ordered by ascending
dose. Use :func:`sort_by_dose` first if your inputs are unordered. "Monotonic"
means non-decreasing magnitude with increasing dose.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations, permutations
from typing import Callable, Sequence

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

__all__ = [
    "sort_by_dose",
    "dose_ordering_accuracy",
    "monotonicity_violation_rate",
    "weighted_mvr",
    "dose_spearman",
    "all_metrics",
    "is_ground_truth_monotonic",
    "l2_magnitude",
    "e_distance",
    "condition_magnitudes",
    "permutation_null",
    "bootstrap_condition_metric",
    "positive_control_ceiling",
    "NullResult",
    "BootstrapResult",
    "CeilingResult",
    "METRIC_DIRECTION",
    "metric_fn_by_name",
]

# Which tail is "more monotonic" for each metric, used by permutation_null:
#   "greater" -> larger value = more monotonic (right tail is the good tail)
#   "less"    -> smaller value = more monotonic
METRIC_DIRECTION = {
    "doa": "greater",
    "spearman": "greater",
    "mvr": "less",
    "wmvr": "less",
}


# --------------------------------------------------------------------------- #
# Input handling
# --------------------------------------------------------------------------- #
def _as_magnitudes(m: Sequence[float]) -> np.ndarray:
    """Validate and coerce a magnitude vector (ordered by ascending dose)."""
    m = np.asarray(m, dtype=float).ravel()
    if m.size < 2:
        raise ValueError(f"need at least 2 doses, got {m.size}")
    if not np.all(np.isfinite(m)):
        raise ValueError("magnitude vector contains non-finite values")
    return m


def sort_by_dose(doses: Sequence[float], magnitudes: Sequence[float]) -> np.ndarray:
    """Return ``magnitudes`` reordered by ascending ``doses``.

    All metric functions assume magnitudes are already dose-ascending; call this
    first when your (dose, magnitude) pairs arrive in arbitrary order.
    """
    doses = np.asarray(doses, dtype=float).ravel()
    magnitudes = np.asarray(magnitudes, dtype=float).ravel()
    if doses.shape != magnitudes.shape:
        raise ValueError("doses and magnitudes must have the same shape")
    order = np.argsort(doses, kind="stable")
    return magnitudes[order]


# --------------------------------------------------------------------------- #
# Monotonicity metrics (Krok 3)
# --------------------------------------------------------------------------- #
def dose_ordering_accuracy(m: Sequence[float], tie_value: float = 0.5) -> float:
    """Dose Ordering Accuracy: fraction of dose pairs in the correct order.

    For every pair (i < j) the response is "correctly ordered" when
    ``m[i] < m[j]`` (magnitude grows with dose). Ties (``m[i] == m[j]``)
    contribute ``tie_value`` (default 0.5), so a flat sequence scores 0.5 rather
    than 0 — a flat prediction carries no ordering information, it is not
    anti-monotonic. Range [0, 1]; a random ordering scores ~0.5.

    K=3 -> 3 pairs; K=4 -> 6 pairs.
    """
    m = _as_magnitudes(m)
    score = 0.0
    n_pairs = 0
    for i, j in combinations(range(len(m)), 2):
        n_pairs += 1
        if m[j] > m[i]:
            score += 1.0
        elif m[j] == m[i]:
            score += tie_value
    return score / n_pairs


def monotonicity_violation_rate(m: Sequence[float], tie_value: float = 0.5) -> float:
    """MVR = 1 - DOA (unweighted fraction of mis-ordered dose pairs)."""
    return 1.0 - dose_ordering_accuracy(m, tie_value=tie_value)


def weighted_mvr(m: Sequence[float]) -> float:
    """Weighted Monotonicity Violation Rate — the flagship metric.

    wMVR = sum over *violated* pairs |m(i) - m(j)|
           -------------------------------------------
                sum over *all* pairs |m(i) - m(j)|

    A pair (i < j) is violated when ``m[i] > m[j]`` (magnitude *drops* as dose
    rises). Weighting by |m(i) - m(j)| penalizes large drops far more than small,
    noise-sized inversions. Range [0, 1]; 0 = perfectly monotonic. A flat
    sequence (all magnitudes equal) has no violations -> wMVR = 0.
    """
    m = _as_magnitudes(m)
    violated = 0.0
    total = 0.0
    for i, j in combinations(range(len(m)), 2):
        diff = abs(m[i] - m[j])
        total += diff
        if m[i] > m[j]:  # dose j > dose i but magnitude fell -> violation
            violated += diff
    if total == 0.0:  # flat sequence: no ordering, but also no violations
        return 0.0
    return violated / total


def dose_spearman(m: Sequence[float], dose_ranks: Sequence[float] | None = None) -> float:
    """Spearman correlation between dose rank and response magnitude, in [-1, 1].

    Because ``m`` is dose-ascending, the default dose ranks are ``0..K-1``. A
    constant magnitude vector has undefined correlation; we return 0.0 (no
    monotonic relationship) rather than NaN.
    """
    m = _as_magnitudes(m)
    if dose_ranks is None:
        dose_ranks = np.arange(len(m), dtype=float)
    else:
        dose_ranks = np.asarray(dose_ranks, dtype=float).ravel()
    if np.all(m == m[0]) or np.all(dose_ranks == dose_ranks[0]):
        return 0.0
    rho, _ = spearmanr(dose_ranks, m)
    return float(rho)


def all_metrics(m: Sequence[float], tie_value: float = 0.5) -> dict:
    """Compute every monotonicity metric on one magnitude vector."""
    m = _as_magnitudes(m)
    doa = dose_ordering_accuracy(m, tie_value=tie_value)
    return {
        "doa": doa,
        "mvr": 1.0 - doa,
        "wmvr": weighted_mvr(m),
        "spearman": dose_spearman(m),
    }


def is_ground_truth_monotonic(m: Sequence[float], criterion: str = "strict") -> bool:
    """Whether a ground-truth response-magnitude sequence is monotonic.

    Defines the "monotonic ground truth" subset (Sekcja 7): the (drug, cell-line)
    pairs on which model metrics are reported *separately*, to isolate the
    cytotoxicity confounder (high-dose cell death biologically breaking the dose
    order). Aggregating these labels into conditional summaries over many
    conditions is the job of the confounder-analysis stage, not this library.

    criterion:
        "strict"        — strictly increasing (GT DOA == 1.0). Spec default.
        "nondecreasing" — allows ties (magnitude never decreases with dose).
    """
    m = _as_magnitudes(m)
    diffs = np.diff(m)
    if criterion == "strict":
        return bool(np.all(diffs > 0))
    if criterion == "nondecreasing":
        return bool(np.all(diffs >= 0))
    raise ValueError("criterion must be 'strict' or 'nondecreasing'")


def metric_fn_by_name(name: str, tie_value: float = 0.5) -> Callable[[np.ndarray], float]:
    """Return a single-argument metric callable ``f(m) -> float`` by name.

    Handy for :func:`permutation_null` / :func:`bootstrap_condition_metric`,
    which take a metric function operating on a magnitude vector.
    """
    name = name.lower()
    fns: dict[str, Callable[[np.ndarray], float]] = {
        "doa": lambda m: dose_ordering_accuracy(m, tie_value=tie_value),
        "mvr": lambda m: monotonicity_violation_rate(m, tie_value=tie_value),
        "wmvr": weighted_mvr,
        "spearman": dose_spearman,
    }
    if name not in fns:
        raise KeyError(f"unknown metric {name!r}; choose from {sorted(fns)}")
    return fns[name]


# --------------------------------------------------------------------------- #
# Response magnitudes (Krok 2)
# --------------------------------------------------------------------------- #
def l2_magnitude(delta: Sequence[float]) -> float:
    """L2 norm of a delta (pseudobulk) vector: m_l2 = ||delta||_2."""
    delta = np.asarray(delta, dtype=float).ravel()
    return float(np.linalg.norm(delta))


def e_distance(
    X: np.ndarray,
    Y: np.ndarray,
    n_pcs: int | None = 50,
    use_pca: bool = True,
    metric: str = "sqeuclidean",
    max_cells: int | None = None,
    random_state: int = 0,
) -> float:
    """Energy distance (E-distance) between cell sets X and Y.

        E = 2 * mean(d(X, Y)) - mean(d(X, X)) - mean(d(Y, Y))

    Distances are computed on a shared PCA embedding (fit on the concatenation
    of X and Y) with ``n_pcs`` components — the scperturb convention. Diagonal
    (self) distances are included in all three terms, which guarantees
    ``E(X, X) == 0`` exactly and ``E >= 0`` for well-separated sets.

    Parameters
    ----------
    X, Y : (n_cells, n_features) arrays (e.g. log1p-normalized expression).
    n_pcs : number of principal components; capped at min(n_samples, n_features).
    use_pca : if False, distances are computed in the raw feature space.
    max_cells : optional per-set subsample cap to bound the O(n^2) cost.
    random_state : seed for subsampling and PCA (deterministic).

    Caveat: E-distance is a V-statistic sensitive to duplicate points. Estimating
    its CI by resampling cells *with replacement* (ordinary bootstrap) biases it
    upward — duplicates shrink the within-group terms. Prefer subsampling without
    replacement (m-out-of-n) for E-distance CIs. (Bootstrapping a monotonicity
    metric like DOA/wMVR over the per-dose E-distances is less affected, since the
    bias is similar across doses and the metric is ordering-based.)
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError("X and Y must be 2-D (n_cells, n_features)")
    if X.shape[1] != Y.shape[1]:
        raise ValueError("X and Y must have the same number of features")

    rng = np.random.default_rng(random_state)
    if max_cells is not None:
        if X.shape[0] > max_cells:
            X = X[rng.choice(X.shape[0], max_cells, replace=False)]
        if Y.shape[0] > max_cells:
            Y = Y[rng.choice(Y.shape[0], max_cells, replace=False)]

    if use_pca:
        from sklearn.decomposition import PCA

        combined = np.vstack([X, Y])
        k = min(n_pcs or combined.shape[1], combined.shape[0], combined.shape[1])
        emb = PCA(n_components=k, random_state=random_state).fit_transform(combined)
        Xe, Ye = emb[: X.shape[0]], emb[X.shape[0] :]
    else:
        Xe, Ye = X, Y

    d_xy = cdist(Xe, Ye, metric=metric).mean()
    d_xx = cdist(Xe, Xe, metric=metric).mean()
    d_yy = cdist(Ye, Ye, metric=metric).mean()
    return float(2.0 * d_xy - d_xx - d_yy)


# --------------------------------------------------------------------------- #
# Cell-level magnitude assembly
# --------------------------------------------------------------------------- #
MagnitudeFn = Callable[[np.ndarray, np.ndarray], float]


def condition_magnitudes(
    cells_by_dose: Sequence[np.ndarray],
    control_cells: np.ndarray,
    magnitude_fn: MagnitudeFn,
) -> np.ndarray:
    """Magnitude per dose, ascending, from per-dose cell matrices + control.

    ``magnitude_fn(perturbed_cells, control_cells) -> float``. Examples::

        l2:    lambda P, C: l2_magnitude(P.mean(0) - C.mean(0))
        edist: lambda P, C: e_distance(P, C)

    Magnitudes are expected to be non-negative (L2 norms, energy distances), but
    that is not enforced here — only finiteness is, so a broken ``magnitude_fn``
    (NaN / inf) fails fast instead of silently corrupting a downstream metric.
    """
    mags = np.array([float(magnitude_fn(np.asarray(P), np.asarray(control_cells)))
                     for P in cells_by_dose])
    if not np.all(np.isfinite(mags)):
        raise ValueError(
            f"magnitude_fn produced non-finite magnitudes {mags}; check the "
            "magnitude function and its cell inputs"
        )
    return mags


# --------------------------------------------------------------------------- #
# Calibration (Krok 4)
# --------------------------------------------------------------------------- #
@dataclass
class NullResult:
    """Result of a label-permutation null test."""
    observed: float
    p_value: float
    z_score: float
    null_mean: float
    null_std: float
    exact: bool          # True if the full K! permutation set was enumerated
    n: int               # number of null samples (K! if exact, else n_perm)
    null: np.ndarray = field(repr=False, default_factory=lambda: np.empty(0))


def permutation_null(
    m: Sequence[float],
    metric_fn: Callable[[np.ndarray], float],
    n_perm: int = 1000,
    direction: str = "greater",
    seed: int = 0,
    plus_one: bool = True,
) -> NullResult:
    """Label-permutation null for a monotonicity metric on a magnitude vector.

    The dose labels are permuted within a (drug, cell-line) condition, i.e. the
    K magnitudes are shuffled and the metric recomputed. When K! <= ``n_perm``
    the exact permutation set is enumerated (deterministic, no sampling error);
    otherwise ``n_perm`` random permutations are drawn.

    Parameters
    ----------
    direction : "greater" if a larger metric = more monotonic (DOA, spearman);
        "less" if a smaller metric = more monotonic (MVR, wMVR). See
        :data:`METRIC_DIRECTION`.
    plus_one : use the (b + 1) / (m + 1) Monte-Carlo p-value for sampled nulls
        (never anti-conservative). Ignored for exact enumeration.

    Returns a :class:`NullResult` with empirical p-value and z-score. A small
    p-value means the observed ordering is more monotonic than chance.

    Scope: this null permutes the K *pre-aggregated* magnitudes — it tests
    whether the observed ordering could arise from random dose-label assignment
    to fixed magnitudes. It does NOT model the sampling variability of the
    magnitude estimates themselves; pair it with
    :func:`bootstrap_condition_metric` for that. Note also that K=2 gives only
    two permutations, so the p-value is always in {0.5, 1.0} — K>=3 is required
    for any statistical power.
    """
    if direction not in ("greater", "less"):
        raise ValueError("direction must be 'greater' or 'less'")
    m = _as_magnitudes(m)
    K = len(m)
    observed = float(metric_fn(m))

    n_all = math.factorial(K)
    exact = n_all <= n_perm
    if exact:
        null = np.array([metric_fn(m[list(p)]) for p in permutations(range(K))])
    else:
        rng = np.random.default_rng(seed)
        null = np.array([metric_fn(m[rng.permutation(K)]) for _ in range(n_perm)])

    if direction == "greater":
        n_extreme = int(np.sum(null >= observed))
    else:
        n_extreme = int(np.sum(null <= observed))

    if exact:
        # Exact permutation p-value (the identity permutation is in `null`, so
        # n_extreme >= 1 already; this is the proper exact tail probability).
        p_value = n_extreme / null.size
    elif plus_one:
        p_value = (n_extreme + 1) / (null.size + 1)
    else:
        p_value = n_extreme / null.size

    null_mean = float(null.mean())
    null_std = float(null.std(ddof=0))
    z = 0.0 if null_std == 0 else (observed - null_mean) / null_std
    return NullResult(observed, float(p_value), float(z), null_mean, null_std,
                      exact, int(null.size), null)


@dataclass
class BootstrapResult:
    point: float
    ci_low: float
    ci_high: float
    boot: np.ndarray = field(repr=False, default_factory=lambda: np.empty(0))


def bootstrap_condition_metric(
    cells_by_dose: Sequence[np.ndarray],
    control_cells: np.ndarray,
    magnitude_fn: MagnitudeFn,
    metric_fn: Callable[[np.ndarray], float],
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
    resample_control: bool = True,
) -> BootstrapResult:
    """Cell-level bootstrap CI for a monotonicity metric.

    Resamples cells with replacement *within each dose* (and, if
    ``resample_control``, within the control set), recomputes per-dose
    magnitudes, and recomputes the metric — ``n_boot`` times. Returns the
    point estimate and a percentile (1-alpha) CI. No metric should be reported
    without this CI (Sekcja 12).

    Caveat: DOA and MVR are *discrete* at small K (for K=3 DOA takes only the 7
    values {0, 1/6, ..., 1}), so a naive percentile CI can be miscalibrated near
    the [0, 1] boundary. wMVR / spearman are continuous and unaffected. A BCa /
    calibration study for DOA-MVR at K in {3, 4} is deferred to a dedicated
    calibration script; percentile CIs are reported with this caveat noted.
    """
    cells_by_dose = [np.asarray(P) for P in cells_by_dose]
    control_cells = np.asarray(control_cells)
    rng = np.random.default_rng(seed)

    point = float(metric_fn(condition_magnitudes(cells_by_dose, control_cells, magnitude_fn)))
    boot = np.empty(n_boot)
    for b in range(n_boot):
        resampled = [P[rng.integers(0, len(P), len(P))] for P in cells_by_dose]
        C = (control_cells[rng.integers(0, len(control_cells), len(control_cells))]
             if resample_control else control_cells)
        boot[b] = metric_fn(condition_magnitudes(resampled, C, magnitude_fn))
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapResult(point, float(lo), float(hi), boot)


@dataclass
class CeilingResult:
    mean: float
    ci_low: float
    ci_high: float
    values: np.ndarray = field(repr=False, default_factory=lambda: np.empty(0))


def positive_control_ceiling(
    cells_by_dose: Sequence[np.ndarray],
    control_cells: np.ndarray,
    magnitude_fn: MagnitudeFn,
    metric_fn: Callable[[np.ndarray], float],
    n_splits: int = 20,
    alpha: float = 0.05,
    seed: int = 0,
    split_control: bool = True,
) -> CeilingResult:
    """Positive-control ceiling: the metric achievable at this sampling depth.

    Each condition's cells are randomly split into two halves; the monotonicity
    metric is evaluated on the magnitudes estimated from each half. Averaged over
    ``n_splits`` random half-splits, this is the best value any model could reach,
    since even independent halves of the *ground-truth* data disagree by exactly
    this much sampling noise (cf. the "interpolated duplicate" ceiling of
    Systema / DRF, Miller et al.). Every model is compared against this ceiling.

    ``split_control`` (default True) also bisects the control cells in parallel
    so each of the two pseudo-replicates is a *fully independent* mini-experiment
    (independent perturbed AND control halves). Sharing one control across halves
    correlates the two magnitude estimates via the common control term and
    inflates the ceiling; set it False only when the control is too small to
    halve.

    The returned CI is the (1-alpha) *percentile spread* of the per-half metric
    values (a description of half-split variability), not a standard error of the
    mean — its width converges to the true spread, it does not shrink to 0 as
    ``n_splits`` grows.
    """
    cells_by_dose = [np.asarray(P) for P in cells_by_dose]
    control_cells = np.asarray(control_cells)
    rng = np.random.default_rng(seed)

    values = []
    for _ in range(n_splits):
        halves_a, halves_b = [], []
        for P in cells_by_dose:
            idx = rng.permutation(len(P))
            h = len(P) // 2
            halves_a.append(P[idx[:h]])
            halves_b.append(P[idx[h:]])
        if split_control:
            cidx = rng.permutation(len(control_cells))
            ch = len(control_cells) // 2
            controls = (control_cells[cidx[:ch]], control_cells[cidx[ch:]])
        else:
            controls = (control_cells, control_cells)
        for half, ctrl in zip((halves_a, halves_b), controls):
            values.append(metric_fn(condition_magnitudes(half, ctrl, magnitude_fn)))
    values = np.asarray(values, dtype=float)
    lo, hi = np.quantile(values, [alpha / 2.0, 1.0 - alpha / 2.0])
    return CeilingResult(float(values.mean()), float(lo), float(hi), values)
