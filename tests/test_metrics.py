"""Tests for domo.metrics on synthetic data (Etap 1).

Run: ``pytest`` (from repo root). Metrics must pass before any real data is
touched. The property tests below encode Sekcja 4 exactly.
"""
import math

import numpy as np
import pytest

from domo import metrics as M


# --------------------------------------------------------------------------- #
# DOA / MVR / wMVR / rho — the core ordering metrics
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("m", [[1.0, 2.0, 3.0], [0.1, 0.2, 0.3, 0.4], [1, 2, 3, 4, 5]])
def test_perfectly_monotonic(m):
    assert M.dose_ordering_accuracy(m) == 1.0
    assert M.weighted_mvr(m) == 0.0
    assert M.monotonicity_violation_rate(m) == 0.0
    assert M.dose_spearman(m) == pytest.approx(1.0)


@pytest.mark.parametrize("m", [[3.0, 2.0, 1.0], [4, 3, 2, 1]])
def test_perfectly_reversed(m):
    assert M.dose_ordering_accuracy(m) == 0.0
    assert M.dose_spearman(m) == pytest.approx(-1.0)
    # every pair is violated -> numerator == denominator -> wMVR == 1.0
    assert M.weighted_mvr(m) == pytest.approx(1.0)


def test_mvr_is_complement_of_doa():
    for m in ([1, 3, 2, 4], [5, 1, 4, 2, 3], [1.0, 1.0, 2.0]):
        assert M.monotonicity_violation_rate(m) == pytest.approx(
            1.0 - M.dose_ordering_accuracy(m)
        )


def test_small_inversion_weighting():
    """One SMALL inversion: DOA drops from 1.0, but wMVR is penalized *less*
    than the unweighted MVR because the inverted gap is tiny."""
    m = [1.0, 2.0, 1.9, 3.0]  # single small inversion at the 2nd/3rd dose
    doa = M.dose_ordering_accuracy(m)
    mvr = M.monotonicity_violation_rate(m)
    wmvr = M.weighted_mvr(m)

    assert doa < 1.0                      # ordering accuracy fell
    assert doa == pytest.approx(5.0 / 6)  # exactly one of six pairs mis-ordered
    assert 0.0 < wmvr < mvr               # weighting shrinks a small violation
    assert wmvr == pytest.approx(0.1 / 6.1, rel=1e-9)


def test_large_inversion_weighting():
    """A LARGE inversion is penalized *more* by wMVR than by MVR."""
    m = [1.0, 10.0, 2.0, 3.0]
    mvr = M.monotonicity_violation_rate(m)
    wmvr = M.weighted_mvr(m)
    assert wmvr > mvr


def test_flat_sequence_control_baseline():
    """The no-change baseline (delta == 0) is flat: DOA == 0.5 (no ordering
    info, ties), and wMVR == 0.0 (no violations)."""
    m = [0.0, 0.0, 0.0]
    assert M.dose_ordering_accuracy(m) == 0.5
    assert M.weighted_mvr(m) == 0.0
    assert M.dose_spearman(m) == 0.0  # constant -> guarded to 0, not NaN


def test_single_tie_contributes_half():
    # pairs: (0,1) tie -> 0.5, (0,2) up -> 1, (1,2) up -> 1  => 2.5 / 3
    assert M.dose_ordering_accuracy([1.0, 1.0, 2.0]) == pytest.approx(2.5 / 3)


def test_spearman_no_nan_on_constant():
    r = M.dose_spearman([2.0, 2.0, 2.0, 2.0])
    assert r == 0.0 and not math.isnan(r)


def test_requires_two_doses():
    with pytest.raises(ValueError):
        M.dose_ordering_accuracy([1.0])
    with pytest.raises(ValueError):
        M.weighted_mvr([np.nan, 1.0])  # non-finite


def test_sort_by_dose():
    doses = [5.0, 0.05, 0.5]
    mags = [30.0, 10.0, 20.0]
    np.testing.assert_allclose(M.sort_by_dose(doses, mags), [10.0, 20.0, 30.0])


def test_all_metrics_bundle():
    d = M.all_metrics([1.0, 2.0, 3.0])
    assert set(d) == {"doa", "mvr", "wmvr", "spearman"}
    assert d["doa"] == 1.0 and d["wmvr"] == 0.0


# --------------------------------------------------------------------------- #
# Random ordering ~ 0.5 (negative control)
# --------------------------------------------------------------------------- #
def test_random_ordering_doa_near_half():
    rng = np.random.default_rng(0)
    vals = [M.dose_ordering_accuracy(rng.permutation(6).astype(float)) for _ in range(5000)]
    assert abs(np.mean(vals) - 0.5) < 0.02


# --------------------------------------------------------------------------- #
# Permutation null / p-values / z-scores
# --------------------------------------------------------------------------- #
def test_permutation_exact_for_small_k():
    """K=3 -> 3! = 6 permutations enumerated exactly (<= n_perm)."""
    res = M.permutation_null([1.0, 2.0, 3.0], M.dose_ordering_accuracy,
                             n_perm=1000, direction="greater")
    assert res.exact and res.n == 6


def test_monotonic_is_significant_doa():
    m = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]  # 6! = 720 perms, exact
    res = M.permutation_null(m, M.dose_ordering_accuracy, direction="greater")
    assert res.exact and res.n == 720
    assert res.observed == 1.0
    assert res.p_value < 0.05          # only the identity perm hits DOA==1 -> 1/720
    # DOA is bounded/discrete: with null mean 0.5, std ~0.177, a perfect 1.0 sits
    # at its max attainable z ~= 2.82. Assert "clearly in the right tail", not >3.
    assert res.z_score > 2.5


def test_monotonic_is_significant_wmvr():
    m = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    res = M.permutation_null(m, M.weighted_mvr, direction="less")
    assert res.observed == 0.0
    assert res.p_value < 0.05          # smaller wMVR = more monotonic


def test_random_permutation_pvalue_is_calibrated_exact():
    """EXACT path (K=4 -> 24 perms enumerated). Under the null (random magnitude
    vectors) the mean permutation p-value is ~0.5 — random orderings are NOT
    flagged significant on average."""
    rng = np.random.default_rng(1)
    ps = []
    for _ in range(300):
        m = rng.standard_normal(4)  # K=4 -> 24 perms, exact enumeration
        res = M.permutation_null(m, M.dose_ordering_accuracy, direction="greater")
        assert res.exact  # this test only exercises the enumerated path
        ps.append(res.p_value)
    assert 0.4 < np.mean(ps) < 0.62


def test_random_permutation_pvalue_is_calibrated_sampled():
    """SAMPLED path (K=8 -> 8!=40320 > n_perm, so random permutations + the
    (b+1)/(m+1) Monte-Carlo p-value). The exact-path tests never reach this code;
    this verifies the sampled formula is calibrated (mean p ~0.5) and that it
    actually samples (exact is False)."""
    rng = np.random.default_rng(7)
    ps = []
    for _ in range(120):
        m = rng.standard_normal(8)
        res = M.permutation_null(m, M.dose_ordering_accuracy,
                                 direction="greater", n_perm=400, seed=int(rng.integers(1 << 30)))
        assert not res.exact and res.n == 400
        ps.append(res.p_value)
    assert 0.4 < np.mean(ps) < 0.62


def test_sampled_permutation_null_is_seed_deterministic():
    """Same seed -> identical sampled null -> identical p-value (reproducibility)."""
    m = list(np.random.default_rng(0).standard_normal(8))
    a = M.permutation_null(m, M.weighted_mvr, direction="less", n_perm=400, seed=123)
    b = M.permutation_null(m, M.weighted_mvr, direction="less", n_perm=400, seed=123)
    assert not a.exact
    assert a.p_value == b.p_value and a.z_score == b.z_score


def test_permutation_direction_validated():
    with pytest.raises(ValueError):
        M.permutation_null([1.0, 2.0, 3.0], M.dose_ordering_accuracy, direction="up")


# --------------------------------------------------------------------------- #
# E-distance
# --------------------------------------------------------------------------- #
def test_edistance_identical_is_zero():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 10))
    assert M.e_distance(X, X.copy(), use_pca=False) == pytest.approx(0.0, abs=1e-9)
    assert M.e_distance(X, X.copy(), use_pca=True, n_pcs=5) == pytest.approx(0.0, abs=1e-6)


def test_edistance_disjoint_is_positive_and_large():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 8))
    Y = rng.standard_normal((60, 8)) + 5.0  # shifted far away
    e_far = M.e_distance(X, Y, use_pca=True, n_pcs=5)
    e_same = M.e_distance(X, rng.standard_normal((60, 8)), use_pca=True, n_pcs=5)
    assert e_far > 10.0
    assert e_far > 20 * abs(e_same)   # separation dwarfs within-distribution noise


def test_edistance_symmetric():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((40, 6))
    Y = rng.standard_normal((40, 6)) + 2.0
    assert M.e_distance(X, Y, use_pca=False) == pytest.approx(
        M.e_distance(Y, X, use_pca=False), rel=1e-9
    )


def test_edistance_subsample_cap_is_deterministic():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((500, 6))
    Y = rng.standard_normal((500, 6)) + 1.0
    a = M.e_distance(X, Y, max_cells=100, random_state=7)
    b = M.e_distance(X, Y, max_cells=100, random_state=7)
    assert a == b


# --------------------------------------------------------------------------- #
# Cell-level pipeline helpers: magnitudes, bootstrap CI, positive control
# --------------------------------------------------------------------------- #
def _synthetic_monotonic_cells(seed=0, n=120, d=5, shifts=(1.0, 2.0, 3.0)):
    """Control cloud at 0; three dose clouds shifted progressively further ->
    strictly increasing response magnitude (perfectly monotonic ground truth)."""
    rng = np.random.default_rng(seed)
    control = rng.standard_normal((n, d))
    cells_by_dose = [rng.standard_normal((n, d)) + s for s in shifts]
    return cells_by_dose, control


def test_condition_magnitudes_l2_monotonic():
    cells, control = _synthetic_monotonic_cells()
    l2 = lambda P, C: M.l2_magnitude(P.mean(0) - C.mean(0))
    mags = M.condition_magnitudes(cells, control, l2)
    assert len(mags) == 3
    assert M.dose_ordering_accuracy(mags) == 1.0


def test_condition_magnitudes_edist_monotonic():
    cells, control = _synthetic_monotonic_cells()
    edist = lambda P, C: M.e_distance(P, C, n_pcs=4)
    mags = M.condition_magnitudes(cells, control, edist)
    assert M.dose_ordering_accuracy(mags) == 1.0
    assert np.all(np.diff(mags) > 0)  # strictly increasing


def test_bootstrap_ci_brackets_point_and_is_reproducible():
    cells, control = _synthetic_monotonic_cells()
    l2 = lambda P, C: M.l2_magnitude(P.mean(0) - C.mean(0))
    r1 = M.bootstrap_condition_metric(cells, control, l2, M.dose_ordering_accuracy,
                                      n_boot=100, seed=42)
    r2 = M.bootstrap_condition_metric(cells, control, l2, M.dose_ordering_accuracy,
                                      n_boot=100, seed=42)
    assert r1.ci_low <= r1.point <= r1.ci_high
    assert len(r1.boot) == 100
    assert r1.point == 1.0                       # clean monotonic ground truth
    np.testing.assert_array_equal(r1.boot, r2.boot)   # seeded -> identical


def test_positive_control_ceiling_high_for_monotonic():
    cells, control = _synthetic_monotonic_cells(n=200)
    l2 = lambda P, C: M.l2_magnitude(P.mean(0) - C.mean(0))
    ceil = M.positive_control_ceiling(cells, control, l2, M.dose_ordering_accuracy,
                                      n_splits=15, seed=0)
    assert ceil.mean > 0.9
    assert ceil.ci_low <= ceil.mean <= ceil.ci_high


def test_metric_fn_by_name_registry():
    assert M.metric_fn_by_name("wmvr")([1.0, 2.0, 3.0]) == 0.0
    assert M.metric_fn_by_name("doa")([3.0, 2.0, 1.0]) == 0.0
    with pytest.raises(KeyError):
        M.metric_fn_by_name("nope")


def test_positive_control_ceiling_reproducible_across_seeds():
    """Different seeds estimate the SAME underlying ceiling -> similar means.
    (We do not assert the CI narrows with more splits: this CI is a percentile
    spread of half-split values, which converges to a fixed width, not 0.)"""
    cells, control = _synthetic_monotonic_cells(n=200)
    l2 = lambda P, C: M.l2_magnitude(P.mean(0) - C.mean(0))
    c1 = M.positive_control_ceiling(cells, control, l2, M.dose_ordering_accuracy,
                                    n_splits=20, seed=0)
    c2 = M.positive_control_ceiling(cells, control, l2, M.dose_ordering_accuracy,
                                    n_splits=20, seed=999)
    assert abs(c1.mean - c2.mean) < 0.15


def test_positive_control_ceiling_split_control_flag():
    """Independent-control (default) and shared-control variants both run and stay
    high for clean monotonic data; they need not be equal."""
    cells, control = _synthetic_monotonic_cells(n=200)
    l2 = lambda P, C: M.l2_magnitude(P.mean(0) - C.mean(0))
    split = M.positive_control_ceiling(cells, control, l2, M.dose_ordering_accuracy,
                                       n_splits=15, seed=0, split_control=True)
    shared = M.positive_control_ceiling(cells, control, l2, M.dose_ordering_accuracy,
                                        n_splits=15, seed=0, split_control=False)
    assert split.mean > 0.9 and shared.mean > 0.9


def test_sort_by_dose_stable_on_tied_doses():
    doses = [1.0, 1.0, 2.0, 1.0]
    mags = [10.0, 20.0, 30.0, 15.0]
    # stable sort keeps original order among tied doses: [10, 20, 15] then 30
    np.testing.assert_array_equal(M.sort_by_dose(doses, mags), [10.0, 20.0, 15.0, 30.0])


def test_dose_ordering_accuracy_rejects_nonfinite():
    for bad in ([1.0, np.nan, 2.0], [1.0, np.inf, 2.0], [1.0, -np.inf, 2.0]):
        with pytest.raises(ValueError):
            M.dose_ordering_accuracy(bad)


def test_condition_magnitudes_rejects_nonfinite_output():
    cells, control = _synthetic_monotonic_cells()
    with pytest.raises(ValueError):
        M.condition_magnitudes(cells, control, lambda P, C: np.nan)


def test_is_ground_truth_monotonic():
    assert M.is_ground_truth_monotonic([1.0, 2.0, 3.0]) is True
    assert M.is_ground_truth_monotonic([1.0, 3.0, 2.0]) is False
    assert M.is_ground_truth_monotonic([1.0, 1.0, 2.0]) is False            # tie: not strict
    assert M.is_ground_truth_monotonic([1.0, 1.0, 2.0], "nondecreasing") is True
    assert M.is_ground_truth_monotonic([2.0, 1.0, 3.0], "nondecreasing") is False
    with pytest.raises(ValueError):
        M.is_ground_truth_monotonic([1.0, 2.0], criterion="bad")


# --------------------------------------------------------------------------- #
# Import hygiene: the metrics library must stay CPU-only / lightweight
# --------------------------------------------------------------------------- #
def test_metrics_import_is_lightweight():
    import sys
    for heavy in ("scanpy", "anndata", "torch", "datasets"):
        assert heavy not in sys.modules, f"{heavy} must not be imported by domo.metrics"
