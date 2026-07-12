"""Tests for domo.pseudobulk primitives (Stage 2)."""
import numpy as np
import pytest

from domo import pseudobulk as P


def test_parse_drugname_drugconc():
    assert P.parse_drugname_drugconc("[('Bestatin (hydrochloride)', 0.05, 'uM')]") == (
        "Bestatin (hydrochloride)", 0.05, "uM")
    assert P.parse_drugname_drugconc("[('DMSO_TF', 0.0, 'uM')]") == ("DMSO_TF", 0.0, "uM")
    assert P.parse_drugname_drugconc("garbage") == (None, None, None)
    # a combination (2 drugs) is not a single-agent condition -> rejected
    assert P.parse_drugname_drugconc("[('A', 1.0, 'uM'), ('B', 1.0, 'uM')]") == (None, None, None)


def test_build_token_index_drops_special_tokens():
    tokens = [1, 2, 3, 5, 100]  # 1,2 are special and must be dropped
    sorted_tokens, lookup = P.build_token_index(tokens)
    assert list(sorted_tokens) == [3, 5, 100]
    assert lookup[3] == 0 and lookup[5] == 1 and lookup[100] == 2


def test_cells_to_counts_decode_and_drop_specials():
    # gene set = tokens 3,5,7 -> columns 0,1,2
    _, lookup = P.build_token_index([3, 5, 7])
    genes = [np.array([1, 3, 5]), np.array([5, 7])]      # token 1 special
    expr = [np.array([-2.0, 4.0, 9.0]), np.array([3.0, 2.0])]
    X = P.cells_to_counts(genes, expr, lookup, n_genes=3)
    np.testing.assert_array_equal(X, [[4.0, 9.0, 0.0], [0.0, 3.0, 2.0]])  # -2.0 sentinel dropped


def test_normalize_cpm_log1p():
    counts = np.array([[1.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
    norm = P.normalize_cpm_log1p(counts, target_sum=1e4)
    # row 0: totals=4 -> scaled sums to 1e4 -> expm1 back sums to 1e4
    assert np.isclose(np.expm1(norm[0]).sum(), 1e4)
    assert np.all(norm[1] == 0.0)  # zero-count cell stays zero


def test_pseudobulk_and_delta():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    pb = P.pseudobulk_mean(X)
    np.testing.assert_allclose(pb, [2.0, 3.0])
    np.testing.assert_allclose(P.delta(pb, np.array([1.0, 1.0])), [1.0, 2.0])


def test_select_hvg_picks_most_variable():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 5))
    X[:, 2] *= 10.0  # gene 2 most variable
    hvg = P.select_hvg(X, n_hvg=2)
    assert 2 in hvg and len(hvg) == 2


def test_de_magnitude_ignores_nonfinite():
    v = np.array([3.0, 4.0, np.nan, np.inf])
    assert P.de_magnitude(v) == pytest.approx(5.0)  # sqrt(9+16), NaN/inf dropped
    assert P.de_magnitude([np.nan, np.nan]) == 0.0
