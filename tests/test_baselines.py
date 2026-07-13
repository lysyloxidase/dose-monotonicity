"""Tests for domo.baselines (Stage 4)."""
import numpy as np
import pytest

from domo import baselines as B
from domo import metrics as M


def test_control_is_flat():
    m = B.control_nochange([10, 100, 1000, 10000])
    assert np.all(m == 0.0)
    assert M.dose_ordering_accuracy(m) == 0.5 and M.weighted_mvr(m) == 0.0


def test_log_dose_is_perfectly_monotone():
    doses = [0.05, 0.5, 5.0]
    m = B.log_dose(doses, dose_ref=0.05)
    assert np.all(np.diff(m) > 0)                       # strictly increasing
    assert M.dose_ordering_accuracy(m) == 1.0 and M.weighted_mvr(m) == 0.0
    assert m[0] == pytest.approx(0.0)                   # log(x_ref/x_ref)=0


def test_linear_dose_is_monotone():
    m = B.linear_dose([10, 100, 1000, 10000])
    assert M.dose_ordering_accuracy(m) == 1.0


def test_permute_preserves_values_and_is_seeded():
    m = [1.0, 2.0, 3.0, 9.0]
    a = B.permute_dose(m, np.random.default_rng(0))
    b = B.permute_dose(m, np.random.default_rng(0))
    assert sorted(a) == sorted(m)          # same multiset
    np.testing.assert_array_equal(a, b)    # seeded -> reproducible


def test_train_mean_averages_per_dose():
    train = np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 9.0]])
    np.testing.assert_allclose(B.train_mean(train), [2.0, 3.0, 6.0])


def test_nearest_transfer_picks_most_similar_with_fallback():
    train = np.array([[1.0, 2.0, 3.0], [9.0, 8.0, 7.0]])
    sim = [0.0, 1.0]
    np.testing.assert_array_equal(B.nearest_transfer(sim, train), [9.0, 8.0, 7.0])
    # all-zero similarity -> fallback
    fb = np.array([5.0, 5.0, 5.0])
    np.testing.assert_array_equal(B.nearest_transfer([0.0, 0.0], train, fallback=fb), fb)
