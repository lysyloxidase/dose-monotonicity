"""Tests for domo.models (Stage 7)."""
import numpy as np
import pandas as pd
import pytest

from domo import models as MO


def test_design_matrix_shape_and_logdose():
    X = MO.LearnedMagnitudeModel.design(["A549", "K562"], ["EGFR", "MEK"], [10.0, 1000.0])
    assert X.shape == (2, 3)
    assert np.isclose(float(X[0, 2]), 1.0) and np.isclose(float(X[1, 2]), 3.0)  # log10


def _toy(seed=0, n_drugs=12):
    """Synthetic dose-response: magnitude increases with log dose, per MoA."""
    rng = np.random.default_rng(seed)
    doses = [10.0, 100.0, 1000.0, 10000.0]
    rows = []
    for d in range(n_drugs):
        moa = f"moa{d % 3}"
        slope = 1.0 + (d % 3)
        for cell in ["A549", "K562"]:
            for x in doses:
                rows.append(dict(drug=f"drug{d}", cell_line=cell, moa=moa, dose=x,
                                 magnitude=slope * np.log10(x) + rng.normal(0, 0.1)))
    return pd.DataFrame(rows), doses


def test_fit_predict_learns_dose_trend():
    df, doses = _toy()
    m = MO.LearnedMagnitudeModel(seed=0).fit(df["cell_line"], df["moa"], df["dose"], df["magnitude"])
    # prediction should increase across ascending doses for a held cell/moa
    pred = m.predict(["A549"] * 4, ["moa0"] * 4, doses)
    assert pred[0] < pred[-1]


def test_evaluate_leave_drug_out_columns_and_determinism():
    df, doses = _toy()
    a = MO.evaluate_leave_drug_out(df, doses, seed=0)
    b = MO.evaluate_leave_drug_out(df, doses, seed=0)
    assert {"drug", "cell_line", "pred_10", "true_10", "pred_10000"} <= set(a.columns)
    assert len(a) == df["drug"].nunique() * df["cell_line"].nunique()
    pd.testing.assert_frame_equal(a, b)  # seeded -> reproducible


def test_state_adapter_is_stubbed():
    with pytest.raises(NotImplementedError):
        MO.StateAdapter().predict_magnitudes("d", "A549", [10, 100])
