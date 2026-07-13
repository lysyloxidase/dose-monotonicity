"""Model adapters + a CPU learned dose-response model (Sekcja 6).

Common interface: given (drug, cell_line, dose) predict the response — here at the
*magnitude* level (what the monotonicity metrics consume). Real virtual-cell
models (STATE / chemCPA / CPA) predict the full delta and need a GPU + a
checkpoint; their adapters are stubbed with the interface so they plug into the
same evaluation harness once available.

:class:`LearnedMagnitudeModel` is a genuine learned model that runs on CPU: a
gradient-boosted regressor predicting response magnitude from (cell_line, MoA,
log10 dose). It is a stand-in for the full virtual-cell models — not to claim it
IS one, but to actually exercise H2 (does a learned model beat the trivial
log-dose baseline on dose ordering?) without a GPU.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


class ModelAdapter:
    """Interface: predict a per-dose magnitude sequence for one condition."""

    def predict_magnitudes(self, drug: str, cell_line: str, doses: Sequence[float]) -> np.ndarray:
        raise NotImplementedError


class LearnedMagnitudeModel(ModelAdapter):
    """Gradient-boosted magnitude regressor, trained leave-drug-out.

    Features: cell_line (categorical), MoA/target label (categorical), log10(dose).
    Target: response magnitude. Categorical features use sklearn's native support.
    """

    def __init__(self, seed: int = 0, max_iter: int = 300, learning_rate: float = 0.05):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.model = HistGradientBoostingRegressor(
            max_iter=max_iter, learning_rate=learning_rate,
            categorical_features=[0, 1], random_state=seed)
        self._fitted = False

    @staticmethod
    def design(cell_line, moa, dose) -> np.ndarray:
        """Rows of [cell_line, moa, log10(dose)] as an object array (cols 0,1 categorical)."""
        cell_line = np.asarray(cell_line, dtype=object)
        moa = np.asarray(moa, dtype=object)
        logd = np.log10(np.asarray(dose, dtype=float))
        return np.column_stack([cell_line, moa, logd])

    def fit(self, cell_line, moa, dose, magnitude):
        X = self.design(cell_line, moa, dose)
        self.model.fit(X, np.asarray(magnitude, dtype=float))
        self._fitted = True
        return self

    def predict(self, cell_line, moa, dose) -> np.ndarray:
        return self.model.predict(self.design(cell_line, moa, dose))


def evaluate_leave_drug_out(df: pd.DataFrame, doses: Sequence[float], seed: int = 0):
    """Leave-one-drug-out predictions of the per-dose magnitude for every
    (drug, cell_line).

    ``df`` must have columns: drug, cell_line, moa, dose, magnitude (long form,
    one row per (drug, cell_line, dose)). Returns a wide DataFrame with the
    predicted magnitude sequence per (drug, cell_line).
    """
    doses = list(doses)
    preds = []
    drugs = df["drug"].unique()
    for held in drugs:
        train = df[df["drug"] != held]
        test = df[df["drug"] == held]
        m = LearnedMagnitudeModel(seed=seed).fit(
            train["cell_line"], train["moa"], train["dose"], train["magnitude"])
        yhat = m.predict(test["cell_line"], test["moa"], test["dose"])
        t = test.copy(); t["pred"] = yhat
        for (drug, cell), g in t.groupby(["drug", "cell_line"]):
            g = g.set_index("dose")
            if not all(d in g.index for d in doses):
                continue
            preds.append(dict(drug=drug, cell_line=cell,
                              **{f"pred_{d:g}": float(g.loc[d, "pred"]) for d in doses},
                              **{f"true_{d:g}": float(g.loc[d, "magnitude"]) for d in doses}))
    return pd.DataFrame(preds)


class StateAdapter(ModelAdapter):
    """STATE (Arc Institute) — pretrained checkpoint inference. GPU required."""

    def predict_magnitudes(self, drug, cell_line, doses):
        raise NotImplementedError(
            "STATE needs a GPU + pretrained checkpoint (github.com/ArcInstitute/state). "
            "Wire predicted deltas -> ||delta|| here to plug into the eval harness.")


class ChemCPAAdapter(ModelAdapter):
    """chemCPA — fine-tune on Sci-Plex/Tahoe. GPU required."""

    def predict_magnitudes(self, drug, cell_line, doses):
        raise NotImplementedError("chemCPA needs a GPU fine-tune; see Sekcja 6.")
