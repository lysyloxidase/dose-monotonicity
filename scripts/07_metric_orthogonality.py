#!/usr/bin/env python
"""Stage 8 / H1: is monotonicity (wMVR) orthogonal to accuracy (MSE / Pearson)?

H1 predicts monotonicity is a quality dimension only weakly correlated with the
usual accuracy metrics — so a model can be accurate yet break dose order (or vice
versa). We test this two ways:

1. Empirical: across conditions, for the predictive baselines (nearest_drug,
   train_mean), correlate per-condition wMVR of the prediction with its accuracy
   (scale-fit RMSE, an MSE stand-in; and shape Spearman, a Pearson-delta stand-in).
2. Controlled sweep: from each ground-truth magnitude sequence, generate many
   pseudo-model predictions spanning the (accuracy, monotonicity) plane, showing
   the two axes vary independently.

|rho| < 0.3 supports H1. Writes a figure + appends an H1 section to REPORT.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from domo import metrics as M  # noqa: E402
from domo.utils import get_logger, load_config, set_seeds  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GT_TABLES = {"tahoe": ("results/tahoe_gt_monotonicity.csv", "doses_uM"),
             "sciplex": ("results/sciplex_gt_monotonicity.csv", "doses_nM")}


def _mcols(df, doses):
    found = {}
    for c in df.columns:
        if c.startswith("m_"):
            try:
                found[float(c[2:])] = c
            except ValueError:
                pass
    return [found[d] for d in doses if d in found]


def controlled_sweep(mags, rng, n_per=6):
    """For each true magnitude vector, emit pseudo-predictions spanning the plane:
    blend of true / shuffled / noise at varying strength -> varied (rmse, wMVR)."""
    rows = []
    K = mags.shape[1]
    for m_gt in mags:
        norm = np.linalg.norm(m_gt) or 1.0
        for _ in range(n_per):
            w = rng.random()                       # true-signal weight
            noise = rng.normal(0, 0.5 * norm / np.sqrt(K), K)
            base = w * m_gt + (1 - w) * m_gt[rng.permutation(K)]  # blend true & shuffled
            pred = base + noise
            alpha = (pred @ m_gt) / (pred @ pred) if pred @ pred > 0 else 0.0
            rmse = np.linalg.norm(alpha * pred - m_gt) / norm
            rows.append((M.weighted_mvr(pred), float(rmse)))
    return np.array(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--per-cond", default="results/baseline_per_condition.csv")
    ap.add_argument("--out-fig", default="results/figures/h1_orthogonality.png")
    ap.add_argument("--out", default="results/h1_summary.csv")
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger("07_orthogonality", cfg["paths"]["logs"], cfg["logging"]["level"])
    set_seeds(cfg["project"]["seed"])
    rng = np.random.default_rng(cfg["project"]["seed"])

    pc = pd.read_csv(args.per_cond)
    pred = pc[pc["baseline"].isin(["nearest_drug", "train_mean"])].copy()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    lines = []
    for ax, ds in zip(axes, ["sciplex", "tahoe"]):
        g = pred[pred["dataset"] == ds]
        emp_rho = spearmanr(g["wmvr"], g["rmse"]).correlation if len(g) > 5 else float("nan")
        emp_rho_shape = spearmanr(g["wmvr"], g["shape_agree"]).correlation if len(g) > 5 else float("nan")
        # controlled sweep
        tbl, dose_key = GT_TABLES[ds]
        doses = sorted(float(x) for x in cfg["datasets"][ds][dose_key])
        if Path(tbl).exists():
            df = pd.read_csv(tbl); mags = df[_mcols(df, doses)].dropna().to_numpy(float)
            sweep = controlled_sweep(mags[: min(len(mags), 400)], rng)
            sweep_rho = spearmanr(sweep[:, 0], sweep[:, 1]).correlation
            ax.scatter(sweep[:, 1], sweep[:, 0], s=6, alpha=0.15, color="0.6", label="pseudo-model sweep")
        else:
            sweep_rho = float("nan")
        ax.scatter(g["rmse"], g["wmvr"], s=16, alpha=0.6, color="C3", label="baseline predictions")
        ax.set(xlabel="accuracy error (scale-fit RMSE)", ylabel="wMVR (dose-order violation)",
               title=f"{ds}:  Spearman(wMVR, RMSE) = {emp_rho:+.2f}")
        ax.legend(fontsize=8)
        lines.append((ds, emp_rho, emp_rho_shape, sweep_rho, len(g)))
        log.info("%s: empirical Spearman(wMVR,RMSE)=%.2f  (shape)=%.2f  sweep=%.2f  n=%d",
                 ds, emp_rho, emp_rho_shape, sweep_rho, len(g))
    fig.tight_layout()
    Path(args.out_fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_fig, dpi=130); plt.close(fig)

    out = pd.DataFrame(lines, columns=["dataset", "spearman_wmvr_rmse",
                                       "spearman_wmvr_shape", "sweep_spearman", "n"])
    out.to_csv(args.out, index=False)
    verdict = bool((out["spearman_wmvr_rmse"].abs() < 0.3).all())
    log.info("H1 %s; wrote %s", "SUPPORTED" if verdict else "mixed", args.out)


if __name__ == "__main__":
    main()
