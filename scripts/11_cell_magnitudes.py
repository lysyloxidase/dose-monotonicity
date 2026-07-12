#!/usr/bin/env python
"""Cell-level response magnitudes + monotonicity (resolves the DE noise floor).

Input : data/processed/tahoe_cells_pilot.h5ad  (from 10_download_cells.py)
        obs must have: drug, cell_line, cell_name, dose, is_control (bool).
        X = raw counts on a common gene set (var index = gene symbols).
Output: results/tahoe_cell_monotonicity.csv, results/figures/tahoe_cell_vs_de.png

For each (drug, cell_line) with all K doses + plate-matched DMSO control we
compute, with **equal-n cell subsampling across doses** (this removes the
cell-count noise floor that biased the DE path):
  - m_l2   = || CPM+log1p pseudobulk(dose) - pseudobulk(control) ||_2  (HVG)
  - m_edist= E-distance(perturbed cells, control cells) on PCA
then DOA/MVR/wMVR/rho, a cell-level bootstrap CI, and the positive-control
ceiling. Results are compared against the DE-path magnitude.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from domo import metrics as M  # noqa: E402
from domo import pseudobulk as PB  # noqa: E402
from domo.utils import get_logger, load_config, set_seeds  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def equal_n_subsample(arrays, control, rng, min_floor=30):
    """Subsample every dose's cells AND the control to the same n (the min),
    so per-dose magnitude noise is equalized -> ordering reflects biology."""
    n = min([len(a) for a in arrays] + [len(control)])
    if n < min_floor:
        return None, None, n
    sub = [a[rng.choice(len(a), n, replace=False)] for a in arrays]
    ctrl = control[rng.choice(len(control), n, replace=False)]
    return sub, ctrl, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--h5ad", default="data/processed/tahoe_cells_pilot.h5ad")
    ap.add_argument("--de-table", default="results/tahoe_gt_monotonicity.csv")
    ap.add_argument("--out", default="results/tahoe_cell_monotonicity.csv")
    args = ap.parse_args()

    cfg = load_config(args.config)
    log = get_logger("11_cell_magnitudes", cfg["paths"]["logs"], cfg["logging"]["level"])
    set_seeds(cfg["project"]["seed"])
    seed = cfg["project"]["seed"]
    doses = sorted(cfg["datasets"]["tahoe"]["doses_uM"])
    n_pcs = cfg["magnitude"]["edist"]["n_pcs"]
    n_hvg = cfg["preprocess"]["n_hvg"]
    n_boot = cfg["calibration"]["n_bootstrap"]
    alpha = cfg["calibration"]["ci_alpha"]

    import anndata as ad
    adata = ad.read_h5ad(args.h5ad)
    log.info("loaded %d cells x %d genes; cell lines=%s",
             adata.n_obs, adata.n_vars, sorted(adata.obs["cell_name"].unique()))
    obs = adata.obs
    X = adata.X
    X = np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)

    # common HVG across the loaded cells (top variable on log1p-normalized control)
    ctrl_mask = obs["is_control"].to_numpy(bool)
    norm_all = PB.normalize_cpm_log1p(X, cfg["preprocess"]["normalize_target_sum"])
    hvg_idx = PB.select_hvg(norm_all[ctrl_mask], n_hvg)
    log.info("HVG: %d genes", len(hvg_idx))

    rng = np.random.default_rng(seed)
    l2_fn = lambda P, C: M.l2_magnitude(  # noqa: E731
        PB.pseudobulk_mean(PB.normalize_cpm_log1p(P, cfg["preprocess"]["normalize_target_sum"])[:, hvg_idx])
        - PB.pseudobulk_mean(PB.normalize_cpm_log1p(C, cfg["preprocess"]["normalize_target_sum"])[:, hvg_idx]))
    edist_fn = lambda P, C: M.e_distance(  # noqa: E731
        PB.normalize_cpm_log1p(P, cfg["preprocess"]["normalize_target_sum"])[:, hvg_idx],
        PB.normalize_cpm_log1p(C, cfg["preprocess"]["normalize_target_sum"])[:, hvg_idx],
        n_pcs=n_pcs, max_cells=cfg["magnitude"]["edist"]["max_cells_per_condition"])

    rows = []
    for (drug, cell), g in obs[~ctrl_mask].groupby(["drug", "cell_name"]):
        # plate-matched control: DMSO cells on the same plate(s) as this condition
        plates = set(g["plate"].unique())
        cmask = ctrl_mask & obs["plate"].isin(plates).to_numpy()
        if cmask.sum() < 30:
            continue
        control = X[cmask]
        cells_by_dose = []
        ok = True
        for d in doses:
            dm = (~ctrl_mask) & (obs["drug"] == drug).to_numpy() & \
                 (obs["cell_name"] == cell).to_numpy() & np.isclose(obs["dose"].to_numpy(), d)
            if dm.sum() < 30:
                ok = False
                break
            cells_by_dose.append(X[dm])
        if not ok:
            continue

        sub, ctrl, n_used = equal_n_subsample(cells_by_dose, control, rng)
        if sub is None:
            continue
        m_l2 = M.condition_magnitudes(sub, ctrl, l2_fn)
        m_ed = M.condition_magnitudes(sub, ctrl, edist_fn)
        # cell-level bootstrap CI for wMVR on the E-distance magnitude
        bt = M.bootstrap_condition_metric(sub, ctrl, edist_fn, M.weighted_mvr,
                                          n_boot=n_boot, alpha=alpha, seed=seed)
        ceil = M.positive_control_ceiling(sub, ctrl, edist_fn, M.dose_ordering_accuracy,
                                          n_splits=10, seed=seed)
        rows.append(dict(
            drug=drug, cell_name=cell, n_cells_used=n_used,
            **{f"l2_{d}": m_l2[i] for i, d in enumerate(doses)},
            **{f"ed_{d}": m_ed[i] for i, d in enumerate(doses)},
            doa_l2=M.dose_ordering_accuracy(m_l2), wmvr_l2=M.weighted_mvr(m_l2),
            doa_ed=M.dose_ordering_accuracy(m_ed), wmvr_ed=M.weighted_mvr(m_ed),
            rho_ed=M.dose_spearman(m_ed),
            gt_monotonic_ed=M.is_ground_truth_monotonic(m_ed),
            wmvr_ed_cilow=bt.ci_low, wmvr_ed_cihigh=bt.ci_high,
            ceiling_doa=ceil.mean,
        ))

    res = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    if res.empty:
        log.warning("no complete conditions with >=30 cells/dose."); return

    log.info("wrote %d conditions -> %s", len(res), args.out)
    for cell, g in res.groupby("cell_name"):
        log.info("  %-10s n=%3d | E-dist: DOA=%.3f wMVR=%.3f %%mono=%.0f%% ceiling-DOA=%.2f | L2: DOA=%.3f",
                 cell, len(g), g["doa_ed"].mean(), g["wmvr_ed"].mean(),
                 100 * g["gt_monotonic_ed"].mean(), g["ceiling_doa"].mean(), g["doa_l2"].mean())

    # compare to DE path
    if Path(args.de_table).exists():
        de = pd.read_csv(args.de_table)[["drug", "cell_name", "doa", "wmvr"]].rename(
            columns={"doa": "doa_de", "wmvr": "wmvr_de"})
        merged = res.merge(de, on=["drug", "cell_name"], how="inner")
        if len(merged):
            fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
            for cell, g in merged.groupby("cell_name"):
                ax[0].scatter(g["doa_de"], g["doa_ed"], s=22, alpha=0.7, label=cell)
            ax[0].plot([0, 1], [0, 1], "k--", lw=1)
            ax[0].set(xlabel="DE-path DOA (noise-floor confounded)",
                      ylabel="cell-level E-distance DOA (equal-n)",
                      title="DE vs cell-level dose ordering"); ax[0].legend(fontsize=8)
            for cell, g in res.groupby("cell_name"):
                ax[1].scatter(g["doa_ed"], g["ceiling_doa"], s=22, alpha=0.7, label=cell)
            ax[1].plot([0, 1], [0, 1], "k--", lw=1)
            ax[1].set(xlabel="E-distance DOA", ylabel="positive-control ceiling DOA",
                      title="model vs achievable ceiling"); ax[1].legend(fontsize=8)
            fig.tight_layout()
            figp = Path(cfg["paths"]["figures"]) / "tahoe_cell_vs_de.png"
            fig.savefig(figp, dpi=130); plt.close(fig)
            log.info("cell-vs-DE figure -> %s", figp)


if __name__ == "__main__":
    main()
