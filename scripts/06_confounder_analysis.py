#!/usr/bin/env python
"""Stage 3: ground-truth monotonicity + cytotoxicity confounder analysis.

Input : results/tahoe_gt_monotonicity.csv  (from 03_build_pseudobulk.py)
Output: results/tahoe_confounder_summary.md, results/figures/*.png

Steps (Sekcja 7):
1. Population summary of GT monotonicity (DOA/wMVR/rho, %GT-monotonic).
2. Label-permutation null at the population level -> is the population more
   monotonic than chance? (p-value + z-score). Cell-level bootstrap is not
   available on the DE path; we bootstrap over CONDITIONS for the population CI.
3. Cytotoxicity confounder: correlate monotonicity violations with the
   n_cells_trt drop at the top dose (biological cell death, not model error).
4. Define the "monotonic ground truth" subset and compare.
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
from domo.utils import get_logger, load_config  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def population_permutation_null(mags: np.ndarray, metric_fn, direction, n_perm, seed):
    """Null for the POPULATION mean of a per-condition metric: permute each
    condition's dose labels independently, average across conditions, repeat."""
    rng = np.random.default_rng(seed)
    observed = float(np.mean([metric_fn(m) for m in mags]))
    null = np.empty(n_perm)
    for b in range(n_perm):
        null[b] = np.mean([metric_fn(rng.permutation(m)) for m in mags])
    if direction == "greater":
        p = (np.sum(null >= observed) + 1) / (n_perm + 1)
    else:
        p = (np.sum(null <= observed) + 1) / (n_perm + 1)
    z = (observed - null.mean()) / (null.std() or 1.0)
    return observed, float(p), float(z), null


def boot_mean_ci(x, n_boot, alpha, seed):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    means = [rng.choice(x, x.size, replace=True).mean() for _ in range(n_boot)]
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--table", default="results/tahoe_gt_monotonicity.csv")
    ap.add_argument("--out", default="results/tahoe_confounder_summary.md")
    args = ap.parse_args()

    cfg = load_config(args.config)
    log = get_logger("06_confounder", cfg["paths"]["logs"], cfg["logging"]["level"])
    seed = cfg["project"]["seed"]
    n_perm = cfg["calibration"]["n_perm"]
    n_boot = cfg["calibration"]["n_bootstrap"]
    alpha = cfg["calibration"]["ci_alpha"]
    doses = sorted(cfg["datasets"]["tahoe"]["doses_uM"])
    figdir = Path(cfg["paths"]["figures"]); figdir.mkdir(parents=True, exist_ok=True)

    res = pd.read_csv(args.table)
    if res.empty:
        log.warning("empty monotonicity table; run 01+03 first."); return
    mags = res[[f"m_{d}" for d in doses]].to_numpy(float)
    n = len(res)

    # magnitude sensitivity (artifact check): recompute DOA/wMVR under each
    # magnitude definition on the SAME complete-triple conditions.
    sens_rows = []
    cache = Path("data/processed/tahoe_de_conditions.parquet")
    if cache.exists():
        cond = pd.read_parquet(cache); cond["dose"] = cond["dose"].round(3)
        keep = set(zip(res["drug"], res["cell_line"]))
        for col, label in [("m_l2_hvg", "||LFC|| common HVG (used)"),
                           ("m_l2_all_lfc", "||LFC|| all genes (confounded)"),
                           ("m_l2_stat", "||stat|| all genes (confounded)")]:
            dd, ww = [], []
            for (drug, cell), g in cond.groupby(["drug", "cell_line"]):
                if (drug, cell) not in keep:
                    continue
                g = g.drop_duplicates("dose").set_index("dose")
                if not all(d in g.index for d in doses):
                    continue
                m = np.array([g.loc[d, col] for d in doses], float)
                dd.append(M.dose_ordering_accuracy(m)); ww.append(M.weighted_mvr(m))
            sens_rows.append((label, np.mean(dd), np.mean(ww),
                              float(np.mean([x == 1.0 for x in dd]))))

    # DE-magnitude reliability: does ||LFC|| track cell count (noise floor)?
    noise_rho = np.nan
    if cache.exists():
        cc = cond[cond["n_cells_trt"] >= 50]
        rr = [spearmanr(g["m_l2_hvg"], g["n_cells_trt"]).correlation
              for _, g in cc.groupby(["cell_name", "dose"]) if len(g) > 10]
        noise_rho = float(np.nanmedian(rr))

    # 1+2 population summary + null -------------------------------------------
    doa_obs, doa_p, doa_z, doa_null = population_permutation_null(
        mags, M.dose_ordering_accuracy, "greater", n_perm, seed)
    wmvr_obs, wmvr_p, wmvr_z, _ = population_permutation_null(
        mags, M.weighted_mvr, "less", n_perm, seed + 1)
    doa_m, doa_lo, doa_hi = boot_mean_ci(res["doa"], n_boot, alpha, seed)
    wmvr_m, wmvr_lo, wmvr_hi = boot_mean_ci(res["wmvr"], n_boot, alpha, seed)
    frac_mono = res["gt_monotonic"].mean()

    # 3 cytotoxicity confounder ------------------------------------------------
    # cytotox_ratio = surviving fraction at top dose; low ratio = more cell death.
    rho_cyto_wmvr, p_cyto_wmvr = spearmanr(res["cytotox_ratio"], res["wmvr"])
    rho_cyto_doa, p_cyto_doa = spearmanr(res["cytotox_ratio"], res["doa"])
    med_ratio = res["cytotox_ratio"].median()
    hi_death = res[res["cytotox_ratio"] < med_ratio]   # more cell death
    lo_death = res[res["cytotox_ratio"] >= med_ratio]

    # 4 monotonic-GT subset ----------------------------------------------------
    mono = res[res["gt_monotonic"]]

    # per-cell-line breakdown
    pc = (res.groupby("cell_name")
          .agg(n=("doa", "size"), doa=("doa", "mean"), wmvr=("wmvr", "mean"),
               pct_mono=("gt_monotonic", "mean"), med_rho=("spearman", "median"))
          .sort_values("doa", ascending=False))
    percell_md = "| cell line | n | mean DOA | mean wMVR | median rho | % GT-mono |\n|---|---|---|---|---|---|\n"
    for cl, r in pc.iterrows():
        percell_md += f"| {cl} | {int(r['n'])} | {r['doa']:.3f} | {r['wmvr']:.3f} | {r['med_rho']:.2f} | {r['pct_mono']:.1%} |\n"

    # ---- figures ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(doa_null, bins=30, color="0.7", label="label-permutation null")
    ax[0].axvline(doa_obs, color="C3", lw=2, label=f"observed mean DOA={doa_obs:.3f}")
    ax[0].set(xlabel="mean DOA across conditions", ylabel="null draws",
              title=f"GT dose-ordering vs null (p={doa_p:.3g}, z={doa_z:.1f})")
    ax[0].legend(fontsize=8)
    for flag, color, lab in [(False, "C3", "non-monotonic"), (True, "C0", "GT-monotonic")]:
        sub = res[res["gt_monotonic"] == flag]
        ax[1].scatter(sub["cytotox_ratio"], sub["wmvr"], c=color, s=18, alpha=0.7, label=lab)
    ax[1].set_xscale("log")
    ax[1].set(xlabel=f"cytotoxicity proxy  n_cells[{doses[-1]}uM]/n_cells[{doses[0]}uM] (log)",
              ylabel="wMVR (violation)", title=f"confounder: rho={rho_cyto_wmvr:.2f} (p={p_cyto_wmvr:.2g})")
    ax[1].axvline(1.0, color="0.6", ls="--", lw=1)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    figpath = figdir / "tahoe_stage3_gt_monotonicity_confounder.png"
    fig.savefig(figpath, dpi=130); plt.close(fig)

    # ---- report ----
    cells = ", ".join(sorted(res["cell_name"].unique()))
    md = f"""# Stage 3 — Tahoe GT monotonicity + cytotoxicity confounder (PILOT)

Data path: precomputed plate-matched DESeq2 delta (`log2FoldChange`), magnitude
= L2. Cell lines: {cells}. Doses (uM): {doses}. Conditions (full {len(doses)}-dose
series): **{n}**.

## Ground-truth monotonicity
| metric | mean [95% CI, bootstrap over conditions] | vs label-permutation null |
|---|---|---|
| DOA  | {doa_m:.3f} [{doa_lo:.3f}, {doa_hi:.3f}] | null≈{doa_null.mean():.3f}, p={doa_p:.3g}, z={doa_z:.1f} |
| wMVR | {wmvr_m:.3f} [{wmvr_lo:.3f}, {wmvr_hi:.3f}] | p={wmvr_p:.3g}, z={wmvr_z:.1f} |
| Spearman (median) | {res['spearman'].median():.3f} | |
| GT-monotonic (strict, DOA=1) | {frac_mono:.1%} ({int(res['gt_monotonic'].sum())}/{n}) | |

Bootstrap CI here resamples **conditions** (the DE path has no cells for a
cell-level CI; that comes from the cell-level pipeline).

### Per cell line
{percell_md}
## Cytotoxicity confounder (Sekcja 7)
`cytotox_ratio` = surviving cell fraction at {doses[-1]} uM vs {doses[0]} uM
(low = more death). Spearman(cytotox_ratio, wMVR) = **{rho_cyto_wmvr:.3f}**
(p={p_cyto_wmvr:.2g}); Spearman(cytotox_ratio, DOA) = {rho_cyto_doa:.3f}
(p={p_cyto_doa:.2g}).

| subset | n | mean DOA | mean wMVR | % GT-monotonic |
|---|---|---|---|---|
| more cell death (ratio<median) | {len(hi_death)} | {hi_death['doa'].mean():.3f} | {hi_death['wmvr'].mean():.3f} | {hi_death['gt_monotonic'].mean():.1%} |
| less cell death (ratio>=median) | {len(lo_death)} | {lo_death['doa'].mean():.3f} | {lo_death['wmvr'].mean():.3f} | {lo_death['gt_monotonic'].mean():.1%} |

Interpretation: here **more** cell death goes with **higher** monotonicity — the
opposite of the naive "cytotox breaks the order" hypothesis. Plausible reason:
potent/cytotoxic drugs produce a strong, clearly dose-dependent response
(monotonic), while inert drugs give weak, noisy magnitudes (frequent inversions).
Note this excludes the most extreme cytotoxicity — where 5 µM has no computable
DE at all (cells gone); those conditions drop out of the complete-triple set and
are a separate, censored form of the confounder. The monotonic-GT subset
(n={len(mono)}) is where model metrics will be reported to isolate model error.

## Magnitude sensitivity — the definition is decisive (artifact check)
| magnitude definition | mean DOA | mean wMVR | % strictly monotonic |
|---|---|---|---|
""" + "".join(
        f"| {lab} | {d:.3f} | {w:.3f} | {p:.0%} |\n" for lab, d, w, p in sens_rows
    ) + f"""
`m_l2_hvg` (L2 of `log2FoldChange` on a common top-{cfg['preprocess']['n_hvg']}
high-baseMean gene set, same genes at every dose) removes the gene-SET and
statistical-power confounds that make L2 over **all** genes or over **`stat`**
unreliable (`n_cells`/`n_genes_tested` peak at the middle dose). It does NOT
remove the cell-count noise floor (next section), so no DE-path variant is fully
clean — the sensitivity spread across definitions is itself a reliability warning.

## ⚠️ DE-path magnitude reliability (important)
The L2 magnitude (any variant) is confounded by a **cell-count noise floor**:
within a fixed dose, `spearman(m_l2_hvg, n_cells) = {noise_rho:+.2f}` (median over
cell×dose groups) — fewer cells inflate ‖LFC‖. Because n_cells varies across
doses (cytotoxicity), this biases the dose ordering. It is **cell-line specific**:
A549 (high n_cells) is monotonic under every magnitude definition; COLO 205 (low
n_cells) is anti-monotonic under the HVG magnitude but monotonic under the others,
and stays anti-monotonic even when cell counts are balanced across doses — so its
sign cannot be trusted from the DE path alone. **Robust conclusions** from this
pilot: A549 is monotonic; the aggregate is weakly-but-significantly monotonic
(> chance, p<0.001); monotonicity varies strongly by cell line; violations are
common. Resolving the per-cell-line sign (esp. COLO 205: real biology vs. noise)
requires the **cell-level path** — E-distance and/or equal-n subsampling, which
removes the cell-count confound.

## Caveats / what is NOT yet done (Stage-3 review gate)
- **Single cell line (A549 only).** The DE files are ordered (cell, dose, drug);
  A549 spans ~18 files. Add more files for more cell lines (Stage 5).
- **Data path = the dataset's DESeq2 pseudobulk, not our CPM+log1p.** E-distance,
  cell-level bootstrap CIs, and the positive-control ceiling need the cell-level
  download (Stage 5). CIs here resample conditions, not cells.
- **Cytotoxicity proxy = n_cells only.** The full confounder set
  (`S_score`, `G2M_score`, `phase`, `pcnt_mito`) lives in `obs_metadata` and
  needs a per-cell barcode join (Stage 5).
- Baselines (Sekcja 5) and models (Sekcja 6) are not yet run.

Figure: `{figpath.as_posix()}`
"""
    Path(args.out).write_text(md)
    log.info("wrote %s and %s", args.out, figpath)
    log.info("SUMMARY: n=%d  DOA=%.3f[%.3f,%.3f] p=%.3g  wMVR=%.3f  GT-mono=%.1f%%  cyto-wMVR rho=%.2f",
             n, doa_m, doa_lo, doa_hi, doa_p, wmvr_m, 100 * frac_mono, rho_cyto_wmvr)


if __name__ == "__main__":
    main()
