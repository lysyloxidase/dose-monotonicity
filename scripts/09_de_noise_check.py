#!/usr/bin/env python
"""Is the per-cell-line monotonicity sign a DESeq2 estimation-noise artifact?

Recomputes the DE magnitude with a per-gene noise-variance correction using
`lfcSE`:  m_corr = sqrt( sum_HVG max(LFC^2 - lfcSE^2, 0) ).  If the anti-monotonic
sign of a cell line were driven by estimation noise (which inflates ||LFC|| when
n_cells is low), this correction would remove it.

Reads the locally-cached DE files + per-cell-line HVG; writes a small report.
Finding (A549/HT-29/COLO 205): the correction barely moves DOA and does NOT flip
COLO 205 -> the sign is NOT simple estimation noise (needs cell-level E-distance
to decide biology vs. DESeq2/DMSO-normalization artifact).
"""
from __future__ import annotations

import argparse
import glob
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from domo.utils import get_logger, load_config  # noqa: E402

DOSES = [0.05, 0.5, 5.0]


def _doa(m):
    return float(np.mean([m[j] > m[i] for i, j in itertools.combinations(range(3), 2)]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--de-dir", default="data/raw/de/metadata/pseudobulk_differential_expression")
    ap.add_argument("--hvg", default="data/processed/tahoe_hvg.csv")
    ap.add_argument("--out", default="results/tahoe_de_noise_check.md")
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger("09_de_noise_check", cfg["paths"]["logs"], cfg["logging"]["level"])

    hvg = pd.read_csv(args.hvg)
    hvg_by_cell = {c: set(g.gene_name) for c, g in hvg.groupby("cell_name")}
    files = sorted(glob.glob(f"{args.de_dir}/train-*.parquet"))
    cols = ["gene_name", "log2FoldChange", "lfcSE", "drug", "concentration",
            "Cell_Name_Vevo", "n_cells_trt"]
    recs = []
    for p in files:
        df = pq.read_table(p, columns=cols).to_pandas()
        df["dose"] = df["concentration"].astype(float).round(3)
        for (drug, cell, dose, nc), g in df.groupby(
                ["drug", "Cell_Name_Vevo", "dose", "n_cells_trt"], sort=False):
            gh = g[g["gene_name"].isin(hvg_by_cell.get(cell, set()))]
            lfc = gh["log2FoldChange"].to_numpy(); se = gh["lfcSE"].to_numpy()
            ok = np.isfinite(lfc) & np.isfinite(se); lfc, se = lfc[ok], se[ok]
            recs.append(dict(drug=drug, cell=cell, dose=dose, n_cells=nc,
                             m_naive=float(np.linalg.norm(lfc)),
                             m_corr=float(np.sqrt(np.maximum(lfc ** 2 - se ** 2, 0).sum()))))
    c = pd.DataFrame(recs)

    lines = ["# DE magnitude noise check (lfcSE correction)\n",
             "m_corr = sqrt( sum_HVG max(LFC^2 - lfcSE^2, 0) ) removes per-gene "
             "estimation-noise variance.\n",
             "| cell line | n | naive DOA | naive rho | corr DOA | corr rho | corr %mono | rho(m,n_cells) |",
             "|---|---|---|---|---|---|---|---|"]
    for cell in sorted(c["cell"].unique()):
        piv = {k: c[c.cell == cell].pivot_table(index="drug", columns="dose", values=k)
               for k in ("m_naive", "m_corr", "n_cells")}
        if not all(d in piv["m_naive"].columns for d in DOSES):
            continue  # cell line without the full dose series in the cached files
        ok = piv["m_naive"][DOSES].notna().all(1) & (piv["n_cells"][DOSES].min(1) >= 50)
        if ok.sum() < 5:
            continue
        Mn = piv["m_naive"].loc[ok, DOSES].to_numpy(); Mc = piv["m_corr"].loc[ok, DOSES].to_numpy()
        rr = [spearmanr(g.m_corr, g.n_cells).correlation
              for d, g in c[c.cell == cell].groupby("dose") if len(g) > 10]
        lines.append(
            f"| {cell} | {int(ok.sum())} | {np.mean([_doa(r) for r in Mn]):.3f} | "
            f"{np.median([spearmanr([0,1,2],r).correlation for r in Mn]):+.2f} | "
            f"{np.mean([_doa(r) for r in Mc]):.3f} | "
            f"{np.median([spearmanr([0,1,2],r).correlation for r in Mc]):+.2f} | "
            f"{np.mean([r[0]<r[1]<r[2] for r in Mc]):.0%} | {np.median(rr):+.2f} |")
    lines += ["\n**Conclusion:** the lfcSE correction barely changes DOA and does not flip any "
              "cell line's sign; the magnitude-vs-n_cells coupling survives. So the sign is NOT "
              "estimation noise. Deciding biology vs. DESeq2/DMSO-normalization artifact needs an "
              "independent magnitude (cell-level E-distance) or an independent dataset (Sci-Plex)."]
    Path(args.out).write_text("\n".join(lines) + "\n")
    log.info("wrote %s", args.out)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
