#!/usr/bin/env python
"""Stage 2 (primary path): fetch Tahoe-100M plate-matched DE and cache
condition-level response magnitudes.

We use the dataset's own precomputed differential expression
(`metadata/pseudobulk_differential_expression/`), a plate-matched DESeq2 delta
(log2FoldChange vs same-plate DMSO) per (drug, cell_line, concentration). Each
file is one (cell_line, dose) block of ~90 drugs; each condition covers ~62k
genes. See results/DATA_NOTES.md.

MAGNITUDE (critical). The response magnitude is `m_l2_hvg = ||log2FoldChange||_2`
restricted to a **common set of high-expression genes (HVG, top-`n_hvg` by mean
`baseMean`)**, evaluated on the SAME genes at every dose. This matches the
brief's "L2 of delta on a common HVG set". Do NOT use L2 over all genes or over
`stat`: those are confounded by statistical power (n_cells / n_genes_tested,
which peak at the middle dose) and give spuriously anti-monotonic results. We
also store the confounded variants (`m_l2_all_lfc`, `m_l2_stat`) as diagnostics.

Output: data/processed/tahoe_de_conditions.parquet + data/processed/tahoe_hvg.csv.

Usage:
    python scripts/01_download_tahoe.py --start 0 --end 10
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from domo.utils import get_logger, load_config  # noqa: E402

REPO = "tahoebio/Tahoe-100M"
DE_TEMPLATE = "metadata/pseudobulk_differential_expression/train-{i:05d}-of-01026.parquet"
GROUP_KEYS = ["drug", "Cell_ID_Cellosaur", "Cell_Name_Vevo", "concentration",
              "plate", "n_cells_trt", "n_cells_ctrl"]


def _l2_finite(v: np.ndarray) -> float:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.linalg.norm(v))


def build_hvg_per_cell(paths, n_hvg: int, log) -> dict:
    """Per-cell-line common HVG = top-n_hvg genes by mean baseMean *within that
    cell line*. Using the cell line's own high-expression genes avoids diluting
    the magnitude with genes that are off in that line. The same HVG set is used
    at every dose of a condition, so the dose comparison stays fair."""
    acc = {}  # cell_name -> {"tot": Series, "cnt": Series}
    for p in paths:
        t = pq.read_table(p, columns=["Cell_Name_Vevo", "gene_name", "baseMean"]).to_pandas()
        for cname, tc in t.groupby("Cell_Name_Vevo"):
            s = tc.groupby("gene_name")["baseMean"].sum()
            c = tc.groupby("gene_name")["baseMean"].count()
            if cname not in acc:
                acc[cname] = {"tot": s, "cnt": c}
            else:
                acc[cname]["tot"] = acc[cname]["tot"].add(s, fill_value=0)
                acc[cname]["cnt"] = acc[cname]["cnt"].add(c, fill_value=0)
    hvg_by_cell = {}
    for cname, d in acc.items():
        mean_bm = (d["tot"] / d["cnt"]).sort_values(ascending=False)
        hvg_by_cell[cname] = set(mean_bm.head(n_hvg).index)
    log.info("selected top-%d HVG per cell line for %d cell lines: %s",
             n_hvg, len(hvg_by_cell), sorted(hvg_by_cell)[:8])
    return hvg_by_cell


def extract_conditions(path: str, hvg_by_cell: dict) -> pd.DataFrame:
    df = pq.read_table(path, columns=["gene_name", "log2FoldChange", "stat", *GROUP_KEYS]).to_pandas()
    df["concentration"] = df["concentration"].astype(float).round(3)
    recs = []
    for key, g in df.groupby(GROUP_KEYS, sort=False):
        drug, cell, cname, conc, plate, nct, ncc = key
        gh = g[g["gene_name"].isin(hvg_by_cell.get(cname, set()))]
        recs.append(dict(
            drug=drug, cell_line=cell, cell_name=cname, dose=conc, plate=str(plate),
            n_cells_trt=int(nct), n_cells_ctrl=int(ncc),
            n_genes_tested=int(np.isfinite(g["log2FoldChange"]).sum()),
            n_hvg_finite=int(np.isfinite(gh["log2FoldChange"]).sum()),
            m_l2_hvg=_l2_finite(gh["log2FoldChange"].to_numpy()),        # PRIMARY
            m_l2_all_lfc=_l2_finite(g["log2FoldChange"].to_numpy()),     # diagnostic (confounded)
            m_l2_stat=_l2_finite(g["stat"].to_numpy()),                  # diagnostic (confounded)
        ))
    return pd.DataFrame(recs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10)
    ap.add_argument("--out", default="data/processed/tahoe_de_conditions.parquet")
    ap.add_argument("--hvg-out", default="data/processed/tahoe_hvg.csv")
    ap.add_argument("--raw-dir", default="data/raw/de")
    args = ap.parse_args()

    cfg = load_config(args.config)
    log = get_logger("01_download_tahoe", cfg["paths"]["logs"], cfg["logging"]["level"])
    n_hvg = cfg["preprocess"]["n_hvg"]
    from huggingface_hub import hf_hub_download

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    paths = []
    for i in range(args.start, args.end):
        log.info("downloading DE file %d ...", i)
        paths.append(hf_hub_download(REPO, DE_TEMPLATE.format(i=i), repo_type="dataset",
                                     local_dir=args.raw_dir))
    log.info("have %d DE files [%.0fs]; building per-cell-line HVG ...", len(paths), time.time() - t0)

    hvg_by_cell = build_hvg_per_cell(paths, n_hvg, log)
    pd.DataFrame([(c, g) for c, gs in hvg_by_cell.items() for g in gs],
                 columns=["cell_name", "gene_name"]).to_csv(args.hvg_out, index=False)

    frames = []
    for i, p in zip(range(args.start, args.end), paths):
        cond = extract_conditions(p, hvg_by_cell)
        frames.append(cond)
        log.info("  file %d: %d conditions (%s @ %s uM) [%.0fs]", i, len(cond),
                 cond["cell_name"].iloc[0], sorted(cond["dose"].unique()), time.time() - t0)

    new = pd.concat(frames, ignore_index=True)
    if Path(args.out).exists():
        new = pd.concat([pd.read_parquet(args.out), new], ignore_index=True)
    new = new.drop_duplicates(subset=["drug", "cell_line", "dose", "plate"], keep="last")
    new.to_parquet(args.out, index=False)
    log.info("wrote %d conditions -> %s (%d cell lines, doses=%s)",
             len(new), args.out, new["cell_line"].nunique(), sorted(new["dose"].unique()))


if __name__ == "__main__":
    main()
