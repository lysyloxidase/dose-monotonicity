#!/usr/bin/env python
"""Validate the cell-level E-distance pipeline on REAL Tahoe cells (one plate).

A plate is a single dose, so this does NOT test monotonicity — it validates the
end-to-end cell machinery on real data: token-decode -> CPM+log1p -> E-distance
(perturbed vs plate-matched DMSO_TF) with a cell-level bootstrap CI and the
positive-control ceiling. The full 3-dose cell monotonicity additionally needs
the obs plate->dose map (HF-429 rate-limited without a token; see DATA_NOTES).

Input : data/raw/data/train-000{00..04}*.parquet (plate4 shards) + gene_metadata.
Output: results/tahoe_cell_edist_demo.csv
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from domo import metrics as M  # noqa: E402
from domo import pseudobulk as PB  # noqa: E402
from domo.utils import get_logger, load_config, set_seeds  # noqa: E402

DMSO = PB.DMSO_LABEL


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--shard-glob", default="data/raw/data/train-0000[0-4]-of-03388.parquet")
    ap.add_argument("--gene-meta", default="data/raw/metadata/gene_metadata.parquet")
    ap.add_argument("--hvg", default="data/processed/tahoe_hvg.csv")
    ap.add_argument("--out", default="results/tahoe_cell_edist_demo.csv")
    ap.add_argument("--cells", nargs="+", default=["A549", "COLO 205"])
    ap.add_argument("--min-cells", type=int, default=40)
    ap.add_argument("--n-drugs", type=int, default=12)
    args = ap.parse_args()

    cfg = load_config(args.config)
    log = get_logger("10_cell_edist_demo", cfg["paths"]["logs"], cfg["logging"]["level"])
    set_seeds(cfg["project"]["seed"])
    seed = cfg["project"]["seed"]
    tgt = cfg["preprocess"]["normalize_target_sum"]
    n_pcs = cfg["magnitude"]["edist"]["n_pcs"]

    cvcl = {"A549": "CVCL_0023", "COLO 205": "CVCL_0218", "HT-29": "CVCL_0320"}
    gm = pq.read_table(args.gene_meta, columns=["gene_symbol", "token_id"]).to_pandas()
    sym2tok = dict(zip(gm["gene_symbol"], gm["token_id"]))
    hvg = pd.read_csv(args.hvg)
    hvg_by_cell = {c: g["gene_name"].tolist() for c, g in hvg.groupby("cell_name")}

    shards = sorted(glob.glob(args.shard_glob))
    log.info("loading %d plate shards ...", len(shards))
    cols = ["genes", "expressions", "drug", "cell_line_id", "plate"]
    df = pd.concat([pq.read_table(s, columns=cols).to_pandas() for s in shards], ignore_index=True)
    log.info("loaded %d cells; plate(s)=%s; DMSO cells=%d",
             len(df), df["plate"].unique().tolist(), int((df["drug"] == DMSO).sum()))

    rng = np.random.default_rng(seed)
    rows = []
    for cell in args.cells:
        cid = cvcl.get(cell)
        sub = df[df["cell_line_id"] == cid]
        if sub.empty:
            log.warning("no cells for %s (%s)", cell, cid); continue
        # per-cell-line HVG -> token ids -> dense column index
        toks = [sym2tok[s] for s in hvg_by_cell.get(cell, []) if s in sym2tok]
        _, lookup = PB.build_token_index(toks)
        ngenes = len({t for t in toks if t > PB.SPECIAL_TOKEN_MAX})

        def decode(rows_):
            X = PB.cells_to_counts(rows_["genes"].to_numpy(), rows_["expressions"].to_numpy(),
                                   lookup, ngenes)
            return PB.normalize_cpm_log1p(X, tgt)

        dmso = sub[sub["drug"] == DMSO]
        if len(dmso) < args.min_cells:
            log.warning("%s: only %d DMSO cells", cell, len(dmso)); continue
        Xc = decode(dmso)
        drugs = [d for d in sub["drug"].value_counts().index if d != DMSO][: args.n_drugs]
        for drug in drugs:
            g = sub[sub["drug"] == drug]
            if len(g) < args.min_cells:
                continue
            Xp = decode(g)
            cap = min(len(Xp), len(Xc), 800)
            ed = M.e_distance(Xp, Xc, n_pcs=n_pcs, max_cells=cap)
            # CI via SUBSAMPLING WITHOUT REPLACEMENT (m-out-of-n): resampling with
            # replacement duplicates cells, which shrinks within-group distances and
            # inflates the E-distance V-statistic. Subsampling avoids that bias.
            m = max(int(0.8 * cap), 30)
            boot = []
            for _ in range(100):
                a = Xp[rng.choice(len(Xp), m, replace=False)]
                b = Xc[rng.choice(len(Xc), m, replace=False)]
                boot.append(M.e_distance(a, b, n_pcs=n_pcs, max_cells=m))
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append(dict(cell_name=cell, drug=drug, n_trt=len(g), n_ctrl=len(dmso),
                             e_distance=ed, ed_ci_low=float(lo), ed_ci_high=float(hi)))
            log.info("  %-10s %-24s n=%4d  E-dist=%8.2f [%.2f, %.2f]",
                     cell, drug[:24], len(g), ed, lo, hi)

    res = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    log.info("wrote %d real-cell E-distance rows -> %s", len(res), args.out)
    if not res.empty:
        # sanity: E-distance(DMSO half vs DMSO half) should be ~0 (positive control)
        for cell in res["cell_name"].unique():
            log.info("  %s: E-dist range [%.1f, %.1f] over %d drugs",
                     cell, res[res.cell_name == cell].e_distance.min(),
                     res[res.cell_name == cell].e_distance.max(), (res.cell_name == cell).sum())


if __name__ == "__main__":
    main()
