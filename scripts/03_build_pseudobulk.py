#!/usr/bin/env python
"""Stage 2/3: assemble per-(drug, cell_line) dose-response series and per-condition
monotonicity metrics from the cached DE condition table.

Input : data/processed/tahoe_de_conditions.parquet  (from 01_download_tahoe.py)
Output: results/tahoe_gt_monotonicity.csv            (one row per drug x cell_line)

For each (drug, cell_line) that has all K doses, we take the response magnitude
m(dose) (L2 of the plate-matched log2FoldChange) ordered by ascending dose, and
compute DOA / MVR / wMVR / Spearman plus the ground-truth-monotonic flag and a
cytotoxicity proxy (n_cells_trt ratio high-dose / low-dose).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from domo import metrics as M  # noqa: E402
from domo.utils import get_logger, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--cache", default="data/processed/tahoe_de_conditions.parquet")
    ap.add_argument("--magnitude", default="m_l2_hvg",
                    choices=["m_l2_hvg", "m_l2_all_lfc", "m_l2_stat"],
                    help="DE magnitude to order by. m_l2_hvg (common HVG L2 of LFC) is "
                         "correct; the others are power-confounded diagnostics.")
    ap.add_argument("--out", default="results/tahoe_gt_monotonicity.csv")
    ap.add_argument("--min-cells", type=int, default=50,
                    help="drop conditions with < this many treated cells at ANY dose "
                         "(pseudobulk from a handful of cells is unreliable)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    log = get_logger("03_build_pseudobulk", cfg["paths"]["logs"], cfg["logging"]["level"])
    doses = sorted(cfg["datasets"]["tahoe"]["doses_uM"])  # ascending
    K = len(doses)

    cond = pd.read_parquet(args.cache)
    cond["dose"] = cond["dose"].round(3)
    log.info("loaded %d condition rows: %d cell lines, %d drugs, doses=%s",
             len(cond), cond["cell_line"].nunique(), cond["drug"].nunique(),
             sorted(cond["dose"].unique()))

    rows = []
    for (drug, cell), g in cond.groupby(["drug", "cell_line"]):
        g = g.drop_duplicates("dose").set_index("dose")
        if not all(d in g.index for d in doses):
            continue  # need the full dose series
        ncells = {d: int(g.loc[d, "n_cells_trt"]) for d in doses}
        if min(ncells.values()) < args.min_cells:
            continue  # QC: unreliable pseudobulk from too few cells
        m = np.array([g.loc[d, args.magnitude] for d in doses], dtype=float)
        mt = M.all_metrics(m)
        rows.append(dict(
            drug=drug, cell_line=cell, cell_name=g["cell_name"].iloc[0],
            **{f"m_{d}": m[i] for i, d in enumerate(doses)},
            **{f"ncells_{d}": ncells[d] for d in doses},
            doa=mt["doa"], mvr=mt["mvr"], wmvr=mt["wmvr"], spearman=mt["spearman"],
            gt_monotonic=M.is_ground_truth_monotonic(m),
            # cytotoxicity proxy: fraction of low-dose cells surviving at top dose
            cytotox_ratio=ncells[doses[-1]] / max(ncells[doses[0]], 1),
        ))

    res = pd.DataFrame(rows)
    if res.empty:
        log.warning("no (drug, cell_line) had the full %d-dose series yet "
                    "(need the 5uM file for the loaded cell lines).", K)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        res.to_csv(args.out, index=False)
        return

    res = res.sort_values(["cell_name", "drug"]).reset_index(drop=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    log.info("wrote %d complete %d-dose conditions -> %s", len(res), K, args.out)
    log.info("GT-monotonic (strict): %d/%d = %.1f%% | mean DOA=%.3f mean wMVR=%.3f median rho=%.3f",
             int(res["gt_monotonic"].sum()), len(res), 100 * res["gt_monotonic"].mean(),
             res["doa"].mean(), res["wmvr"].mean(), res["spearman"].median())


if __name__ == "__main__":
    main()
