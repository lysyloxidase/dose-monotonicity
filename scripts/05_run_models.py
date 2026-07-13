#!/usr/bin/env python
"""Stage 7: evaluate a learned dose-response model (H2).

Trains :class:`domo.models.LearnedMagnitudeModel` (CPU gradient boosting) leave-
drug-out on each dataset, scores the monotonicity + accuracy of its predicted
magnitude sequences, and appends a `learned_model` row to results/main_table.csv
so it sits next to the baselines. H2 asks: does a learned model BEAT the trivial
log-dose baseline (DOA 1.0) on dose ordering? (It cannot exceed 1.0 — the point.)

Full virtual-cell models (STATE/chemCPA/CPA) need a GPU; adapters are stubbed in
domo/models.py.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from domo import metrics as M  # noqa: E402
from domo import models as MO  # noqa: E402
from domo.utils import get_logger, load_config, set_seeds  # noqa: E402

DATASETS = {
    "tahoe": dict(table="results/tahoe_gt_monotonicity.csv", cell_col="cell_name", dose_key="doses_uM"),
    "sciplex": dict(table="results/sciplex_gt_monotonicity.csv", cell_col="cell_line", dose_key="doses_nM"),
}


def moa_map(dataset):
    if dataset == "sciplex":
        p = pd.read_parquet("data/processed/sciplex_pdata.parquet")
        f = p.dropna(subset=["product_name"]).drop_duplicates("product_name")
        col = "target" if "target" in f.columns else "pathway"
        return dict(zip(f["product_name"], f[col].astype(str)))
    p = Path("data/raw/metadata/drug_metadata.parquet")
    if p.exists():
        d = pd.read_parquet(p)
        return dict(zip(d["drug"], d["moa-fine"].astype(str)))
    return {}


def mag_cols(df, doses):
    found = {}
    for c in df.columns:
        if c.startswith("m_"):
            try:
                found[float(c[2:])] = c
            except ValueError:
                pass
    return [found[d] for d in doses if d in found]


def scale_rmse(mh, mg):
    mh = np.asarray(mh, float); mg = np.asarray(mg, float)
    den = float(np.linalg.norm(mg)) or 1.0
    if np.allclose(mh, 0):
        return 1.0
    a = max(0.0, float(mh @ mg) / float(mh @ mh))  # no negative scaling (audit)
    return float(np.linalg.norm(a * mh - mg) / den)


def run(dataset, cfg, log, seed):
    spec = DATASETS[dataset]
    df = pd.read_csv(spec["table"]); ccol = spec["cell_col"]
    doses = sorted(float(x) for x in cfg["datasets"][dataset][spec["dose_key"]])
    mc = mag_cols(df, doses)
    assert len(mc) == len(doses), f"{dataset}: config doses {doses} != magnitude cols {list(df.columns)}"
    moa = moa_map(dataset)
    long = df.melt(id_vars=["drug", ccol], value_vars=mc, var_name="mcol", value_name="magnitude")
    long["dose"] = long["mcol"].str[2:].astype(float)
    long = long.rename(columns={ccol: "cell_line"}).dropna(subset=["magnitude"])
    long["moa"] = long["drug"].map(lambda d: moa.get(d, "UNK"))

    pred = MO.evaluate_leave_drug_out(long, doses, seed=seed)
    pcols = [f"pred_{d:g}" for d in doses]; tcols = [f"true_{d:g}" for d in doses]
    rows = []
    for _, r in pred.iterrows():
        mh = r[pcols].to_numpy(float); mg = r[tcols].to_numpy(float)
        rows.append(dict(dataset=dataset, cell_line=r["cell_line"], drug=r["drug"],
                         doa=M.dose_ordering_accuracy(mh), wmvr=M.weighted_mvr(mh),
                         rho=M.dose_spearman(mh), rmse=scale_rmse(mh, mg),
                         shape=(spearmanr(mh, mg).correlation if not np.all(mh == mh[0]) else 0.0)))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--dataset", default="both", choices=["tahoe", "sciplex", "both"])
    ap.add_argument("--main-table", default="results/main_table.csv")
    ap.add_argument("--out", default="results/models_per_condition.csv")
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger("05_run_models", cfg["paths"]["logs"], cfg["logging"]["level"])
    set_seeds(cfg["project"]["seed"]); seed = cfg["project"]["seed"]
    n_boot = cfg["calibration"]["n_bootstrap"]; alpha = cfg["calibration"]["ci_alpha"]

    dsets = ["tahoe", "sciplex"] if args.dataset == "both" else [args.dataset]
    pcs = [run(ds, cfg, log, seed) for ds in dsets if Path(DATASETS[ds]["table"]).exists()]
    pc = pd.concat(pcs, ignore_index=True)
    pc.to_csv(args.out, index=False)

    rng = np.random.default_rng(seed)
    new_rows = []
    for ds, g in pc.groupby("dataset"):
        doa = g["doa"].to_numpy()
        boot = [rng.choice(doa, doa.size, replace=True).mean() for _ in range(n_boot)]
        lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
        new_rows.append(dict(dataset=ds, baseline="learned_model", n=len(g),
                             DOA=doa.mean(), DOA_lo=lo, DOA_hi=hi, DOA_p=np.nan,
                             wMVR=g["wmvr"].mean(), rho=g["rho"].median(),
                             accuracy=1 - g["rmse"].mean(), shape_agree=g["shape"].mean()))
        # H2: log-dose is DOA=1.0 by construction (an unbeatable ceiling). The honest
        # question is whether the learned model REACHES it; its CI sitting below 1.0
        # means it is significantly less monotonic despite being more accurate.
        reaches = hi >= 1.0 - 1e-9
        log.info("%s learned_model: DOA=%.3f [%.3f,%.3f] wMVR=%.3f acc=%.2f | reaches log-dose ceiling (DOA=1.0)? %s",
                 ds, doa.mean(), lo, hi, g["wmvr"].mean(), 1 - g["rmse"].mean(),
                 "YES" if reaches else "NO (CI below 1.0)")

    if Path(args.main_table).exists():
        mt = pd.read_csv(args.main_table)
        mt = mt[mt["baseline"] != "learned_model"]  # idempotent
        mt = pd.concat([mt, pd.DataFrame(new_rows)], ignore_index=True)
        mt.to_csv(args.main_table, index=False)
        log.info("merged learned_model into %s", args.main_table)


if __name__ == "__main__":
    main()
