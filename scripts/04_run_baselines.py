#!/usr/bin/env python
"""Stage 4: evaluate the 6 baselines (Sekcja 5) under a leave-drug-out split.

For each held-out (cell_line, drug) we form each baseline's predicted per-dose
magnitude sequence, then score:
  - monotonicity of the prediction: DOA / wMVR / Spearman
  - accuracy vs the ground-truth magnitude sequence: shape Spearman + scale-fit
    normalized RMSE (a stand-in for delta MSE at the magnitude level)
Aggregated per baseline with a bootstrap-over-conditions 95% CI and a
label-permutation p-value (is mean DOA above chance?). Also emits per-condition
rows for the H1 orthogonality analysis (scripts/07).

Usage: python scripts/04_run_baselines.py --dataset both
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
from domo import baselines as B  # noqa: E402
from domo import metrics as M  # noqa: E402
from domo.utils import get_logger, load_config, set_seeds  # noqa: E402

# doses/ref are read from config (config/config.yaml datasets.*); only the result
# table path + cell-line column name are structural.
DATASETS = {
    "tahoe": dict(table="results/tahoe_gt_monotonicity.csv", cell_col="cell_name",
                  dose_key="doses_uM", ref_key="dose_ref_uM"),
    "sciplex": dict(table="results/sciplex_gt_monotonicity.csv", cell_col="cell_line",
                    dose_key="doses_nM", ref_key="dose_ref_nM"),
}


def dataset_doses(cfg, dataset):
    spec = DATASETS[dataset]
    doses = sorted(float(x) for x in cfg["datasets"][dataset][spec["dose_key"]])
    return doses, float(cfg["datasets"][dataset][spec["ref_key"]])
ORDER = ["ground_truth", "log_dose", "linear_dose", "nearest_drug", "train_mean",
         "control_nochange", "permute_dose"]


def magnitude_columns(df, doses):
    """Match m_<dose> columns to the dose list by numeric value (robust to 5 vs 5.0)."""
    found = {}
    for c in df.columns:
        if c.startswith("m_"):
            try:
                found[float(c[2:])] = c
            except ValueError:
                pass
    return [found[d] for d in doses if d in found]


def drug_features(dataset):
    """drug -> MoA/target label for nearest-drug (independent of the answer)."""
    if dataset == "sciplex":
        p = pd.read_parquet("data/processed/sciplex_pdata.parquet")
        f = p.dropna(subset=["product_name"]).drop_duplicates("product_name")
        col = "target" if "target" in f.columns else "pathway"
        return dict(zip(f["product_name"], f[col].astype(str)))
    if dataset == "tahoe":
        # drug_metadata.parquet (379 drugs) has moa-fine; the DE files do not.
        p = Path("data/raw/metadata/drug_metadata.parquet")
        if not p.exists():
            from huggingface_hub import hf_hub_download
            hf_hub_download("tahoebio/Tahoe-100M", "metadata/drug_metadata.parquet",
                            repo_type="dataset", local_dir="data/raw")
        d = pd.read_parquet(p)
        return dict(zip(d["drug"], d["moa-fine"].astype(str)))
    return {}


def scale_fit_rmse(m_hat, m_gt):
    m_hat = np.asarray(m_hat, float); m_gt = np.asarray(m_gt, float)
    denom = float(np.linalg.norm(m_gt)) or 1.0
    if np.allclose(m_hat, 0):
        return 1.0
    # clamp alpha >= 0: a magnitude prediction cannot be *negatively* scaled, so an
    # anti-correlated prediction must not score as accurate (audit finding).
    alpha = max(0.0, float(m_hat @ m_gt) / float(m_hat @ m_hat))
    return float(np.linalg.norm(alpha * m_hat - m_gt) / denom)


def shape_agree(m_hat, m_gt):
    m_hat = np.asarray(m_hat, float)
    if np.all(m_hat == m_hat[0]):
        return 0.0
    r = spearmanr(m_hat, m_gt).correlation
    return float(r) if np.isfinite(r) else 0.0


def evaluate(dataset, cfg, rng):
    spec = DATASETS[dataset]
    df = pd.read_csv(spec["table"])
    doses, ref = dataset_doses(cfg, dataset)
    ccol = spec["cell_col"]
    mcols = magnitude_columns(df, doses)
    assert len(mcols) == len(doses), \
        f"{dataset}: config doses {doses} do not match magnitude columns {list(df.columns)}"
    feats = drug_features(dataset)
    per_cond = []
    preds_store = {}  # (dataset, baseline) -> list of m_hat arrays (for the null)
    for cell, sub in df.groupby(ccol):
        sub = sub.dropna(subset=mcols)
        mags = sub[mcols].to_numpy(float)
        drugs = sub["drug"].tolist()
        for i, drug in enumerate(drugs):
            m_gt = mags[i]
            tr = [j for j in range(len(drugs)) if j != i]
            train_mags = mags[tr]
            fb = B.train_mean(train_mags)
            sim = np.array([1.0 if feats.get(drug) and feats.get(drugs[j]) == feats.get(drug)
                            else 0.0 for j in tr])
            preds = {
                "control_nochange": B.control_nochange(doses),
                "log_dose": B.log_dose(doses, ref),
                "linear_dose": B.linear_dose(doses),
                "permute_dose": B.permute_dose(m_gt, rng),
                "train_mean": fb,
                "nearest_drug": B.nearest_transfer(sim, train_mags, fallback=fb),
                "ground_truth": m_gt,
            }
            for name, mh in preds.items():
                preds_store.setdefault((dataset, name), []).append(np.asarray(mh, float))
                per_cond.append(dict(
                    dataset=dataset, cell_line=cell, drug=drug, baseline=name,
                    doa=M.dose_ordering_accuracy(mh), wmvr=M.weighted_mvr(mh),
                    rho=M.dose_spearman(mh),
                    rmse=0.0 if name == "ground_truth" else scale_fit_rmse(mh, m_gt),
                    shape_agree=1.0 if name == "ground_truth" else shape_agree(mh, m_gt)))
    return pd.DataFrame(per_cond), preds_store


def population_doa_p(mag_list, n_perm, rng):
    """Permute each condition's magnitudes; is the observed mean DOA extreme (high)?"""
    obs = float(np.mean([M.dose_ordering_accuracy(m) for m in mag_list]))
    null = np.array([np.mean([M.dose_ordering_accuracy(rng.permutation(m)) for m in mag_list])
                     for _ in range(n_perm)])
    return obs, (np.sum(null >= obs) + 1) / (n_perm + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--dataset", default="both", choices=["tahoe", "sciplex", "both"])
    ap.add_argument("--out", default="results/main_table.csv")
    ap.add_argument("--per-cond-out", default="results/baseline_per_condition.csv")
    ap.add_argument("--n-perm", type=int, default=200)
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger("04_run_baselines", cfg["paths"]["logs"], cfg["logging"]["level"])
    set_seeds(cfg["project"]["seed"]); seed = cfg["project"]["seed"]
    n_boot = cfg["calibration"]["n_bootstrap"]; alpha = cfg["calibration"]["ci_alpha"]

    dsets = ["tahoe", "sciplex"] if args.dataset == "both" else [args.dataset]
    pcs, store = [], {}
    # Independent RNG streams per dataset (permute_dose) so results don't depend on
    # dataset order / CSV row order (audit).
    for di, ds in enumerate(dsets):
        if not Path(DATASETS[ds]["table"]).exists():
            log.warning("skip %s (missing %s)", ds, DATASETS[ds]["table"]); continue
        pc, st = evaluate(ds, cfg, np.random.default_rng([seed, 0, di]))
        pcs.append(pc); store.update(st)
    per_cond = pd.concat(pcs, ignore_index=True)
    Path(args.per_cond_out).parent.mkdir(parents=True, exist_ok=True)
    per_cond.to_csv(args.per_cond_out, index=False)

    rows = []
    for gi, ((ds, base), g) in enumerate(per_cond.groupby(["dataset", "baseline"])):
        doa = g["doa"].to_numpy()
        boot_rng = np.random.default_rng([seed, 1, gi])
        boot = [boot_rng.choice(doa, doa.size, replace=True).mean() for _ in range(n_boot)]
        lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
        _, p = population_doa_p(store[(ds, base)], args.n_perm, np.random.default_rng([seed, 2, gi]))
        rows.append(dict(dataset=ds, baseline=base, n=len(g),
                         DOA=doa.mean(), DOA_lo=lo, DOA_hi=hi, DOA_p=p,
                         wMVR=g["wmvr"].mean(), rho=g["rho"].median(),
                         accuracy=1 - g["rmse"].mean(), shape_agree=g["shape_agree"].mean()))
    table = pd.DataFrame(rows)
    table["__o"] = table["baseline"].map({b: i for i, b in enumerate(ORDER)})
    table = table.sort_values(["dataset", "__o"]).drop(columns="__o")
    table.to_csv(args.out, index=False)
    log.info("wrote %s", args.out)
    for ds, gg in table.groupby("dataset"):
        log.info("=== %s (leave-drug-out) ===", ds)
        for _, r in gg.iterrows():
            log.info("  %-16s DOA=%.3f [%.3f,%.3f] p=%.3g  wMVR=%.3f  medRho=%+.2f  acc=%.2f  shape=%+.2f",
                     r["baseline"], r["DOA"], r["DOA_lo"], r["DOA_hi"], r["DOA_p"],
                     r["wMVR"], r["rho"], r["accuracy"], r["shape_agree"])


if __name__ == "__main__":
    main()
