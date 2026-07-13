#!/usr/bin/env python
"""Stage 6: Sci-Plex K=4 monotonicity (independent validation of Tahoe).

Streams the sparse UMI matrix (gene_idx cell_idx count, 1-based) into per-condition
pseudobulk = mean over cells of log1p(CPM), computes the vehicle-matched delta
magnitude m_l2 = ||delta||_2 on a per-cell-line HVG set, and the K=4 monotonicity
metrics (DOA over 6 pairs, wMVR, Spearman) for each (cell_line, drug). K=4 is a
stronger ordering test than Tahoe's K=3.

Input : data/raw/sciplex/*  (from 02_download_sciplex.py)
Output: results/sciplex_gt_monotonicity.csv
"""
from __future__ import annotations

import argparse
import gzip
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from domo import metrics as M  # noqa: E402
from domo.utils import get_logger, load_config  # noqa: E402

SP = "data/raw/sciplex"
MTX = f"{SP}/GSM4150378_sciPlex3_A549_MCF7_K562_screen_UMI.count.matrix.gz"
CELLS = f"{SP}/GSM4150378_sciPlex3_A549_MCF7_K562_screen_cell.annotations.txt.gz"


def stream_pseudobulk(mtx, col2cond, col2umi, n_cond, n_gene, target_sum, log, chunk=20_000_000):
    """One pass: psum[cond, gene] += log1p(count/umi*1e4). Returns mean pseudobulk."""
    psum = np.zeros((n_cond, n_gene), dtype=np.float32)
    flat = psum.reshape(-1)
    t0 = time.time(); nrows = 0
    reader = pd.read_csv(mtx, sep="\t", header=None, names=["g", "c", "v"],
                         dtype={"g": np.int32, "c": np.int32, "v": np.float32},
                         engine="c", chunksize=chunk)
    for ci, ch in enumerate(reader):
        g = ch["g"].to_numpy(); c = ch["c"].to_numpy(); v = ch["v"].to_numpy()
        cond = col2cond[c]                      # -1 for cells we skip
        keep = cond >= 0
        if keep.any():
            cond = cond[keep]; gi = g[keep] - 1
            umi = col2umi[c[keep]]
            logcpm = np.log1p(v[keep] / umi * target_sum).astype(np.float32)
            np.add.at(flat, cond * n_gene + gi, logcpm)
        nrows += len(ch)
        if (ci + 1) % 5 == 0:
            log.info("  streamed %d M nonzeros [%.0fs]", nrows // 1_000_000, time.time() - t0)
    log.info("streamed %d nonzeros total [%.0fs]", nrows, time.time() - t0)
    return psum


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--pdata", default="data/processed/sciplex_pdata.parquet")
    ap.add_argument("--out", default="results/sciplex_gt_monotonicity.csv")
    ap.add_argument("--min-cells", type=int, default=50)
    args = ap.parse_args()

    cfg = load_config(args.config)
    log = get_logger("12_sciplex", cfg["paths"]["logs"], cfg["logging"]["level"])
    target_sum = cfg["preprocess"]["normalize_target_sum"]
    n_hvg = cfg["preprocess"]["n_hvg"]
    doses = sorted(cfg["datasets"]["sciplex"]["doses_nM"])  # [10,100,1000,10000]

    pdat = pd.read_parquet(args.pdata)
    # matrix column order = cell.annotations order (1-based). Align pData to it.
    cann = pd.read_csv(CELLS, sep="\t", header=None, usecols=[0], names=["cell"])
    pos = pd.Series(np.arange(1, len(cann) + 1), index=cann["cell"])  # barcode -> 1-based col
    pdat = pdat[pdat["cell"].isin(pos.index)].copy()
    pdat["col"] = pos.loc[pdat["cell"]].to_numpy()
    pdat["is_vehicle"] = pdat["vehicle"].astype(str).str.upper().eq("TRUE")
    pdat["dose"] = pd.to_numeric(pdat["dose"], errors="coerce")
    # drop cells that lack a valid cell_type, or (if treated) a drug/dose
    # (unassigned-hash cells have NaN product_name/dose)
    before = len(pdat)
    valid = pdat["cell_type"].notna() & (
        pdat["is_vehicle"] | (pdat["product_name"].notna() & pdat["dose"].notna()))
    pdat = pdat[valid].copy()
    log.info("kept %d/%d cells after dropping unassigned (NaN drug/dose)", len(pdat), before)

    # define conditions: treated (cell_type, drug, dose) + vehicle (cell_type)
    treated_key = (pdat["cell_type"].astype(str) + "|" + pdat["product_name"].astype(str)
                   + "|" + pdat["dose"].astype(str))
    pdat["cond_key"] = np.where(pdat["is_vehicle"],
                                "VEH|" + pdat["cell_type"].astype(str), treated_key)
    keys = pd.Index(sorted(pdat["cond_key"].unique()))
    key2id = {k: i for i, k in enumerate(keys)}
    pdat["cond_id"] = pdat["cond_key"].map(key2id).to_numpy()
    n_cond = len(keys)
    # derive gene count from the gene annotations (matrix gene index is 1-based over
    # these rows) rather than hardcoding, so it tracks the data (audit).
    gene_ann = f"{SP}/GSM4150378_sciPlex3_A549_MCF7_K562_screen_gene.annotations.txt.gz"
    n_gene = pd.read_csv(gene_ann, sep="\t", header=None, usecols=[0]).shape[0]

    n_cells = pdat.groupby("cond_id").size().reindex(range(n_cond), fill_value=0).to_numpy()
    ncol = len(cann) + 1
    col2cond = np.full(ncol, -1, dtype=np.int64)
    col2cond[pdat["col"].to_numpy()] = pdat["cond_id"].to_numpy()
    col2umi = np.ones(ncol, dtype=np.float64)
    col2umi[pdat["col"].to_numpy()] = pdat["n.umi"].to_numpy()

    n_veh = sum(k.startswith("VEH|") for k in keys)
    log.info("%d cells, %d conditions (%d vehicle); streaming matrix ...",
             len(pdat), n_cond, n_veh)
    psum = stream_pseudobulk(MTX, col2cond, col2umi, n_cond, n_gene, target_sum, log)
    with np.errstate(invalid="ignore"):
        pb = psum / np.maximum(n_cells, 1)[:, None]     # mean log1p(CPM) per gene

    # metadata per condition
    cinfo = (pdat.drop_duplicates("cond_id")
             .set_index("cond_id")[["cell_type", "product_name", "dose", "is_vehicle", "cond_key"]])
    veh_id = {ct: key2id[f"VEH|{ct}"] for ct in pdat["cell_type"].unique()}

    # per-cell-line gene set: top-n_hvg by EXPRESSION in the VEHICLE control only.
    # LEAK-FREE: selecting by variance across TREATED doses would preferentially pick
    # dose-responsive genes and inflate apparent monotonicity (audit blocker). Using
    # the vehicle baseline carries no drug/dose information and matches the Tahoe path
    # (top by baseMean = control-like mean expression).
    hvg_by_ct = {ct: np.sort(np.argpartition(pb[veh_id[ct]], -n_hvg)[-n_hvg:]) for ct in veh_id}

    # global gene set (top-n_hvg by mean VEHICLE expression across cell lines, leak-free)
    # + save the vehicle-matched delta matrix over it, as the target for the neural
    # perturbation model (scripts/15_torch_model.py).
    veh_ids_all = [veh_id[ct] for ct in veh_id]
    global_hvg = np.sort(np.argpartition(pb[veh_ids_all].mean(0), -n_hvg)[-n_hvg:])
    tr = cinfo[~cinfo.is_vehicle]
    delta = np.vstack([pb[cid, global_hvg] - pb[veh_id[cinfo.loc[cid, "cell_type"]], global_hvg]
                       for cid in tr.index]).astype(np.float32)
    np.savez_compressed("data/processed/sciplex_delta.npz", delta=delta,
                        cell_type=tr["cell_type"].to_numpy().astype(str),
                        drug=tr["product_name"].to_numpy().astype(str),
                        dose=tr["dose"].to_numpy(float), hvg=global_hvg)
    log.info("saved delta matrix %s -> data/processed/sciplex_delta.npz", delta.shape)

    rows = []
    for (ct, drug), sub in cinfo[~cinfo.is_vehicle].groupby(["cell_type", "product_name"]):
        by_dose = sub.reset_index().set_index("dose")
        if not all(d in by_dose.index for d in doses):
            continue
        hvg = hvg_by_ct[ct]
        vpb = pb[veh_id[ct], hvg]
        ncell_d = {d: int(n_cells[by_dose.loc[d, "cond_id"]]) for d in doses}
        if min(ncell_d.values()) < args.min_cells:
            continue
        m = np.array([M.l2_magnitude(pb[by_dose.loc[d, "cond_id"], hvg] - vpb) for d in doses])
        mt = M.all_metrics(m)
        rows.append(dict(cell_line=ct, drug=drug,
                         **{f"m_{d}": m[i] for i, d in enumerate(doses)},
                         **{f"ncells_{d}": ncell_d[d] for d in doses},
                         doa=mt["doa"], wmvr=mt["wmvr"], spearman=mt["spearman"],
                         gt_monotonic=M.is_ground_truth_monotonic(m),
                         cytotox_ratio=ncell_d[doses[-1]] / max(ncell_d[doses[0]], 1)))

    res = pd.DataFrame(rows).sort_values(["cell_line", "drug"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    log.info("wrote %d complete %d-dose conditions -> %s", len(res), len(doses), args.out)
    for ct, g in res.groupby("cell_line"):
        log.info("  %-6s n=%3d  DOA=%.3f  wMVR=%.3f  medRho=%+.2f  %%GT-mono=%.0f%%",
                 ct, len(g), g["doa"].mean(), g["wmvr"].mean(), g["spearman"].median(),
                 100 * g["gt_monotonic"].mean())


if __name__ == "__main__":
    main()
