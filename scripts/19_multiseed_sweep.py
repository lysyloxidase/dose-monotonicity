#!/usr/bin/env python
"""Harden the aleatoric result: 3 architectures x N seeds, unified 5-fold LODO.

Trains, under one leave-drug-out protocol, three nets that differ only in how they
represent the drug/dose:
  v1_moa    : MoA embedding + continuous log-dose        (row-level)
  v2_ecfp   : ECFP4 fingerprint + continuous log-dose    (row-level)
  v3_heads  : ECFP4 fingerprint + K independent dose heads, NO dose input
Across seeds, reports predicted DOA vs the ground-truth DOA. If all cells of the
table show predicted DOA >> ground truth and < 1.0 with tight CIs, the
over-monotonicity is robust to both architecture and seed (aleatoric ceiling).

Output: results/nn_sweep.csv (per architecture x seed) + results/nn_sweep_summary.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from domo import metrics as M  # noqa: E402
from domo.utils import get_logger, load_config  # noqa: E402


def ecfp4(smiles_by_drug, drugs, n_bits=2048):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    out = np.zeros((len(drugs), n_bits), dtype=np.float32)
    for i, d in enumerate(drugs):
        s = smiles_by_drug.get(d)
        if isinstance(s, str):
            m = Chem.MolFromSmiles(s)
            if m is not None:
                out[i] = np.asarray(gen.GetFingerprint(m), dtype=np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=500)
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger("19_sweep", cfg["paths"]["logs"], cfg["logging"]["level"])
    doses = sorted(float(x) for x in cfg["datasets"]["sciplex"]["doses_nM"]); K = len(doses)

    import torch
    import torch.nn as nn
    dev = "mps" if torch.backends.mps.is_available() else "cpu"

    d = np.load("data/processed/sciplex_delta.npz", allow_pickle=True)
    delta = d["delta"].astype(np.float32); G = delta.shape[1]
    cell = d["cell_type"].astype(str); drug = d["drug"].astype(str); dose = d["dose"].astype(float)
    df = pd.DataFrame(dict(drug=drug, cell=cell, dose=dose, row=np.arange(len(drug))))
    pd_ = pd.read_parquet("data/processed/sciplex_pdata.parquet")
    f = pd_.dropna(subset=["product_name"]).drop_duplicates("product_name")
    mcol = "target" if "target" in f.columns else "pathway"
    d2m = dict(zip(f["product_name"], f[mcol].astype(str)))
    smi = pd.read_csv("data/processed/sciplex_smiles.csv"); s2 = dict(zip(smi["drug"], smi["smiles"]))

    # ROW representation (per drug,cell,dose)
    r_drug, r_cell, r_dose, r_y = drug, cell, dose, delta
    # GROUP representation (per drug,cell) with all K doses
    g_keys, g_y = [], []
    for (dr, ce), gg in df.groupby(["drug", "cell"]):
        gi = gg.set_index("dose")
        if not all(x in gi.index for x in doses): continue
        g_keys.append((dr, ce)); g_y.append(np.stack([delta[int(gi.loc[x, "row"])] for x in doses]))
    g_y = np.asarray(g_y, np.float32); g_drug = np.array([k[0] for k in g_keys]); g_cell = np.array([k[1] for k in g_keys])

    cells = sorted(set(cell)); c2i = {c: i for i, c in enumerate(cells)}
    moas = sorted(set(d2m.get(x, "UNK") for x in drug)); m2i = {m: i for i, m in enumerate(moas)}
    uniq = np.array(sorted(set(drug))); fp_u = ecfp4(s2, uniq); d2r = {dr: i for i, dr in enumerate(uniq)}

    def feats(drugs_, cells_):
        return (fp_u[[d2r[x] for x in drugs_]],
                np.array([c2i[c] for c in cells_]),
                np.array([m2i[d2m.get(x, "UNK")] for x in drugs_]))
    r_fp, r_c, r_m = feats(r_drug, r_cell); r_logd = np.log10(r_dose).astype(np.float32)
    r_logd = (r_logd - r_logd.mean()) / r_logd.std()
    g_fp, g_c, g_m = feats(g_drug, g_cell)
    log.info("device=%s | rows=%d, grouped=%d, ecfp drugs=%d", dev, len(delta), len(g_y),
             int((fp_u.sum(1) > 0).sum()))

    class Res(nn.Module):
        def __init__(s, h): super().__init__(); s.f = nn.Sequential(
            nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, h)); s.n = nn.LayerNorm(h)
        def forward(s, x): return s.n(x + s.f(x))

    class Net(nn.Module):
        def __init__(s, use_fp, dose_mode, out_mult, h=512):
            super().__init__(); s.use_fp = use_fp; s.dose_mode = dose_mode
            s.fp = nn.Sequential(nn.Linear(2048, 256), nn.LayerNorm(256), nn.GELU()) if use_fp else None
            s.ce = nn.Embedding(len(cells), 8); s.me = nn.Embedding(len(moas), 16)
            din = (256 if use_fp else 0) + 8 + 16 + (1 if dose_mode == "scalar" else 0)
            s.inp = nn.Linear(din, h); s.blocks = nn.ModuleList([Res(h) for _ in range(3)])
            s.out = nn.Linear(h, G * out_mult); s.out_mult = out_mult
        def forward(s, fp, c, m, ld):
            parts = [s.fp(fp)] if s.use_fp else []
            parts += [s.ce(c), s.me(m)]
            if s.dose_mode == "scalar": parts.append(ld[:, None])
            x = s.inp(torch.cat(parts, -1))
            for b in s.blocks: x = b(x)
            o = s.out(x)
            return o.view(-1, s.out_mult, G) if s.out_mult > 1 else o

    def to(x): return torch.as_tensor(x).to(dev)

    def train_eval(variant, seed):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        grouped = variant == "v3_heads"
        use_fp = variant in ("v2_ecfp", "v3_heads")
        if grouped:
            FP, C, Mm, Y, dr = to(g_fp), to(g_c), to(g_m), to(g_y), g_drug
            LD = to(np.zeros(len(g_y), np.float32)); out_mult, dose_mode = K, "heads"
        else:
            FP, C, Mm, Y, dr = to(r_fp), to(r_c), to(r_m), to(delta), r_drug
            LD = to(r_logd); out_mult, dose_mode = 1, "scalar"
        pred = np.zeros((len(dr), out_mult, G), np.float32) if grouped else np.zeros_like(delta)
        for tix in np.array_split(rng.permutation(len(uniq)), args.folds):
            tdr = set(uniq[tix]); te = np.array([x in tdr for x in dr]); tr = ~te
            trix = np.where(tr)[0]; vr = np.random.default_rng([seed, int(tix[0])])
            val = vr.choice(trix, max(1, int(0.12 * len(trix))), replace=False)
            vm = np.zeros(len(dr), bool); vm[val] = True; fit = tr & ~vm
            net = Net(use_fp, dose_mode, out_mult).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs); lf = nn.MSELoss()
            ft, vt = to(fit), to(vm); best = 1e9; bs = None; bad = 0
            for ep in range(args.epochs):
                net.train(); opt.zero_grad(); lf(net(FP[ft], C[ft], Mm[ft], LD[ft]), Y[ft]).backward()
                opt.step(); sch.step()
                if (ep + 1) % 25 == 0:
                    net.eval()
                    with torch.no_grad(): v = lf(net(FP[vt], C[vt], Mm[vt], LD[vt]), Y[vt]).item()
                    if v < best - 1e-5: best = v; bs = {k: x.detach().clone() for k, x in net.state_dict().items()}; bad = 0
                    else:
                        bad += 1
                        if bad >= 8: break
            if bs: net.load_state_dict(bs)
            net.eval(); tet = to(te)
            with torch.no_grad():
                out = net(FP[tet], C[tet], Mm[tet], LD[tet]).cpu().numpy()
            pred[te] = out
        # score
        if grouped:
            doa, wmvr, doat, ps = [], [], [], []
            for i in range(len(g_y)):
                mp = np.linalg.norm(pred[i], axis=1); mt = np.linalg.norm(g_y[i], axis=1)
                doa.append(M.dose_ordering_accuracy(mp)); wmvr.append(M.weighted_mvr(mp))
                doat.append(M.dose_ordering_accuracy(mt))
                ps.append(np.mean([pearsonr(pred[i, k], g_y[i, k])[0] for k in range(K)]))
            mse = float(((pred - g_y) ** 2).mean())
        else:
            t = df.copy(); t["pm"] = np.linalg.norm(pred, axis=1); t["tm"] = np.linalg.norm(delta, axis=1)
            t["mse"] = ((pred - delta) ** 2).mean(1); t["pr"] = [pearsonr(pred[i], delta[i])[0] for i in range(len(pred))]
            doa, wmvr, doat, ps = [], [], [], []
            for _, g in t.groupby(["drug", "cell"]):
                g = g.set_index("dose")
                if not all(x in g.index for x in doses): continue
                mp = np.array([g.loc[x, "pm"] for x in doses]); mt = np.array([g.loc[x, "tm"] for x in doses])
                doa.append(M.dose_ordering_accuracy(mp)); wmvr.append(M.weighted_mvr(mp)); doat.append(M.dose_ordering_accuracy(mt)); ps.append(g["pr"].mean())
            mse = float(t["mse"].mean())
        return dict(doa=np.mean(doa), wmvr=np.mean(wmvr), doa_true=np.mean(doat),
                    pearson=np.mean(ps), mse=mse, n=len(doa))

    rows = []
    for variant in ("v1_moa", "v2_ecfp", "v3_heads"):
        for seed in range(args.seeds):
            r = train_eval(variant, seed); r.update(variant=variant, seed=seed)
            rows.append(r)
            log.info("%-9s seed %d: DOA=%.3f wMVR=%.3f (GT %.3f) Pearson=%.3f", variant, seed,
                     r["doa"], r["wmvr"], r["doa_true"], r["pearson"])
    sw = pd.DataFrame(rows); sw.to_csv("results/nn_sweep.csv", index=False)
    summ = sw.groupby("variant").agg(
        seeds=("seed", "size"), doa_mean=("doa", "mean"), doa_std=("doa", "std"),
        doa_min=("doa", "min"), doa_max=("doa", "max"), wmvr=("wmvr", "mean"),
        gt_doa=("doa_true", "mean"), pearson=("pearson", "mean")).reset_index()
    summ.to_csv("results/nn_sweep_summary.csv", index=False)
    log.info("=== multi-seed summary (%d seeds x 3 architectures) ===", args.seeds)
    for _, r in summ.iterrows():
        log.info("  %-9s DOA %.3f +/- %.3f [%.3f,%.3f]  vs GT %.3f  | Pearson %.3f",
                 r["variant"], r["doa_mean"], r["doa_std"], r["doa_min"], r["doa_max"], r["gt_doa"], r["pearson"])
    gap = summ["doa_mean"].min() - summ["gt_doa"].max()
    log.info("min model DOA - max GT DOA = %.3f (>0 across all -> over-monotonicity robust)", gap)


if __name__ == "__main__":
    main()
