#!/usr/bin/env python
"""Stage 7 (architecture test): is the DL over-smoothing removable?

scripts/15/16 feed dose as a continuous log-dose scalar, so the net interpolates
smoothly across doses and predicts MORE monotone dose-response than reality
(DOA >> ground truth). Here we drop that smoothness prior: predict ALL K doses at
once as K independent output heads from (ECFP4, cell, MoA) — NO dose input — so
the per-dose predictions are decoupled and the model CAN reproduce real
violations. If the over-smoothing is architectural, DOA should fall toward the
ground truth; if accuracy rises as DOA falls, that is H1 (orthogonality) traced
out by a single real model.

Output: results/nn3_summary.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from domo import metrics as M  # noqa: E402
from domo.utils import get_logger, load_config, set_seeds  # noqa: E402


def ecfp4(smiles_by_drug, drugs, n_bits=2048):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    out = np.zeros((len(drugs), n_bits), dtype=np.float32)
    for i, d in enumerate(drugs):
        smi = smiles_by_drug.get(d)
        if isinstance(smi, str):
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                out[i] = np.asarray(gen.GetFingerprint(m), dtype=np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=800)
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger("17_multidose", cfg["paths"]["logs"], cfg["logging"]["level"])
    set_seeds(cfg["project"]["seed"]); seed = cfg["project"]["seed"]
    doses = sorted(float(x) for x in cfg["datasets"]["sciplex"]["doses_nM"]); K = len(doses)

    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"

    d = np.load("data/processed/sciplex_delta.npz", allow_pickle=True)
    delta = d["delta"].astype(np.float32); G = delta.shape[1]
    cell = d["cell_type"].astype(str); drug = d["drug"].astype(str); dose = d["dose"].astype(float)
    df = pd.DataFrame(dict(drug=drug, cell=cell, dose=dose, row=np.arange(len(drug))))

    # build per-(drug,cell) targets Y = (K, G), only conditions with all K doses
    keys, Y, kd, kc = [], [], [], []
    for (dr, ce), g in df.groupby(["drug", "cell"]):
        gi = g.set_index("dose")
        if not all(x in gi.index for x in doses):
            continue
        keys.append((dr, ce)); kd.append(dr); kc.append(ce)
        Y.append(np.stack([delta[int(gi.loc[x, "row"])] for x in doses]))   # (K, G)
    Y = np.asarray(Y, dtype=np.float32); kd = np.array(kd); kc = np.array(kc)

    smi = pd.read_csv("data/processed/sciplex_smiles.csv")
    smiles_by_drug = dict(zip(smi["drug"], smi["smiles"]))
    uniq = np.array(sorted(set(kd))); fp_u = ecfp4(smiles_by_drug, uniq)
    d2r = {dr: i for i, dr in enumerate(uniq)}
    FP = fp_u[[d2r[x] for x in kd]]
    pd_ = pd.read_parquet("data/processed/sciplex_pdata.parquet")
    f = pd_.dropna(subset=["product_name"]).drop_duplicates("product_name")
    mcol = "target" if "target" in f.columns else "pathway"
    d2m = dict(zip(f["product_name"], f[mcol].astype(str)))
    moa = np.array([d2m.get(x, "UNK") for x in kd])
    cells = sorted(set(kc)); c2i = {c: i for i, c in enumerate(cells)}
    moas = sorted(set(moa)); m2i = {m: i for i, m in enumerate(moas)}
    C = np.array([c2i[c] for c in kc]); Mm = np.array([m2i[m] for m in moa])
    log.info("device=%s | %d (drug,cell) conditions, K=%d heads", dev, len(Y), K)

    class Res(nn.Module):
        def __init__(s, h): super().__init__(); s.f = nn.Sequential(
            nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, h)); s.n = nn.LayerNorm(h)
        def forward(s, x): return s.n(x + s.f(x))

    class MultiDose(nn.Module):
        def __init__(s, ncell, nmoa, K, G, h=512):
            super().__init__()
            s.fp = nn.Sequential(nn.Linear(2048, 256), nn.LayerNorm(256), nn.GELU())
            s.ce = nn.Embedding(ncell, 8); s.me = nn.Embedding(nmoa, 16)
            s.inp = nn.Linear(256 + 8 + 16, h); s.blocks = nn.ModuleList([Res(h) for _ in range(3)])
            s.out = nn.Linear(h, K * G); s.K, s.G = K, G
        def forward(s, fp, c, m):
            x = s.inp(torch.cat([s.fp(fp), s.ce(c), s.me(m)], -1))
            for b in s.blocks: x = b(x)
            return s.out(x).view(-1, s.K, s.G)

    def to(x): return torch.as_tensor(x).to(dev)
    tFP, tC, tM, tY = to(FP), to(C), to(Mm), to(Y)
    rng = np.random.default_rng(seed); folds = np.array_split(rng.permutation(len(uniq)), args.folds)
    pred = np.zeros_like(Y)
    for fi, tix in enumerate(folds):
        tdrugs = set(uniq[tix]); te = np.array([x in tdrugs for x in kd]); tr = ~te
        trix = np.where(tr)[0]; vr = np.random.default_rng([seed, fi])
        val = vr.choice(trix, max(1, int(0.12 * len(trix))), replace=False)
        vmask = np.zeros(len(kd), bool); vmask[val] = True; fit = tr & ~vmask
        net = MultiDose(len(cells), len(moas), K, G).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs); lf = nn.MSELoss()
        ft, vt = to(fit), to(vmask); best = 1e9; bs = None; bad = 0
        for ep in range(args.epochs):
            net.train(); opt.zero_grad(); loss = lf(net(tFP[ft], tC[ft], tM[ft]), tY[ft])
            loss.backward(); opt.step(); sch.step()
            if (ep + 1) % 25 == 0:
                net.eval()
                with torch.no_grad(): vm = lf(net(tFP[vt], tC[vt], tM[vt]), tY[vt]).item()
                if vm < best - 1e-5: best = vm; bs = {k: v.detach().clone() for k, v in net.state_dict().items()}; bad = 0
                else:
                    bad += 1
                    if bad >= 8: break
        if bs: net.load_state_dict(bs)
        net.eval(); tet = to(te)
        with torch.no_grad(): pred[te] = net(tFP[tet], tC[tet], tM[tet]).cpu().numpy()
        log.info("fold %d/%d: %d held-out (drug,cell), val MSE %.4f", fi + 1, args.folds, int(te.sum()), best)

    rows = []
    for i in range(len(Y)):
        mp = np.linalg.norm(pred[i], axis=1); mt = np.linalg.norm(Y[i], axis=1)
        ps = np.mean([pearsonr(pred[i, k], Y[i, k])[0] for k in range(K)])
        rows.append(dict(drug=kd[i], cell_line=kc[i], doa_pred=M.dose_ordering_accuracy(mp),
                         wmvr_pred=M.weighted_mvr(mp), doa_true=M.dose_ordering_accuracy(mt),
                         delta_mse=((pred[i] - Y[i]) ** 2).mean(), pearson_delta=ps))
    res = pd.DataFrame(rows); res.to_csv("results/sciplex_nn3.csv", index=False)
    doa = res["doa_pred"].to_numpy()
    boot = [np.random.default_rng([seed, i]).choice(doa, doa.size, replace=True).mean() for i in range(500)]
    lo, hi = np.quantile(boot, [0.025, 0.975]); h1 = spearmanr(res["wmvr_pred"], res["delta_mse"]).correlation
    log.info("=== multi-dose-head model (no dose smoothness prior, %d-fold LODO) ===", args.folds)
    log.info("  DOA=%.3f [%.3f,%.3f]  wMVR=%.3f  (GT DOA=%.3f) | Pearson-delta=%.3f  MSE=%.4f",
             doa.mean(), lo, hi, res["wmvr_pred"].mean(), res["doa_true"].mean(),
             res["pearson_delta"].mean(), res["delta_mse"].mean())
    log.info("  reaches log-dose ceiling? %s | H1 Spearman(wMVR,MSE)=%.2f",
             "YES" if hi >= 1 - 1e-9 else "NO (CI below 1.0)", h1)
    pd.DataFrame([dict(n=len(res), doa=doa.mean(), doa_lo=lo, doa_hi=hi, wmvr=res["wmvr_pred"].mean(),
                       doa_true=res["doa_true"].mean(), delta_mse=res["delta_mse"].mean(),
                       pearson_delta=res["pearson_delta"].mean(), h1_rho=h1, device=dev)]).to_csv(
        "results/nn3_summary.csv", index=False)


if __name__ == "__main__":
    main()
