#!/usr/bin/env python
"""Stage 7 (stronger DL): ECFP4 + deeper residual net, k-fold leave-drug-out (MPS).

Upgrades scripts/15: real molecular structure (ECFP4 Morgan fingerprints) instead
of MoA labels, a deeper residual network, and proper 5-fold leave-drug-out so
EVERY drug is predicted while held out (not a single 20% split). Tests whether a
stronger model can (a) improve accuracy and (b) reach the log-dose ordering ceiling.

Input : data/processed/sciplex_delta.npz, data/processed/sciplex_smiles.csv,
        data/processed/sciplex_pdata.parquet
Output: results/sciplex_nn2.csv (per condition) + results/nn2_summary.csv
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
    ok = 0
    for i, d in enumerate(drugs):
        smi = smiles_by_drug.get(d)
        if smi and isinstance(smi, str):
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                out[i] = np.asarray(gen.GetFingerprint(m), dtype=np.float32); ok += 1
    return out, ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--delta", default="data/processed/sciplex_delta.npz")
    ap.add_argument("--smiles", default="data/processed/sciplex_smiles.csv")
    ap.add_argument("--pdata", default="data/processed/sciplex_pdata.parquet")
    ap.add_argument("--out", default="results/sciplex_nn2.csv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=800)
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger("16_torch_v2", cfg["paths"]["logs"], cfg["logging"]["level"])
    set_seeds(cfg["project"]["seed"]); seed = cfg["project"]["seed"]
    doses = sorted(float(x) for x in cfg["datasets"]["sciplex"]["doses_nM"])

    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"

    d = np.load(args.delta, allow_pickle=True)
    delta = d["delta"].astype(np.float32)
    cell = d["cell_type"].astype(str); drug = d["drug"].astype(str); dose = d["dose"].astype(float)
    G = delta.shape[1]

    smi = pd.read_csv(args.smiles)
    smiles_by_drug = dict(zip(smi["drug"], smi["smiles"]))
    uniq_drugs = np.array(sorted(set(drug)))
    fp_u, ok = ecfp4(smiles_by_drug, uniq_drugs)
    log.info("device=%s | ECFP4 resolved for %d/%d drugs", dev, ok, len(uniq_drugs))
    drug2row = {dr: i for i, dr in enumerate(uniq_drugs)}
    fp = fp_u[[drug2row[dr] for dr in drug]]                      # (N, 2048)

    pd_ = pd.read_parquet(args.pdata)
    f = pd_.dropna(subset=["product_name"]).drop_duplicates("product_name")
    moa_col = "target" if "target" in f.columns else "pathway"
    drug2moa = dict(zip(f["product_name"], f[moa_col].astype(str)))
    moa = np.array([drug2moa.get(x, "UNK") for x in drug])
    cells = sorted(set(cell)); cell2i = {c: i for i, c in enumerate(cells)}
    moas = sorted(set(moa)); moa2i = {m: i for i, m in enumerate(moas)}
    cell_ix = np.array([cell2i[c] for c in cell]); moa_ix = np.array([moa2i[m] for m in moa])
    logd = np.log10(dose).astype(np.float32); logd = (logd - logd.mean()) / logd.std()

    class Res(nn.Module):
        def __init__(self, h, p=0.1):
            super().__init__(); self.f = nn.Sequential(
                nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h))
            self.n = nn.LayerNorm(h)
        def forward(self, x): return self.n(x + self.f(x))

    class Net(nn.Module):
        def __init__(self, n_cell, n_moa, out, h=512, nblocks=3):
            super().__init__()
            self.fp = nn.Sequential(nn.Linear(2048, 256), nn.LayerNorm(256), nn.GELU())
            self.ce = nn.Embedding(n_cell, 8); self.me = nn.Embedding(n_moa, 16)
            self.inp = nn.Linear(256 + 8 + 16 + 1, h)
            self.blocks = nn.ModuleList([Res(h) for _ in range(nblocks)])
            self.out = nn.Linear(h, out)
        def forward(self, fp, c, m, ld):
            x = self.inp(torch.cat([self.fp(fp), self.ce(c), self.me(m), ld[:, None]], -1))
            for b in self.blocks: x = b(x)
            return self.out(x)

    def to(x): return torch.as_tensor(x).to(dev)
    FP, C, Mm, D, Y = to(fp), to(cell_ix), to(moa_ix), to(logd), to(delta)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq_drugs))
    folds = np.array_split(perm, args.folds)
    pred = np.zeros_like(delta)
    for fi, test_idx in enumerate(folds):
        test_drugs = set(uniq_drugs[test_idx])
        te = np.array([dr in test_drugs for dr in drug]); tr = ~te
        # small val split from train (for best-checkpoint)
        tr_ix = np.where(tr)[0]; vrng = np.random.default_rng([seed, fi])
        val = vrng.choice(tr_ix, max(1, int(0.12 * len(tr_ix))), replace=False)
        vmask = np.zeros(len(drug), bool); vmask[val] = True
        fit = tr & ~vmask
        net = Net(len(cells), len(moas), G).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
        lossf = nn.MSELoss()
        fit_t, val_t = to(fit), to(vmask); best = 1e9; best_state = None; bad = 0
        for ep in range(args.epochs):
            net.train(); opt.zero_grad()
            loss = lossf(net(FP[fit_t], C[fit_t], Mm[fit_t], D[fit_t]), Y[fit_t])
            loss.backward(); opt.step(); sched.step()
            if (ep + 1) % 25 == 0:
                net.eval()
                with torch.no_grad():
                    vm = lossf(net(FP[val_t], C[val_t], Mm[val_t], D[val_t]), Y[val_t]).item()
                if vm < best - 1e-5:
                    best = vm; best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}; bad = 0
                else:
                    bad += 1
                    if bad >= 8: break
        if best_state: net.load_state_dict(best_state)
        net.eval()
        te_t = to(te)
        with torch.no_grad():
            pred[te] = net(FP[te_t], C[te_t], Mm[te_t], D[te_t]).cpu().numpy()
        log.info("fold %d/%d: %d held-out conditions, val MSE %.4f", fi + 1, args.folds, int(te.sum()), best)

    tdf = pd.DataFrame(dict(drug=drug, cell=cell, dose=dose))
    tdf["pred_mag"] = np.linalg.norm(pred, axis=1); tdf["true_mag"] = np.linalg.norm(delta, axis=1)
    tdf["mse"] = ((pred - delta) ** 2).mean(1)
    tdf["pearson"] = [pearsonr(pred[i], delta[i])[0] for i in range(len(pred))]
    rows = []
    for (dr, ce), g in tdf.groupby(["drug", "cell"]):
        g = g.set_index("dose")
        if not all(x in g.index for x in doses): continue
        mp = np.array([g.loc[x, "pred_mag"] for x in doses]); mt = np.array([g.loc[x, "true_mag"] for x in doses])
        rows.append(dict(drug=dr, cell_line=ce, doa_pred=M.dose_ordering_accuracy(mp),
                         wmvr_pred=M.weighted_mvr(mp), doa_true=M.dose_ordering_accuracy(mt),
                         delta_mse=g["mse"].mean(), pearson_delta=g["pearson"].mean()))
    res = pd.DataFrame(rows); res.to_csv(args.out, index=False)
    doa = res["doa_pred"].to_numpy()
    boot = [np.random.default_rng([seed, i]).choice(doa, doa.size, replace=True).mean() for i in range(500)]
    lo, hi = np.quantile(boot, [0.025, 0.975])
    h1 = spearmanr(res["wmvr_pred"], res["delta_mse"]).correlation
    log.info("=== stronger model (ECFP4 + residual, %d-fold LODO, %d conditions) ===", args.folds, len(res))
    log.info("  DOA=%.3f [%.3f,%.3f]  wMVR=%.3f  (GT DOA=%.3f) | Pearson-delta=%.3f  MSE=%.4f",
             doa.mean(), lo, hi, res["wmvr_pred"].mean(), res["doa_true"].mean(),
             res["pearson_delta"].mean(), res["delta_mse"].mean())
    log.info("  reaches log-dose ceiling? %s | H1 Spearman(wMVR,MSE)=%.2f",
             "YES" if hi >= 1 - 1e-9 else "NO (CI below 1.0)", h1)
    pd.DataFrame([dict(n=len(res), doa=doa.mean(), doa_lo=lo, doa_hi=hi, wmvr=res["wmvr_pred"].mean(),
                       doa_true=res["doa_true"].mean(), delta_mse=res["delta_mse"].mean(),
                       pearson_delta=res["pearson_delta"].mean(), h1_rho=h1, ecfp_drugs=ok,
                       reaches_ceiling=bool(hi >= 1 - 1e-9), device=dev)]).to_csv("results/nn2_summary.csv", index=False)


if __name__ == "__main__":
    main()
