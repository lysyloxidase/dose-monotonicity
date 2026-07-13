#!/usr/bin/env python
"""Stage 7 (real DL): a conditional neural perturbation model, trained on Apple MPS.

A genuine "virtual-cell"-style network: predicts the full vehicle-matched
transcriptomic delta (2000 genes) from (cell line, drug MoA, log10 dose), trained
with backprop on the M4 GPU (MPS). Evaluated leave-drug-out on Sci-Plex, it gives
a REAL delta-MSE / Pearson-delta (the usual virtual-cell metrics) alongside the
monotonicity of its predicted magnitudes — so H1 (wMVR vs MSE) and H2 (vs the
log-dose ceiling) are tested on an actual trained DL model, not a stand-in.

Input : data/processed/sciplex_delta.npz (from scripts/12) + sciplex_pdata.parquet
Output: results/sciplex_nn_model.csv (per held-out condition) + summary in the log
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--delta", default="data/processed/sciplex_delta.npz")
    ap.add_argument("--pdata", default="data/processed/sciplex_pdata.parquet")
    ap.add_argument("--out", default="results/sciplex_nn_model.csv")
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--test-frac", type=float, default=0.2)
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger("15_torch_model", cfg["paths"]["logs"], cfg["logging"]["level"])
    set_seeds(cfg["project"]["seed"]); seed = cfg["project"]["seed"]
    doses = sorted(float(x) for x in cfg["datasets"]["sciplex"]["doses_nM"])

    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    log.info("device: %s", dev)

    d = np.load(args.delta, allow_pickle=True)
    delta = d["delta"].astype(np.float32)              # (N, G)
    cell = d["cell_type"].astype(str); drug = d["drug"].astype(str); dose = d["dose"].astype(float)
    G = delta.shape[1]

    # drug -> MoA/target label (feature that generalizes across drugs)
    pd_ = pd.read_parquet(args.pdata)
    f = pd_.dropna(subset=["product_name"]).drop_duplicates("product_name")
    moa_col = "target" if "target" in f.columns else "pathway"
    drug2moa = dict(zip(f["product_name"], f[moa_col].astype(str)))
    moa = np.array([drug2moa.get(x, "UNK") for x in drug])

    cells = sorted(set(cell)); cell2i = {c: i for i, c in enumerate(cells)}
    moas = sorted(set(moa)); moa2i = {m: i for i, m in enumerate(moas)}
    cell_ix = np.array([cell2i[c] for c in cell]); moa_ix = np.array([moa2i[m] for m in moa])
    logd = np.log10(dose).astype(np.float32); logd = (logd - logd.mean()) / logd.std()

    # leave-drug-out split (hold out a fraction of DRUGS)
    rng = np.random.default_rng(seed)
    uniq_drugs = np.array(sorted(set(drug)))
    test_drugs = set(rng.choice(uniq_drugs, int(len(uniq_drugs) * args.test_frac), replace=False))
    is_test = np.array([dr in test_drugs for dr in drug])
    log.info("N=%d conditions, G=%d genes | train drugs=%d, held-out drugs=%d",
             len(delta), G, len(uniq_drugs) - len(test_drugs), len(test_drugs))

    def to(x):
        return torch.as_tensor(x).to(dev)

    Xc, Xm, Xd, Y = to(cell_ix), to(moa_ix), to(logd), to(delta)
    tr = to(~is_test); te = to(is_test)

    class PerturbNet(nn.Module):
        def __init__(self, n_cell, n_moa, out, ec=8, em=24, h=512):
            super().__init__()
            self.ce = nn.Embedding(n_cell, ec); self.me = nn.Embedding(n_moa, em)
            self.net = nn.Sequential(
                nn.Linear(ec + em + 1, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.1),
                nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, out))

        def forward(self, c, m, ld):
            return self.net(torch.cat([self.ce(c), self.me(m), ld[:, None]], -1))

    net = PerturbNet(len(cells), len(moas), G).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.MSELoss()
    ctr, mtr, dtr, ytr = Xc[tr], Xm[tr], Xd[tr], Y[tr]
    net.train()
    for ep in range(args.epochs):
        opt.zero_grad()
        loss = lossf(net(ctr, mtr, dtr), ytr)
        loss.backward(); opt.step()
        if (ep + 1) % 150 == 0:
            log.info("epoch %d train MSE %.4f", ep + 1, loss.item())

    net.eval()
    with torch.no_grad():
        pred = net(Xc[te], Xm[te], Xd[te]).cpu().numpy()
    true = delta[is_test]
    tdf = pd.DataFrame(dict(drug=drug[is_test], cell=cell[is_test], dose=dose[is_test]))
    tdf["pred_mag"] = np.linalg.norm(pred, axis=1)
    tdf["true_mag"] = np.linalg.norm(true, axis=1)
    tdf["mse"] = ((pred - true) ** 2).mean(1)
    tdf["pearson"] = [pearsonr(pred[i], true[i])[0] for i in range(len(pred))]

    rows = []
    for (dr, ce), g in tdf.groupby(["drug", "cell"]):
        g = g.set_index("dose")
        if not all(x in g.index for x in doses):
            continue
        mp = np.array([g.loc[x, "pred_mag"] for x in doses])
        mt = np.array([g.loc[x, "true_mag"] for x in doses])
        rows.append(dict(drug=dr, cell_line=ce,
                         doa_pred=M.dose_ordering_accuracy(mp), wmvr_pred=M.weighted_mvr(mp),
                         rho_pred=M.dose_spearman(mp), doa_true=M.dose_ordering_accuracy(mt),
                         delta_mse=g["mse"].mean(), pearson_delta=g["pearson"].mean()))
    res = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)

    doa = res["doa_pred"].to_numpy()
    boot = [np.random.default_rng([seed, i]).choice(doa, doa.size, replace=True).mean() for i in range(500)]
    lo, hi = np.quantile(boot, [0.025, 0.975])
    h1_rho = spearmanr(res["wmvr_pred"], res["delta_mse"]).correlation
    log.info("=== neural model (leave-drug-out, %d held-out conditions) ===", len(res))
    log.info("  monotonicity: DOA=%.3f [%.3f,%.3f]  wMVR=%.3f  (true-mag DOA=%.3f)",
             doa.mean(), lo, hi, res["wmvr_pred"].mean(), res["doa_true"].mean())
    log.info("  accuracy: delta-MSE=%.4f  Pearson-delta=%.3f", res["delta_mse"].mean(), res["pearson_delta"].mean())
    log.info("  reaches log-dose ceiling (DOA=1.0)? %s", "YES" if hi >= 1 - 1e-9 else "NO (CI below 1.0)")
    log.info("  H1 on a REAL model: Spearman(wMVR, delta-MSE)=%.2f  (|rho|<0.3 -> orthogonal)", h1_rho)

    pd.DataFrame([dict(n=len(res), doa=doa.mean(), doa_lo=lo, doa_hi=hi,
                       wmvr=res["wmvr_pred"].mean(), doa_true=res["doa_true"].mean(),
                       delta_mse=res["delta_mse"].mean(), pearson_delta=res["pearson_delta"].mean(),
                       h1_rho=h1_rho, reaches_ceiling=bool(hi >= 1 - 1e-9),
                       device=dev, epochs=args.epochs)]).to_csv("results/nn_summary.csv", index=False)
    log.info("wrote results/nn_summary.csv")


if __name__ == "__main__":
    main()
