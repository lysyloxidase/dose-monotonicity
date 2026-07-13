#!/usr/bin/env python
"""Headline figure: trained models over-predict monotonicity (DOA >> ground truth)
while staying below the trivial log-dose ceiling and only weakly accurate."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from domo.utils import load_config  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    cfg = load_config("config/config.yaml")
    R = Path("results")
    sw = pd.read_csv(R / "nn_sweep_summary.csv")   # 5 seeds x 3 architectures
    labels = {"v1_moa": "v1\nMoA, cont. dose", "v2_ecfp": "v2\nECFP4, cont. dose",
              "v3_heads": "v3\nECFP4, dose heads"}
    order = [v for v in ("v1_moa", "v2_ecfp", "v3_heads") if v in set(sw["variant"])]
    sw = sw.set_index("variant").loc[order]
    gt = float(sw["gt_doa"].mean())
    doa = sw["doa_mean"].tolist()
    lo = (1.96 * sw["doa_std"] / np.sqrt(sw["seeds"])).tolist(); hi = lo
    pear = sw["pearson"].tolist()
    names = [labels[v] for v in order]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    x = range(len(order))
    ax[0].bar(x, doa, yerr=[lo, hi], capsize=4, color="C0", alpha=0.85)
    ax[0].axhline(1.0, color="C2", ls="--", lw=1.5, label="log-dose ceiling (DOA=1.0)")
    ax[0].axhline(gt, color="C3", ls="--", lw=1.5, label=f"ground truth (DOA={gt:.2f})")
    ax[0].axhline(0.5, color="0.6", ls=":", lw=1, label="chance")
    ax[0].set_xticks(list(x)); ax[0].set_xticklabels(names, fontsize=8)
    ax[0].set(ylim=(0.4, 1.03), ylabel="predicted DOA (dose ordering)",
              title="Models OVER-predict monotonicity (5 seeds each)\n(above ground truth, below the trivial ceiling)")
    ax[0].legend(fontsize=8, loc="lower right")
    ax[1].bar(x, pear, color="C1", alpha=0.85)
    ax[1].set_xticks(list(x)); ax[1].set_xticklabels(names, fontsize=8)
    ax[1].set(ylim=(0, 0.6), ylabel="Pearson-delta (accuracy)",
              title="...yet are only weakly accurate\n(over-monotone ≠ good model)")
    fig.tight_layout()
    p = R / "figures/dl_over_monotonicity.png"
    fig.savefig(p, dpi=130); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    main()
