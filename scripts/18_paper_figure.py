#!/usr/bin/env python
"""Headline figure: trained models over-predict monotonicity (DOA >> ground truth)
while staying below the trivial log-dose ceiling and only weakly accurate."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from domo.utils import load_config  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    cfg = load_config("config/config.yaml")
    R = Path("results")
    nn = {n: pd.read_csv(R / f"{n}_summary.csv") for n in ("nn", "nn2", "nn3") if (R / f"{n}_summary.csv").exists()}
    gt = float(next(iter(nn.values()))["doa_true"].iloc[0]) if nn else 0.74
    labels = {"nn": "net v1\n(MoA, cont. dose)", "nn2": "net v2\n(ECFP4, cont. dose)",
              "nn3": "net v3\n(multi-dose head)"}
    order = [k for k in ("nn", "nn2", "nn3") if k in nn]
    doa = [nn[k]["doa"].iloc[0] for k in order]
    lo = [nn[k]["doa"].iloc[0] - nn[k]["doa_lo"].iloc[0] for k in order]
    hi = [nn[k]["doa_hi"].iloc[0] - nn[k]["doa"].iloc[0] for k in order]
    pear = [nn[k]["pearson_delta"].iloc[0] for k in order]
    names = [labels[k] for k in order]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    x = range(len(order))
    ax[0].bar(x, doa, yerr=[lo, hi], capsize=4, color="C0", alpha=0.85)
    ax[0].axhline(1.0, color="C2", ls="--", lw=1.5, label="log-dose ceiling (DOA=1.0)")
    ax[0].axhline(gt, color="C3", ls="--", lw=1.5, label=f"ground truth (DOA={gt:.2f})")
    ax[0].axhline(0.5, color="0.6", ls=":", lw=1, label="chance")
    ax[0].set_xticks(list(x)); ax[0].set_xticklabels(names, fontsize=8)
    ax[0].set(ylim=(0.4, 1.03), ylabel="predicted DOA (dose ordering)",
              title="Models OVER-predict monotonicity\n(above ground truth, below the trivial ceiling)")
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
