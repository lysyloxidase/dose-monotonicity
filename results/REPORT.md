# DoseMonotonicity — Results Report

A reproducible benchmark for **dose-response monotonicity** in virtual-cell
models. The metric library (`domo/metrics.py`: DOA / MVR / **wMVR** / Spearman,
E-distance, label-permutation null, bootstrap CI, positive-control ceiling) is
unit-tested (51 tests). Everything below is ground truth + baselines; DL models
(STATE/chemCPA/CPA) are the remaining optional GPU stage.

## Headline
1. **A549 dose response is monotonic on two independent platforms** — Tahoe
   (K=3, DESeq2) DOA **0.736** vs Sci-Plex (K=4, our CPM+log1p) DOA
   **0.746**. A clean cross-platform replication.
2. **A trivial log-dose baseline already achieves perfect dose ordering**
   (DOA 1.0). So the benchmark's teeth are in *accuracy-conditioned* monotonicity:
   `train_mean` is monotonic AND accurate (Sci-Plex acc 0.81) — a brutal bar.
3. **H1 holds**: monotonicity (wMVR) is near-orthogonal to accuracy
   (sciplex: rho(wMVR,RMSE)=-0.10 · tahoe: rho(wMVR,RMSE)=+0.05) — the metric measures something MSE/Pearson miss.
4. **H2 supported**: a learned gradient-boosted model is accurate (Sci-Plex acc 0.82, > log-dose's 0.51) yet does **not** beat the trivial log-dose baseline on ordering (DOA 0.949 [0.939, 0.959] < 1.0). It trades dose ordering for accuracy — the exact trap the benchmark exposes. (Full virtual-cell models STATE/chemCPA need a GPU.)


## Ground-truth monotonicity
**Sci-Plex** (GSE139944, K=4, 557 complete conditions; independent platform):
pooled DOA **0.744** [0.726, 0.765], permutation p=0.000999
(z=23.5).
| cell line | n | mean DOA | mean wMVR | median rho | % GT-mono |
|---|---|---|---|---|---|
| MCF7 | 184 | 0.812 | 0.136 | +0.80 | 43% |
| A549 | 187 | 0.746 | 0.178 | +0.80 | 28% |
| K562 | 186 | 0.673 | 0.259 | +0.60 | 26% |

**Tahoe** (K=3, DESeq2 DE path):
| cell line | n | mean DOA | mean wMVR | median rho | % GT-mono |
|---|---|---|---|---|---|
| A549 | 188 | 0.736 | 0.230 | +0.50 | 49% |
| HT-29 | 368 | 0.577 | 0.404 | +0.50 | 28% |
| COLO 205 | 198 | 0.423 | 0.599 | -0.50 | 11% |

Only ~32% of Sci-Plex conditions are *strictly*
monotonic — monotonicity is the tendency, violations are common (motivates the
metric → H1).

## Baselines + learned model (leave-drug-out, DOA of the prediction + accuracy)
**Sci-Plex (K=4):**
| baseline | DOA [95% CI] | perm p | wMVR | median rho | accuracy |
|---|---|---|---|---|---|
| ground_truth | 0.744 [0.722, 0.765] | 0.00498 | 0.191 | +0.80 | 1.00 |
| log_dose | 1.000 [1.000, 1.000] | 0.00498 | 0.000 | +1.00 | 0.51 |
| linear_dose | 1.000 [1.000, 1.000] | 0.00498 | 0.000 | +1.00 | 0.28 |
| nearest_drug | 0.838 [0.817, 0.860] | 0.00498 | 0.127 | +1.00 | 0.81 |
| train_mean | 1.000 [1.000, 1.000] | 0.00498 | 0.000 | +1.00 | 0.81 |
| control_nochange | 0.500 [0.500, 0.500] | 1 | 0.000 | +0.00 | 0.00 |
| permute_dose | 0.493 [0.472, 0.514] | 0.756 | 0.507 | +0.00 | 0.76 |
| learned_model | 0.949 [0.939, 0.959] | — | 0.020 | +1.00 | 0.82 |

**Tahoe (K=3):**
| baseline | DOA [95% CI] | perm p | wMVR | median rho | accuracy |
|---|---|---|---|---|---|
| ground_truth | 0.576 [0.550, 0.602] | 0.00498 | 0.412 | +0.50 | 1.00 |
| log_dose | 1.000 [1.000, 1.000] | 0.00498 | 0.000 | +1.00 | 0.41 |
| linear_dose | 1.000 [1.000, 1.000] | 0.00498 | 0.000 | +1.00 | 0.28 |
| nearest_drug | 0.348 [0.322, 0.374] | 1 | 0.665 | -0.50 | 0.80 |
| train_mean | 0.912 [0.901, 0.922] | 0.00498 | 0.077 | +1.00 | 0.83 |
| control_nochange | 0.500 [0.500, 0.500] | 1 | 0.000 | +0.00 | 0.00 |
| permute_dose | 0.496 [0.472, 0.516] | 0.632 | 0.501 | -0.50 | 0.79 |
| learned_model | 0.738 [0.720, 0.756] | — | 0.198 | +0.50 | 0.84 |

`log_dose`/`linear_dose`/`train_mean` are monotone by construction/aggregation
(DOA≈1); the honest comparison is accuracy. `nearest_drug` is accurate yet breaks
order on Tahoe (transfers COLO 205-like anti-monotonic neighbors). `learned_model`
is a CPU gradient-boosted regressor (stand-in for STATE/chemCPA, which need a GPU):
accurate but its DOA sits below 1.0 → it does not beat log-dose on ordering (H2).

### Monotonic-ground-truth subset (Sekcja 7)
Reporting on the subset where GT is strictly monotonic
(~32% of Sci-Plex conditions):
| baseline | DOA (all) | DOA (GT-monotonic) | accuracy (GT-mono) |
|---|---|---|---|
| log_dose | 1.000 | 1.000 | 0.62 |
| train_mean | 1.000 | 1.000 | 0.83 |
| nearest_drug | 0.838 | 0.874 | 0.81 |


## H1 — monotonicity ⊥ accuracy
| dataset | Spearman(wMVR,RMSE) | Spearman(wMVR,shape) | sweep | n |
|---|---|---|---|---|
| sciplex | -0.10 | -0.25 | +0.23 | 1114 |
| tahoe | +0.05 | -0.22 | +0.10 | 1508 |

All |Spearman(wMVR, RMSE)| < 0.3 → **H1 supported**. Figure:
`results/figures/h1_orthogonality.png`.

## Cytotoxicity confounder
Sci-Plex Spearman(surviving-fraction, wMVR) = +0.50. On Tahoe, more
cell death correlated with *more* monotonicity (potent drugs give clean dose
responses); see `results/tahoe_confounder_summary.md`.

## Method findings & caveats
- **Magnitude definition is decisive** (Tahoe): L2 must be on a common HVG set;
  L2 over all genes or DESeq2 `stat` is power-confounded and looks anti-monotonic.
- **COLO 205** is anti-monotonic on Tahoe's DESeq2 path (robust to noise
  correction) but Sci-Plex's clean pseudobulk shows all lines monotonic → most
  likely a DESeq2/normalization artifact, not general biology (indirect).
- The **E-distance cell pipeline** is validated on real Tahoe cells
  (`results/tahoe_cell_edist_demo.csv`); the full 3-dose cell path is HF-rate-
  limited without a token (`results/DATA_NOTES.md`).

## Figures
- `results/figures/cross_dataset_monotonicity.png` — per-cell-line + cross-platform.
- `results/figures/h1_orthogonality.png` — wMVR vs accuracy.
- `results/figures/tahoe_stage3_gt_monotonicity_confounder.png` — Tahoe GT + confounder.

## Reproduce
`make setup && make test` (metrics). Data + analysis stages: see the Makefile
(`data`, `pseudobulk`, `baselines`, `orthogonality`, `figures`); Sci-Plex needs
no HF token, Tahoe cell-level does.
