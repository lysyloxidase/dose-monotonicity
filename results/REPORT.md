# DoseMonotonicity — Results Report

Benchmarking whether virtual-cell models preserve **dose-response monotonicity**.
Metric library (`domo/metrics.py`, DOA / MVR / **wMVR** / Spearman + E-distance +
label-permutation null + bootstrap CI + positive-control ceiling) is unit-tested
(45 tests). This report covers the **ground-truth** monotonicity of the data
(baselines and DL models are the next stage).

## Headline
- **A549 dose response is monotonic on TWO independent platforms**: Tahoe
  (K=3, DESeq2 delta) mean DOA **0.736** vs Sci-Plex (K=4, our CPM+log1p
  pseudobulk) mean DOA **0.746** — a clean cross-platform replication.
- On Sci-Plex, **all three cell lines are monotonic** (K=4): mean DOA
  **0.744** [0.726, 0.765], label-permutation p=0.000999
  (z=23.5); wMVR p=0.000999. Yet only ~32%
  are *strictly* monotonic — **monotonicity is the tendency, violations are
  common** (this is exactly why the metric is needed → supports H1).

## Sci-Plex (GSE139944, K=4, 557 complete conditions) — independent validation
| cell line | n | mean DOA | mean wMVR | median rho | % GT-mono |
|---|---|---|---|---|---|
| MCF7 | 184 | 0.812 | 0.136 | +0.80 | 43% |
| A549 | 187 | 0.746 | 0.178 | +0.80 | 28% |
| K562 | 186 | 0.673 | 0.259 | +0.60 | 26% |

Cytotoxicity confounder: Spearman(surviving-fraction, wMVR) = +0.50.

## Tahoe (K=3, DE path) — for comparison
| cell line | n | mean DOA | mean wMVR | median rho | % GT-mono |
|---|---|---|---|---|---|
| A549 | 188 | 0.736 | 0.230 | +0.50 | 49% |
| HT-29 | 368 | 0.577 | 0.404 | +0.50 | 28% |
| COLO 205 | 198 | 0.423 | 0.599 | -0.50 | 11% |

**Caveat:** Tahoe uses the dataset's DESeq2 `log2FoldChange`; the magnitude has a
cell-count coupling and **COLO 205 comes out anti-monotonic** there. That sign is
robust to noise correction but does **not** appear on Sci-Plex's clean pseudobulk
(all lines monotonic) — so COLO 205's Tahoe anti-monotonicity is most likely a
DESeq2/normalization artifact, not general biology. (COLO 205 is not in Sci-Plex,
so this is indirect; direct confirmation needs Tahoe cell-level E-distance, which
is HF-rate-limited — see DATA_NOTES.)

## Method notes
- Magnitude definition is decisive: L2 must be on a **common HVG set**; L2 over
  all genes or DESeq2 `stat` is power-confounded and understates monotonicity.
- The E-distance cell pipeline is validated on real Tahoe cells
  (`results/tahoe_cell_edist_demo.csv`).

## What's next
- H1 (metric orthogonality vs MSE/Pearson), the 6 baselines (esp. log-dose), and
  the DL models (STATE / chemCPA / CPA).

Figures: `results/figures/cross_dataset_monotonicity.png`,
`results/figures/tahoe_stage3_gt_monotonicity_confounder.png`.

## H1 — monotonicity is orthogonal to accuracy

Per-condition, for the predictive baselines (nearest_drug, train_mean), the monotonicity of a prediction (wMVR) is only weakly correlated with its accuracy (scale-fit RMSE = MSE stand-in; shape Spearman = Pearson-delta stand-in). A controlled pseudo-model sweep spans the whole (accuracy, monotonicity) plane.

| dataset | Spearman(wMVR, RMSE) | Spearman(wMVR, shape) | sweep Spearman | n |
|---|---|---|---|---|
| sciplex | -0.10 | -0.25 | +0.23 | 1114 |
| tahoe | +0.05 | -0.22 | +0.10 | 1508 |

**H1 SUPPORTED**: |Spearman(wMVR, RMSE)| < 0.3 — monotonicity and accuracy are near-orthogonal, so a dedicated dose-ordering metric measures something MSE/Pearson miss (e.g. log_dose has perfect DOA but only moderate accuracy; nearest_drug is accurate but breaks order on Tahoe). Figure: `results/figures/h1_orthogonality.png`.

