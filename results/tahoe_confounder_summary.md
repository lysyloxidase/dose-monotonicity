# Stage 3 — Tahoe GT monotonicity + cytotoxicity confounder (PILOT)

Data path: precomputed plate-matched DESeq2 delta (`log2FoldChange`), magnitude
= L2. Cell lines: A549. Doses (uM): [0.05, 0.5, 5.0]. Conditions (full 3-dose
series): **170**.

## Ground-truth monotonicity
| metric | mean [95% CI, bootstrap over conditions] | vs label-permutation null |
|---|---|---|
| DOA  | 0.749 [0.702, 0.790] | null≈0.500, p=0.000999, z=10.1 |
| wMVR | 0.217 [0.167, 0.269] | p=0.000999, z=-9.7 |
| Spearman (median) | 1.000 | |
| GT-monotonic (strict, DOA=1) | 51.2% (87/170) | |

Bootstrap CI here resamples **conditions** (the DE path has no cells for a
cell-level CI; that comes from the cell-level pipeline).

## Cytotoxicity confounder (Sekcja 7)
`cytotox_ratio` = surviving cell fraction at 5.0 uM vs 0.05 uM
(low = more death). Spearman(cytotox_ratio, wMVR) = **0.214**
(p=0.0051); Spearman(cytotox_ratio, DOA) = -0.180
(p=0.019).

| subset | n | mean DOA | mean wMVR | % GT-monotonic |
|---|---|---|---|---|
| more cell death (ratio<median) | 85 | 0.788 | 0.154 | 54.1% |
| less cell death (ratio>=median) | 85 | 0.710 | 0.280 | 48.2% |

Interpretation: here **more** cell death goes with **higher** monotonicity — the
opposite of the naive "cytotox breaks the order" hypothesis. Plausible reason:
potent/cytotoxic drugs produce a strong, clearly dose-dependent response
(monotonic), while inert drugs give weak, noisy magnitudes (frequent inversions).
Note this excludes the most extreme cytotoxicity — where 5 µM has no computable
DE at all (cells gone); those conditions drop out of the complete-triple set and
are a separate, censored form of the confounder. The monotonic-GT subset
(n=87) is where model metrics will be reported to isolate model error.

## Magnitude sensitivity — the definition is decisive (artifact check)
| magnitude definition | mean DOA | mean wMVR | % strictly monotonic |
|---|---|---|---|
| ||LFC|| common HVG (used) | 0.749 | 0.217 | 51% |
| ||LFC|| all genes (confounded) | 0.643 | 0.340 | 28% |
| ||stat|| all genes (confounded) | 0.667 | 0.298 | 37% |

`m_l2_hvg` (L2 of `log2FoldChange` on a common top-2000
high-baseMean gene set, same genes at every dose) is the correct magnitude. L2
over **all** genes or over **`stat`** is confounded by statistical power
(`n_cells`, `n_genes_tested` both peak at the middle dose 0.5 µM) and understates
monotonicity.

## Caveats / what is NOT yet done (Stage-3 review gate)
- **Single cell line (A549 only).** The DE files are ordered (cell, dose, drug);
  A549 spans ~18 files. Add more files for more cell lines (Stage 5).
- **Data path = the dataset's DESeq2 pseudobulk, not our CPM+log1p.** E-distance,
  cell-level bootstrap CIs, and the positive-control ceiling need the cell-level
  download (Stage 5). CIs here resample conditions, not cells.
- **Cytotoxicity proxy = n_cells only.** The full confounder set
  (`S_score`, `G2M_score`, `phase`, `pcnt_mito`) lives in `obs_metadata` and
  needs a per-cell barcode join (Stage 5).
- Baselines (Sekcja 5) and models (Sekcja 6) are not yet run.

Figure: `results/figures/tahoe_stage3_gt_monotonicity_confounder.png`
