# Stage 3 — Tahoe GT monotonicity + cytotoxicity confounder (PILOT)

Data path: precomputed plate-matched DESeq2 delta (`log2FoldChange`), magnitude
= L2. Cell lines: A549, COLO 205, HT-29. Doses (uM): [0.05, 0.5, 5.0]. Conditions (full 3-dose
series): **754**.

## Ground-truth monotonicity
| metric | mean [95% CI, bootstrap over conditions] | vs label-permutation null |
|---|---|---|
| DOA  | 0.576 [0.547, 0.601] | null≈0.500, p=0.000999, z=6.4 |
| wMVR | 0.412 [0.382, 0.444] | p=0.000999, z=-6.5 |
| Spearman (median) | 0.500 | |
| GT-monotonic (strict, DOA=1) | 28.9% (218/754) | |

Bootstrap CI here resamples **conditions** (the DE path has no cells for a
cell-level CI; that comes from the cell-level pipeline).

### Per cell line
| cell line | n | mean DOA | mean wMVR | median rho | % GT-mono |
|---|---|---|---|---|---|
| A549 | 188 | 0.736 | 0.230 | 0.50 | 49.5% |
| HT-29 | 368 | 0.577 | 0.404 | 0.50 | 28.0% |
| COLO 205 | 198 | 0.423 | 0.599 | -0.50 | 11.1% |

## Cytotoxicity confounder (Sekcja 7)
`cytotox_ratio` = surviving cell fraction at 5.0 uM vs 0.05 uM
(low = more death). Spearman(cytotox_ratio, wMVR) = **0.403**
(p=8.9e-31); Spearman(cytotox_ratio, DOA) = -0.375
(p=1.3e-26).

| subset | n | mean DOA | mean wMVR | % GT-monotonic |
|---|---|---|---|---|
| more cell death (ratio<median) | 377 | 0.684 | 0.282 | 40.1% |
| less cell death (ratio>=median) | 377 | 0.468 | 0.541 | 17.8% |

Interpretation: here **more** cell death goes with **higher** monotonicity — the
opposite of the naive "cytotox breaks the order" hypothesis. Plausible reason:
potent/cytotoxic drugs produce a strong, clearly dose-dependent response
(monotonic), while inert drugs give weak, noisy magnitudes (frequent inversions).
Note this excludes the most extreme cytotoxicity — where 5 µM has no computable
DE at all (cells gone); those conditions drop out of the complete-triple set and
are a separate, censored form of the confounder. The monotonic-GT subset
(n=218) is where model metrics will be reported to isolate model error.

## Magnitude sensitivity — the definition is decisive (artifact check)
| magnitude definition | mean DOA | mean wMVR | % strictly monotonic |
|---|---|---|---|
| ||LFC|| common HVG (used) | 0.576 | 0.412 | 29% |
| ||LFC|| all genes (confounded) | 0.625 | 0.348 | 25% |
| ||stat|| all genes (confounded) | 0.630 | 0.356 | 27% |

`m_l2_hvg` (L2 of `log2FoldChange` on a common top-2000
high-baseMean gene set, same genes at every dose) removes the gene-SET and
statistical-power confounds that make L2 over **all** genes or over **`stat`**
unreliable (`n_cells`/`n_genes_tested` peak at the middle dose). It does NOT
remove the cell-count noise floor (next section), so no DE-path variant is fully
clean — the sensitivity spread across definitions is itself a reliability warning.

## ⚠️ DE-path magnitude reliability (important)
The L2 magnitude (any variant) is confounded by a **cell-count noise floor**:
within a fixed dose, `spearman(m_l2_hvg, n_cells) = -0.41` (median over
cell×dose groups) — fewer cells inflate ‖LFC‖. Because n_cells varies across
doses (cytotoxicity), this biases the dose ordering. It is **cell-line specific**:
A549 (high n_cells) is monotonic under every magnitude definition; COLO 205 (low
n_cells) is anti-monotonic under the HVG magnitude but monotonic under the others,
and stays anti-monotonic even when cell counts are balanced across doses — so its
sign cannot be trusted from the DE path alone. **Robust conclusions** from this
pilot: A549 is monotonic; the aggregate is weakly-but-significantly monotonic
(> chance, p<0.001); monotonicity varies strongly by cell line; violations are
common. Resolving the per-cell-line sign (esp. COLO 205: real biology vs. noise)
requires the **cell-level path** — E-distance and/or equal-n subsampling, which
removes the cell-count confound.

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
