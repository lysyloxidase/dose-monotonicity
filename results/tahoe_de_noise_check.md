# DE magnitude noise check (lfcSE correction)

m_corr = sqrt( sum_HVG max(LFC^2 - lfcSE^2, 0) ) removes per-gene estimation-noise variance.

| cell line | n | naive DOA | naive rho | corr DOA | corr rho | corr %mono | rho(m,n_cells) |
|---|---|---|---|---|---|---|---|
| A549 | 192 | 0.720 | +0.50 | 0.722 | +0.50 | 47% | -0.32 |
| COLO 205 | 198 | 0.428 | -0.50 | 0.455 | -0.50 | 13% | -0.34 |
| HT-29 | 375 | 0.558 | +0.50 | 0.558 | +0.50 | 24% | -0.29 |

**Conclusion:** the lfcSE correction barely changes DOA and does not flip any cell line's sign; the magnitude-vs-n_cells coupling survives. So the sign is NOT estimation noise. Deciding biology vs. DESeq2/DMSO-normalization artifact needs an independent magnitude (cell-level E-distance) or an independent dataset (Sci-Plex).
