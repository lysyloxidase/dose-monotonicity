# DATA_NOTES

Empirically-verified facts about the datasets. **Do not guess** — every entry
here must be confirmed by inspecting the actual data (`ds.features`,
`adata.obs.columns`, value counts) and dated. Column-name *hypotheses* live in
`config/config.yaml` under `datasets.*.columns_hypothesis` and are promoted here
once verified.

## Tahoe-100M (`tahoebio/Tahoe-100M`)
- [ ] dose column name — hypothesis `drug_dose`; **VERIFY** via `ds.features`.
- [ ] dose values / units — expected {0.05, 0.5, 5.0} µM; confirm encoding
  (numeric vs string like `"0.05 uM"`).
- [ ] DMSO/vehicle label in the drug column — expected `DMSO`; confirm exact string.
- [ ] plate column for control matching — hypothesis `plate`; confirm it exists
  and that DMSO wells share plate/cell_line with treated wells.
- [ ] cell-count per condition at 5 µM vs lower doses (cytotoxicity signal).

## Sci-Plex (`GSE139944`)
- [ ] dose column + units (expected nM: {10, 100, 1000, 10000}).
- [ ] drug / product-name column; vehicle label.
- [ ] cell-line column (expected A549/K562/MCF7).

_Populated during Stage 2 (Tahoe pilot) and Stage 6 (Sci-Plex)._
