# DATA_NOTES

Empirically-verified facts about the datasets. Everything below was confirmed by
inspecting the actual files (Parquet schemas, row samples), not guessed.
Probed 2026-07-12.

## Tahoe-100M (`tahoebio/Tahoe-100M`) — VERIFIED

Public, **not gated**. Two things live in the repo that matter to us:

### 1. Cell-level expression shards — `data/train-*.parquet`
- 3388 shards, ~71 MB each, **28,225 cells/shard** (~95.6 M cells total = the
  QC-passed set). 10 columns:
  `genes` (list<int64>), `expressions` (list<float>), `drug`, `sample`,
  `BARCODE_SUB_LIB_ID`, `cell_line_id`, `moa-fine`, `canonical_smiles`,
  `pubchem_cid`, `plate`.
- **Expression encoding (critical):** `genes` holds gene *token ids*, `expressions`
  the matching values. `gene_metadata.parquet` maps `token_id -> gene_symbol`
  and its token ids run **3 … 62712**. Token ids **0,1,2 are special tokens, NOT
  genes** — e.g. an observed cell's `genes` started with token `1` whose
  `expressions` value was `-2.0` (a sentinel, not a count). **Rule: drop any
  entry with `token_id < 3`; the remaining entries are raw UMI counts** (values
  like 1.0, per-cell sum ~1500–5700). Normalize as: filter token≥3 →
  `normalize_total(target_sum=1e4)` → `log1p`.
- One shard ≈ one plate (shard 0 is all `plate4`). Cells of a given
  `(drug, cell_line)` on a plate are sparse (~1M/plate ÷ 95 drugs ÷ 50 lines ≈
  ~210 cells total, spread across that plate's ~36 shards). ⇒ assembling ~200
  cells/condition for a 3-dose series means downloading ~3 plates ≈ multi-GB.

### 2. Per-cell metadata — `metadata/obs_metadata.parquet`
- **100.6 M rows** (pre-QC; has a `pass_filter` col = {`full`,`minimal`}), 2294 MB.
  18 cols incl. `plate`, `sample`, `drugname_drugconc`, `drug`, `cell_line`
  (Cellosaurus `CVCL_*`), `sublibrary`, `BARCODE_SUB_LIB_ID`, `pcnt_mito`,
  `S_score`, `G2M_score`, `phase`, `cell_name`, `gene_count`/`tscp_count`/`mread_count`.
- The cytotoxicity/cell-cycle confounders (`S_score`, `G2M_score`, `phase`,
  `pcnt_mito`) live **only here**, per cell, joined to expression by
  `BARCODE_SUB_LIB_ID`.
- obs and the data shards are **not** row-aligned (obs starts `plate10`, data
  shard 0 is `plate4`; zero barcode overlap in first batches). Join by
  `BARCODE_SUB_LIB_ID`, or map dose via `sample` (below).

### DOSE — there is NO `dose` column
- Dose is embedded in **`drugname_drugconc`** as a stringified list of tuples:
  `"[('Bestatin (hydrochloride)', 0.05, 'uM')]"`. Parse with `ast.literal_eval`
  → `[(drug, dose_float, unit)]`. Units are `uM`. The three doses are
  **0.05 / 0.5 / 5.0 µM** as expected.
- **Vehicle control label = `DMSO_TF`**, encoded `"[('DMSO_TF', 0.0, 'uM')]"`
  (dose 0.0). On `plate10`, 26,176 / 1,048,576 cells (~2.5%) were `DMSO_TF`.
- `sample` (`smp_XXXX`) identifies one `(drug, dose)` applied to the cell-line
  pool and is present in **both** obs and the data shards ⇒ it is the clean dose
  key (no per-cell join needed just for dose).

### PLATE = a single dose (design confound)
- `plate10` contains **only dose 0.05** (+ DMSO at 0.0); 95 drugs + 1 DMSO =
  96 samples/plate. **A drug's 3 doses are on 3 different plates**, each with its
  own `DMSO_TF`. ⇒ plate-matched control is *per dose* (the correct DMSO is the
  one on the same plate as that dose). Dose and plate are confounded by design;
  this does not break plate-matched δ, but be aware of it.

### Annotations
- `metadata/drug_metadata.parquet`: 379 drugs — `drug`, `targets`, `moa-broad`,
  `moa-fine`, `human-approved`, `clinical-trials`, `canonical_smiles`,
  `pubchem_cid`. ⚠️ `moa-fine`/`targets` partly GPT-4o generated → weak labels.
- `cell_line`: obs & data use Cellosaurus `CVCL_*`; DE table also carries DepMap
  ids and human names (`Cell_Name_Vevo`, e.g. `A549`).

### ⭐ Precomputed plate-matched differential expression
`metadata/pseudobulk_differential_expression/train-*.parquet`
- 1026 files, ~91 MB each, 3.98 M rows/file. Columns: `gene_name`, `baseMean`,
  `log2FoldChange`, `lfcSE`, `stat`, `pvalue`, `padj`, `plate` (integer-like
  string), `n_cells_trt`, `n_cells_ctrl`, `Cell_ID_Cellosaur`, `Cell_ID_DepMap`,
  `drug`, `concentration`, `concentration_unit`, `Cell_Name_Vevo`.
- Each condition block = one `(drug, cell_line, concentration)` × ~62,710 genes;
  ~63 conditions/file → ~65k blocks total (≈ all conditions).
- **`log2FoldChange` is the plate-matched DESeq2 delta** treated-vs-same-plate-DMSO
  (`n_cells_ctrl` = that plate's DMSO count). This is a **cell-free path** to the
  response magnitude: `m_l2 = ||log2FoldChange||₂` (or `||stat||₂`, shrunken).
  `n_cells_trt` gives a **built-in cytotoxicity proxy** (its drop at 5 µM).
- `concentration` is float32 (0.05 → 0.05000000074505806) — round to 3 dp.
- Caveat: this uses DESeq2 size-factor normalization + log2FC/shrinkage, **not**
  the brief's `CPM+log1p`. It is a legitimate plate-matched delta but a different
  normalization; the cell-level path (E-distance, bootstrap CIs, positive-control
  ceiling) still requires downloading cells. We use both and cross-check.
- ⚠️ **Reliability limit (found empirically, Stage 5):** the L2 magnitude — any
  variant — is coupled to cell count: within a fixed dose,
  `spearman(||LFC||, n_cells) ≈ −0.32..−0.45`. Because `n_cells` changes across
  doses (cytotoxicity), this can bias the dose ordering, *differently per cell
  line* (A549, high n_cells → monotonic under every definition; COLO 205, low
  n_cells → anti-monotonic under HVG). **This is NOT simple estimation noise:** a
  per-gene noise-variance correction using `lfcSE`
  (`sqrt(sum max(LFC²−lfcSE²,0))`) barely changes DOA and does **not** flip COLO
  205's sign, and the coupling survives balancing n_cells across doses. So the
  coupling is either biological (potency couples cell death to response size) or
  a DESeq2 size-factor/DMSO-normalization effect. ⇒ the DE path robustly shows
  monotonicity **varies by cell line** (A549 monotonic, COLO 205 anti-monotonic),
  but **cannot decide whether COLO 205's sign is real biology or a DESeq2/DMSO
  artifact.** Deciding needs an independent magnitude (cell-level **E-distance**,
  which ignores DESeq2's model) or an independent dataset (**Sci-Plex**).
- ⛔ **HF rate limits:** many small range-reads (Parquet footer probing, obs
  row-group reads) trigger HTTP 429 "Too Many Requests" when unauthenticated.
  Full-file `hf_hub_download` is fine (used for the DE files and cell shards). The
  shard→plate index (`data/processed/shard_plate_index.parquet`, all 3388 shards,
  each = one plate, ~200–300 shards/plate) was built via footers but is fragile;
  the obs `plate`→`dose` map needed for full cell-level dose assignment is
  429-blocked without an HF token.
- File layout: DE files are ordered by (cell_line, dose, drug); each cell line
  spans ~18–28 files. Verified blocks: A549 ≈ 0–27, COLO 205 ≈ 28–41,
  HT-29 ≈ 42–61, SW480 ≈ 62+, HS-578T ≈ 82–99. Unauthenticated HF throughput
  ≈ 1.3 MB/s aggregate (~91 MB/file) — bandwidth-bound.

### Data-path strategy (consequence of the above)
- **Primary / scalable (cell-free):** precomputed DE → `m_l2` per dose → DOA/wMVR/ρ
  over many conditions; `n_cells_trt` as the cytotoxicity confounder. Cheap.
- **Cell-level (small, for the metrics DE can't give):** download a bounded set of
  cells to compute CPM+log1p pseudobulk, E-distance, bootstrap CIs, and the
  positive-control ceiling, and to cross-check the ordering vs the DE path.

## Sci-Plex (`GSE139944`, sci-Plex3 screen = GSM4150378) — VERIFIED
Independent validation set (different platform sci-RNA-seq3 + normalization).
Downloaded from NCBI FTP (`.../geo/samples/GSM4150nnn/GSM4150378/suppl/`) — no HF
rate limit. Files used:
- `..._pData.txt.gz` (85 MB) — **per-cell metadata**, R `write.table` format
  (space-sep, quoted strings; read with `sep=" ", quotechar='"'`). 799,317 cells,
  39 cols. Key: `cell` (barcode), `cell_type` ∈ {A549, MCF7, K562}, `dose`
  (nM: **0, 10, 100, 1000, 10000**), `vehicle` (bool; True = control, dose 0),
  `product_name` (drug), `n.umi`, `replicate` {rep1, rep2}, `time_point`=24,
  `culture_plate`, `target`, `pathway*`.
- `..._gene.annotations.txt.gz` — 110,984 genes: `id` (Ensembl) + `gene_short_name`;
  line order = matrix **gene index** (1-based).
- `..._cell.annotations.txt.gz` — 799,317 barcodes; line order = matrix **cell
  index** (1-based). Same order as pData (same first barcode) but join by barcode
  to be safe.
- `..._UMI.count.matrix.gz` (3.1 GB) — sparse triplets **`gene_idx<TAB>cell_idx<TAB>count`**,
  1-based. Read tab-sep with the pandas **C engine** (Python engine is far too slow
  for ~10^8+ nonzeros).

Design: 189 drugs × 3 cell lines × 4 doses; **all 564 (cell_line, drug) pairs
have the full 4-dose series** (median 264 cells/condition). Control = `vehicle`
cells of the same cell_type (dose 0). K=4 ⇒ 6 dose pairs (a stronger ordering
test than Tahoe's K=3). Pseudobulk = mean over cells of `log1p(count/n.umi*1e4)`,
streamed (see `scripts/12_sciplex_pseudobulk.py`). The magnitude gene set is the
top-2000 genes by **vehicle-control** expression (leak-free: selecting by variance
across treated doses would pick dose-responsive genes and inflate monotonicity —
an audit caught this; the fix changed A549 DOA by <0.01).
