# DoseMonotonicity

A reproducible benchmark for **dose–response monotonicity** in virtual-cell
perturbation models (STATE, chemCPA, CPA, scGPT).

**The gap.** Virtual-cell models are graded on per-condition accuracy (MSE,
Pearson of the delta, R²), and a growing literature (Ahlmann-Eltze, Huber &
Anders, *Nat. Methods* 2025) shows they often fail to beat trivial baselines. No
existing benchmark measures whether a model preserves the most basic
pharmacological prior: **does predicted transcriptional response grow with
dose?** This repo supplies that metric, its statistical calibration, and an
honest baseline comparison.

**Hypotheses.**
- **H1** — monotonicity is a quality axis *weakly correlated* with MSE/Pearson;
  a model can have good MSE and still scramble the dose order.
- **H2** (expected main result, possibly negative for DL) — DL models are more
  monotonic than a label permutation, but **do not beat a log-dose baseline**
  (magnitude ∝ log concentration). A negative result here is a publishable
  result, not a project failure.

**Cytotoxicity confounder.** At high dose (5 µM) cell death can break
monotonicity *biologically* (signal loss, drift toward a universal stress /
apoptosis signature). We therefore measure **ground-truth** monotonicity
separately and report model metrics **conditional on the ground truth being
monotonic**.

## Metrics (`domo/metrics.py`)

For a fixed (drug, cell line) over ascending doses `x₁ < … < x_K`, with response
magnitude `m(k)` (either `‖δ_k‖₂` on HVGs, or the E-distance on PCA space):

| metric | definition | range |
|---|---|---|
| **DOA** | # correctly ordered dose pairs / # pairs | [0,1], random 0.5 |
| **MVR** | 1 − DOA | [0,1] |
| **wMVR** ⭐ | Σ_violated \|m(i)−m(j)\| / Σ_all \|m(i)−m(j)\| | [0,1], 0 = monotonic |
| **ρ** | Spearman(dose rank, m) | [−1,1] |

Every reported number carries a **95% bootstrap CI** (over cells) and a
**label-permutation p-value + z-score**, and is compared against a
**positive-control ceiling** (metric between two halves of the same condition —
the best achievable at the given sampling noise). These live in
`domo.metrics` alongside `e_distance`, `permutation_null`,
`bootstrap_condition_metric`, and `positive_control_ceiling`.

## Quickstart

```bash
make setup     # create .venv, install the CPU statistical stack
make test      # run the test suite (51 tests: metrics + pseudobulk + baselines)
```

No conda is required for Stages 1–6 (pure statistics; CPU/laptop). The full
`environment.yml` (scanpy, datasets, pertpy, torch, …) is needed only for data
download (Stage 2+) and DL models (Stage 7).

## Data

- **Tahoe-100M** (`tahoebio/Tahoe-100M`) — 50 cancer lines × 379 drugs × **3
  doses** (0.05 / 0.5 / 5 µM). Loaded **streaming + subsampled**; never
  downloaded whole. `moa-fine`/`targets` are partly GPT-4o-generated → weak
  labels.
- **Sci-Plex** (`GSE139944`) — 188 drugs × **4 doses** (10 nM–10 µM) on
  A549/K562/MCF7. Four dose points = a stronger ordering test; the key external
  validation set.

Empirically-verified data facts (e.g. the exact dose column name) are recorded
in [`results/DATA_NOTES.md`](results/DATA_NOTES.md) rather than guessed.

## Layout

```
domo/        importable, tested library: metrics, pseudobulk, baselines, utils
scripts/     01 tahoe-DE · 02 sci-plex · 03 tahoe-pseudobulk · 04 baselines ·
             06 confounder · 07 H1 · 09 DE-noise-check · 10 cells · 12 sci-plex-
             pseudobulk · 13 report
tests/       test_metrics.py · test_pseudobulk.py · test_baselines.py
config/      config.yaml — every path, seed, and hyperparameter
results/     REPORT.md, main_table.csv, *_gt_monotonicity.csv, DATA_NOTES.md, figures/
```

## Status

- [x] **Stage 1** — `domo/metrics.py` + tests (51 tests; adversarially reviewed).
- [x] **Stages 2–3** — Tahoe DE pseudobulk, ground-truth monotonicity + cytotoxicity
  confounder. Found the decisive **magnitude-definition** confound.
- [x] **Stage 5** — scaled to 3 Tahoe cell lines (A549 / COLO 205 / HT-29).
- [x] **Cell-level** — E-distance validated on real Tahoe cells (full 3-dose path
  HF-rate-limited without a token; see [DATA_NOTES](results/DATA_NOTES.md)).
- [x] **Stage 6** — Sci-Plex GSE139944 (K=4, 557 conditions); **A549 monotonicity
  replicates across platforms** (Tahoe DOA 0.736 ≈ Sci-Plex 0.746).
- [x] **Stage 4** — all 6 baselines, leave-drug-out, both datasets
  ([results/main_table.csv](results/main_table.csv)). log-dose & train-mean are
  trivially monotonic (DOA ≈ 1) — the bar for any model.
- [x] **H1** — monotonicity is near-orthogonal to accuracy (|Spearman| < 0.3).
- [x] **Stage 7 (DL)** — a real neural perturbation net trained on the **Apple M4
  GPU (MPS)** predicts the full 2000-gene delta; **H2** holds (DOA 0.959 < the
  log-dose ceiling; Pearson-delta 0.33) and it is *more* monotonic than reality
  (over-smoothing). Named CUDA models (STATE/chemCPA/CPA) plug into the same
  harness (`domo/models.py`).
- [x] Audited: a 5-lens adversarial review caught + fixed a real HVG data leak
  (impact negligible: A549 DOA 0.746→0.749).

Full write-up: [results/REPORT.md](results/REPORT.md). Reproduce the CPU pipeline
with `make all` (Sci-Plex needs no HF token; Tahoe cell-level does).

## Guarantees

Everything is seeded from `config.yaml`. No metric is reported without a CI. A
negative control (dose-label permutation) is always in the table. Reproduce end
to end with `make all`.
