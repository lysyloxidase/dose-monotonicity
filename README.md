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
make test      # run the metrics test suite (38 tests)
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
domo/        importable, tested metric + pipeline library (metrics.py done)
scripts/     01_download … 08_make_figures (numbered pipeline stages)
tests/       test_metrics.py — synthetic-data property tests (run first)
config/      config.yaml — every path, seed, and hyperparameter
results/     main_table.csv, figures/, REPORT.md, DATA_NOTES.md
```

## Status

- [x] **Stage 0** — repo, `environment.yml`, `config.yaml`, venv, imports verified.
- [x] **Stage 1** — `domo/metrics.py` + `tests/test_metrics.py` (38 tests green;
  hardened via an adversarial multi-agent review).
- [ ] Stage 2 — Tahoe pilot pseudobulk (plate-matched DMSO controls).
- [ ] Stage 3 — ground-truth monotonicity + cytotoxicity confounder → **review gate**.
- [ ] Stages 4–8 — baselines, scale-up, Sci-Plex, DL models, H1 + report.

## Guarantees

Everything is seeded from `config.yaml`. No metric is reported without a CI. A
negative control (dose-label permutation) is always in the table. Reproduce end
to end with `make all`.
