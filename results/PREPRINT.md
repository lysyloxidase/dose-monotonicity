# A dose-ordering metric for virtual-cell models reveals an aleatoric over-monotonicity ceiling

**Authors:** [Your Name]¹, [co-authors]  ·  ¹[Affiliation]
**Correspondence:** [email]  ·  **Code:** github.com/[you]/dose-monotonicity  ·  **Preprint draft — not peer reviewed.**

> Framing note (honest scope): this manuscript introduces and validates a *metric* and reports
> a *characterization + a mechanistic observation*. It evaluates trivial baselines and compact
> neural perturbation models we train ourselves; it does **not yet** evaluate the named large
> virtual-cell models (STATE / chemCPA / CPA), which require GPU inference (see Limitations).
> Title and claims are scoped accordingly.

---

## Abstract

Virtual-cell models that predict transcriptomic responses to perturbation are graded almost
exclusively on per-condition accuracy (MSE, Pearson of the response delta, R²), and a growing
literature shows they often fail to beat trivial baselines. A complementary quality — whether a
model respects the **dose-ordering** structure of a titration (does predicted response magnitude
grow with dose?) — is not measured by any current benchmark (PerturBench, scPerturB, cell-eval),
even though dose is a defining axis of the largest perturbation atlases. We introduce **Dose
Ordering Accuracy (DOA)** and a magnitude-weighted variant (**wMVR**), simple, calibrated
ordering metrics (label-permutation null, bootstrap CIs, a positive-control ceiling), and apply
them to two independent single-cell dose-response datasets (Tahoe-100M, K=3; Sci-Plex GSE139944,
K=4). We find: (i) ground-truth monotonicity is significant but only partial (≈30–50% of
drug×cell-line conditions are strictly monotonic) and replicates across platforms; (ii) a trivial
**log-dose baseline achieves perfect ordering (DOA=1.0)** — an unbeatable ceiling; (iii)
monotonicity is **near-orthogonal to accuracy** (|Spearman(wMVR, MSE)| < 0.3), so it is a genuinely
new axis; and (iv) across a sweep of three neural perturbation architectures × five seeds, monotonicity is
**systematically over-predicted** — every one of the 15 runs gives DOA ≥ 0.90 ≫ ground-truth 0.74
— yet none reach the log-dose ceiling. Because the effect is invariant to architecture (including a
model with independent per-dose output heads and no dose input) and seed, it is **not architectural
but intrinsic**: models learn the monotone *conditional mean* while real per-condition violations
are **aleatoric** (unpredictable from drug structure, cell line and dose). Consequently, a model's ordering score is
uninformative in isolation and must be reported against the ground-truth violation rate. We also
document a magnitude-definition confound that can spuriously flip the sign of the conclusion.

---

## 1. Introduction

Perturbation "virtual-cell" models (CPA, chemCPA, scGPT, STATE) predict the transcriptomic effect
of a drug on a cell state. Their evaluation is dominated by accuracy metrics, and Ahlmann-Eltze,
Huber & Anders (2025) show that on such metrics these models frequently fail to beat trivial
predictors (training mean, additive models). Dose is a first-class variable in the field's largest
resources (Tahoe-100M: 3 doses; Sci-Plex: 4 doses), yet models treat it as an *accuracy* task
(R² on a held-out dose), never as an *ordering* task. No benchmark asks the most basic
pharmacological question: does predicted response magnitude increase monotonically with dose?

We close this gap with a metric and a study. Our contributions:

1. **DOA / wMVR** — calibrated dose-ordering metrics, with a null, CIs, and a sampling-noise
   ceiling; a tested, importable reference implementation.
2. A **ground-truth characterization** of dose-response monotonicity across two platforms, showing
   it is real, partial, cell-line-dependent, and replicable.
3. Demonstration that **monotonicity is orthogonal to accuracy** (H1) — it measures something
   MSE/Pearson miss.
4. The observation that **trained models over-predict monotonicity for an aleatoric reason** — the
   central result — and its prescriptive consequence for how the metric must be used.

## 2. Results

### 2.1 A calibrated dose-ordering metric
For a (drug, cell line) titration with ascending doses x₁<…<x_K and a response magnitude m(k)
(the L2 norm of the vehicle-matched pseudobulk delta on a control-defined gene set, or an
E-distance), we define **DOA** = fraction of dose pairs (i<j) with m(i)<m(j) (ties 0.5; K=3→3
pairs, K=4→6), **wMVR** = Σ_violated|m(i)−m(j)| / Σ_all|m(i)−m(j)| (flagship; penalizes large
inversions), and Spearman(dose-rank, m). Each is reported with a label-permutation null
(empirical p, z), a bootstrap CI, and a half-split positive-control ceiling (`domo/metrics.py`;
55 unit tests).

### 2.2 Ground-truth monotonicity is significant but partial, and replicates
On Sci-Plex (K=4, 557 complete conditions, our CPM+log1p pseudobulk) pooled DOA is
**0.745 [0.73, 0.77]**, permutation p≈10⁻³ (z≈23), but only ~30% of conditions are *strictly*
monotonic; it is cell-line-dependent (MCF7 0.81 > A549 0.75 > K562 0.67). On Tahoe (K=3, DESeq2
delta) A549 is monotonic (0.74) and HT-29 weakly so (0.58). **A549 replicates across the two
platforms and normalizations** (Tahoe wMVR 0.230 vs Sci-Plex 0.176; DOA 0.736 vs 0.749),
indicating biology rather than pipeline artifact. *[Fig. 1: per-cell-line + cross-platform;*
*`figures/cross_dataset_monotonicity.png`.]*

### 2.3 The magnitude definition is decisive (a cautionary result)
The response-magnitude estimator can flip the conclusion. On Tahoe, the L2 of DESeq2
log2FoldChange over *all* genes, or of the Wald statistic, is confounded by statistical power
(cell count and #tested genes, which peak at the middle dose), yielding spurious anti-monotonicity;
restricting to a common, control-defined high-expression gene set removes it. One line (COLO 205)
appears anti-monotonic on the Tahoe DESeq2 path but not on Sci-Plex's clean pseudobulk (where all
lines are monotonic), indicating a normalization artifact. An adversarial code audit additionally
caught a gene-selection leak (choosing genes by variance across treated doses); fixing it to
vehicle-only selection changed A549 DOA negligibly (0.746→0.749), confirming robustness.

### 2.4 Monotonicity is orthogonal to accuracy (H1)
Across conditions, the monotonicity of a prediction (wMVR) is near-uncorrelated with its accuracy
(scale-fit RMSE; shape Spearman): |Spearman(wMVR, RMSE)| ≤ 0.10 on both datasets, and a controlled
pseudo-model sweep fills the entire (accuracy, monotonicity) plane. A model can be accurate yet
scramble dose order (e.g. a nearest-MoA transfer: accuracy 0.80 but DOA 0.35 on Tahoe).
*[Fig. 2: `figures/h1_orthogonality.png`.]*

### 2.5 A trivial log-dose baseline is an unbeatable ordering ceiling (H2)
Under leave-drug-out, log-dose (m̂ ∝ log(x/x_ref)) and the training-mean response are monotone by
construction (DOA≈1.0); the trivial log-dose ceiling is exact. Three neural perturbation models we
train on-device (Apple M4 GPU / MPS) — a MoA net, an ECFP4-fingerprint residual net (rigorous
5-fold leave-drug-out), and a net with independent per-dose output heads — all fall short of the
ceiling (DOA 0.925–0.959, CIs below 1.0) while remaining weakly accurate (Pearson-delta 0.24–0.33).
So on the ordering axis, a trivial biological prior is not beaten by a trained model.

### 2.6 Over-monotonicity is intrinsic, not architectural — the aleatoric ceiling
Strikingly, all models predict responses that are **more** monotone than the ground truth. Across
a controlled sweep of three architectures × five seeds under a unified 5-fold leave-drug-out
protocol, per-architecture DOA is 0.91–0.97 (MoA/continuous 0.967±0.012; ECFP4/continuous
0.912±0.013; ECFP4/independent-dose-heads 0.971±0.003) — **every one of the 15 runs is ≥ 0.90,
all ≫ ground-truth 0.74**, while Pearson-delta stays 0.24–0.27. This is not an artifact of feeding
dose as a smooth scalar: the model with **independent per-dose output heads and no dose input** is
among the most over-monotone (0.971). The explanation is statistical, not architectural: a
feed-forward model predicts the conditional mean E[δ | drug, cell, dose], which is monotone, whereas
the real per-condition violations are **aleatoric** — not recoverable from drug structure, cell line
and dose. *[Fig. 3: models
over-predict monotonicity yet are weakly accurate; `figures/dl_over_monotonicity.png`.]*
**Consequence:** any accurate-in-mean model systematically under-reports the true dose-order
violation rate, so a model's wMVR is meaningless in isolation and must be judged **relative to the
ground-truth wMVR**.

## 3. Discussion

Monotonicity is a distinct, calibratable quality axis that the field's accuracy-only evaluation
misses, and it exposes two failure modes at once: models cannot beat a trivial log-dose prior on
ordering, and — more subtly — their high monotonicity is a signature of predicting the conditional
mean, not of capturing real dose-response structure. The prescription is concrete: report the
ordering metric jointly with accuracy and against the ground-truth violation rate, and on the
subset where the ground truth is itself monotonic. We contribute the metric to the community as a
PR to `cell-eval`.

**Limitations.** (1) We evaluate trivial baselines and compact models we train; the named large
virtual-cell models (STATE, chemCPA, CPA) are not yet evaluated (GPU inference); the aleatoric
argument predicts the pattern should persist, but this is untested for those models. (2) The
aleatoric result is established across three architectures × five seeds (15 runs) on Sci-Plex
pseudobulk; replication on a second dataset and at the single-cell level would harden it further. (3)
Monotonicity is scored on response *magnitude*, not the full signed profile. (4) Scale is modest
(3 cell lines per dataset, 188 drugs); the Tahoe path uses the dataset's DESeq2 delta, not our
CPM+log1p. (5) DOA is discrete and K-dependent — cross-K comparisons use the K-robust wMVR.

## 4. Methods (summary)

**Datasets.** Tahoe-100M (`tahoebio/Tahoe-100M`): per-plate DESeq2 differential expression
(log2FoldChange vs same-plate DMSO), 3 doses (0.05/0.5/5 µM), 3 cell lines; magnitude = ‖LFC‖₂ on
the top-2000 genes by control mean expression per line. Sci-Plex (GEO GSE139944, sci-Plex3): the
799k-cell sparse UMI matrix streamed into per-condition pseudobulk = mean over cells of
log1p(count/n.umi·10⁴); vehicle-matched delta over the top-2000 vehicle-expressed genes; 4 doses
(10/100/1000/10000 nM), A549/K562/MCF7. **Metrics/calibration:** as in §2.1; 1000-permutation null
(exact when K!≤1000), 200× condition bootstrap, half-split ceiling. **Baselines (Sekcja 5):**
control (δ=0), log-dose, linear-dose, dose-label permutation, training mean, nearest-MoA transfer;
leave-drug-out. **Models:** conditional nets (embeddings of cell line and MoA, ECFP4 Morgan
fingerprints, log-dose or per-dose heads → 2000-gene delta), AdamW, cosine schedule, val-based
early stopping, trained on Apple MPS; k-fold leave-drug-out. **Reproducibility:** everything is
seeded from a config and runs via `make all` on CPU (Sci-Plex needs no credentials); the neural
models add PyTorch (MPS/CUDA/CPU) and RDKit.

## Data and code availability
Code, tests, per-condition tables, and figures: github.com/[you]/dose-monotonicity. Tahoe-100M and
Sci-Plex (GSE139944) are public. Intermediate result tables are in `results/`.

## Key references
- Ahlmann-Eltze, Huber, Anders. *Nat. Methods* (2025) — trivial baselines in perturbation prediction.
- Srivatsan et al. *Science* (2020) — sci-Plex (GSE139944).
- Zhang et al. — Tahoe-100M.
- Lotfollahi et al. — CPA (*MSB* 2023); Hetzel et al. — chemCPA (*NeurIPS* 2022).
- Arc Institute — STATE.
- Peidli et al. — scPerturb / E-distance;  the cell-eval / PerturBench evaluation suites.
