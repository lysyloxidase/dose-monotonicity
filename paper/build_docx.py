#!/usr/bin/env python
"""Build paper/preprint.docx from the manuscript content (python-docx)."""
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
doc = Document()

# US Letter, 1" margins
s = doc.sections[0]
s.page_width, s.page_height = Inches(8.5), Inches(11)
for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
    setattr(s, m, Inches(1))
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(10.5)


def para(text="", *, italic=False, size=None, align=None, bold=False, color=None, space_after=6):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    if align:
        p.alignment = align
    if text:
        r = p.add_run(text)
        r.italic, r.bold = italic, bold
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = RGBColor(*color)
    return p


def rich(parts, align=None, space_after=6):
    """parts: list of (text, bold) tuples."""
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    if align:
        p.alignment = align
    for t, b in parts:
        r = p.add_run(t); r.bold = b
    return p


def figure(path, caption_bold, caption_rest):
    doc.add_picture(str(HERE / path), width=Inches(6.3))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(10)
    r = p.add_run(caption_bold); r.bold = True; r.font.size = Pt(9)
    r2 = p.add_run(caption_rest); r2.font.size = Pt(9)


def table(headers, rows):
    t = doc.add_table(rows=1, cols=len(headers)); t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]; c.text = ""
        r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(9)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; run = cells[i].paragraphs[0].add_run(str(v)); run.font.size = Pt(9)
    doc.add_paragraph().paragraph_format.space_after = Pt(6)


# ---- title / authors ----
para("A dose-ordering metric for virtual-cell models reveals an aleatoric "
     "over-monotonicity ceiling", bold=True, size=16, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
para("[Your Name], [Co-authors] — [Affiliation]; correspondence: [email]",
     align=WD_ALIGN_PARAGRAPH.CENTER, size=10, space_after=2)
para("Preprint draft — not peer reviewed. Code: github.com/[you]/dose-monotonicity",
     align=WD_ALIGN_PARAGRAPH.CENTER, italic=True, size=9, space_after=8)

para("Scope note (honest framing). This manuscript introduces and validates a metric and reports "
     "a characterization plus a mechanistic observation. It evaluates trivial baselines and compact "
     "neural perturbation models we train ourselves; it does NOT yet evaluate the named large "
     "virtual-cell models (STATE, chemCPA, CPA), which require GPU inference (see Limitations). The "
     "title and claims are scoped accordingly.", italic=True, size=9,
     color=(0x55, 0x55, 0x55))

# ---- abstract ----
doc.add_heading("Abstract", level=1)
rich([
    ("Virtual-cell models that predict transcriptomic responses to perturbation are graded almost "
     "exclusively on per-condition accuracy (MSE, Pearson of the delta, R²), and a growing "
     "literature shows they often fail to beat trivial baselines. A complementary quality — "
     "whether a model respects the ", False), ("dose-ordering", True),
    (" structure of a titration — is not measured by any current benchmark. We introduce ", False),
    ("Dose Ordering Accuracy (DOA)", True), (" and a magnitude-weighted variant (", False),
    ("wMVR", True), ("), calibrated ordering metrics, and apply them to two independent single-cell "
     "dose-response datasets (Tahoe-100M, K=3; Sci-Plex GSE139944, K=4). We find: (i) ground-truth "
     "monotonicity is significant but only partial (~30–50% of conditions are strictly "
     "monotonic) and replicates across platforms; (ii) a trivial ", False),
    ("log-dose baseline achieves perfect ordering (DOA=1.0)", True), (" — an unbeatable ceiling; "
     "(iii) monotonicity is ", False), ("near-orthogonal to accuracy", True),
    (" (|Spearman(wMVR, MSE)| < 0.3); and (iv) across a sweep of three neural architectures × "
     "five seeds, monotonicity is ", False), ("systematically over-predicted", True),
    (" — every one of the 15 runs gives DOA ≥ 0.90 ≫ ground truth 0.74 — yet none "
     "reach the log-dose ceiling. Because the effect is invariant to architecture (including a model "
     "with independent per-dose output heads and no dose input) and seed, it is ", False),
    ("intrinsic, not architectural", True), (": models learn the monotone conditional mean while real "
     "per-condition violations are ", False), ("aleatoric", True),
    (". Consequently, a model’s ordering score is uninformative in isolation and must be reported "
     "against the ground-truth violation rate.", False),
])

# ---- 1 Introduction ----
doc.add_heading("1  Introduction", level=1)
para("Perturbation virtual-cell models (CPA, chemCPA, STATE) predict the transcriptomic effect of a "
     "drug on a cell state, and their evaluation is dominated by accuracy metrics. Ahlmann-Eltze, "
     "Huber & Anders (2025) show these models frequently fail to beat trivial predictors. Dose is a "
     "first-class variable in the field’s largest resources (Tahoe-100M: 3 doses; Sci-Plex: 4 "
     "doses), yet models treat it as an accuracy task, never as an ordering task, and no benchmark "
     "(cell-eval, PerturBench, scPerturb) asks the basic pharmacological question: does predicted "
     "response magnitude increase monotonically with dose?")
rich([("Related work. ", True),
      ("Single-cell perturbation atlases — genetic Perturb-seq (Dixit 2016; Norman 2019; Replogle "
       "2022) and chemical screens (sci-Plex; Tahoe-100M) — have driven a wave of predictive models: "
       "latent/additive (CPA, chemCPA, biolord), graph (GEARS), and transformer foundation models "
       "(scGPT, Geneformer, STATE). These are graded with accuracy metrics and harmonized suites "
       "(scPerturb, cell-eval, PerturBench); none score dose ordering. Our energy-distance magnitude "
       "follows the energy statistics of Székely & Rizzo as used by scPerturb; Tahoe deltas use "
       "DESeq2; preprocessing follows scanpy; and drug structure uses ECFP4 resolved via PubChem "
       "with RDKit.", False)])
para("We close this gap with a metric and a study. Contributions: (1) DOA/wMVR, calibrated "
     "dose-ordering metrics with a null, CIs and a sampling-noise ceiling, plus a tested reference "
     "implementation; (2) a ground-truth characterization across two platforms; (3) a demonstration "
     "that monotonicity is orthogonal to accuracy; (4) the central result that trained models "
     "over-predict monotonicity for an aleatoric reason, with its prescriptive consequence.")

# ---- 2 Results ----
doc.add_heading("2  Results", level=1)
doc.add_heading("2.1  A calibrated dose-ordering metric", level=2)
para("For a (drug, cell line) titration with ascending doses x₁<…<x_K and response "
     "magnitude m(k) (L2 norm of the vehicle-matched pseudobulk delta on a control-defined gene set, "
     "or an energy distance), DOA = fraction of dose pairs (i<j) with m(i)<m(j) (ties 0.5); wMVR = "
     "Σ_violated|m(i)−m(j)| / Σ_all|m(i)−m(j)| (flagship). Each is reported with a "
     "label-permutation null, a condition-bootstrap 95% CI, and a half-split positive-control "
     "ceiling. The reference implementation carries 55 unit tests.")

doc.add_heading("2.2  Ground-truth monotonicity is significant but partial, and replicates", level=2)
para("On Sci-Plex (K=4, 557 conditions; our CPM+log1p pseudobulk) pooled DOA is 0.745 [0.73, 0.77], "
     "permutation p≈10⁻³ (z≈23), but only ~30% of conditions are strictly monotonic; "
     "it is cell-line-dependent (MCF7 0.81 > A549 0.75 > K562 0.67). On Tahoe (K=3, DESeq2 delta) A549 "
     "is monotonic (0.74) and HT-29 weakly so (0.58). A549 replicates across the two platforms (Tahoe "
     "wMVR 0.230 vs Sci-Plex 0.176; DOA 0.736 vs 0.749) — biology, not artifact (Fig. 1).")
figure("figures/fig1_crossplatform.png", "Figure 1. ",
       "Ground-truth dose-ordering across cell lines and platforms. Left: Sci-Plex (K=4) mean DOA per "
       "cell line, all above chance. Right: A549 is measured on both datasets and replicates; COLO 205 "
       "(Tahoe only) is the lone sub-chance line, traced to a DESeq2/normalization artifact.")

doc.add_heading("2.3  The magnitude definition is decisive (a cautionary result)", level=2)
para("The magnitude estimator can flip the conclusion. On Tahoe, the L2 of DESeq2 log2FoldChange over "
     "all genes, or of the Wald statistic, is confounded by statistical power (cell count and #tested "
     "genes, which peak at the middle dose), giving spurious anti-monotonicity; restricting to a "
     "common, control-defined high-expression gene set removes it. COLO 205 appears anti-monotonic on "
     "the Tahoe DESeq2 path but not on Sci-Plex’s clean pseudobulk (all lines monotonic), "
     "indicating a normalization artifact. An adversarial audit caught a gene-selection leak (choosing "
     "genes by variance across treated doses); fixing it to vehicle-only selection changed A549 DOA "
     "negligibly (0.746→0.749), confirming robustness.")

doc.add_heading("2.4  Monotonicity is orthogonal to accuracy", level=2)
para("Across conditions, prediction monotonicity (wMVR) is near-uncorrelated with accuracy "
     "(scale-fit RMSE; shape Spearman): |Spearman(wMVR, RMSE)| ≤ 0.10 on both datasets, and a "
     "controlled pseudo-model sweep fills the entire (accuracy, monotonicity) plane (Fig. 2). A model "
     "can be accurate yet scramble dose order (nearest-MoA transfer: accuracy 0.80 but DOA 0.35 on "
     "Tahoe).")
figure("figures/fig2_orthogonality.png", "Figure 2. ",
       "Monotonicity is orthogonal to accuracy. Per-condition wMVR vs. accuracy error for predictive "
       "baselines (red) and a controlled pseudo-model sweep (grey), which spans the whole plane; "
       "|Spearman| ≤ 0.10.")

doc.add_heading("2.5  A trivial log-dose baseline is an unbeatable ordering ceiling", level=2)
para("Under leave-drug-out, log-dose and the training mean are monotone by construction (DOA≈1.0); "
     "the log-dose ceiling is exact (Table 1). Three neural models trained on-device (Apple M4 GPU / "
     "MPS) all fall short of the ceiling while remaining weakly accurate.")
para("Table 1. Baselines and a learned model, leave-drug-out on Sci-Plex (K=4). DOA is prediction "
     "monotonicity; accuracy is 1−scale-fit-RMSE.", italic=True, size=9, space_after=4)
table(["predictor", "DOA [95% CI]", "wMVR", "accuracy"], [
    ["ground truth (data)", "0.745 [0.73, 0.77]", "0.19", "—"],
    ["log-dose (trivial)", "1.000 [1.00, 1.00]", "0.00", "0.51"],
    ["training mean (trivial)", "1.000 [1.00, 1.00]", "0.00", "0.81"],
    ["nearest-MoA transfer", "0.84 [0.82, 0.86]", "0.13", "0.81"],
    ["control (δ=0)", "0.500", "0.00", "0.00"],
    ["dose-label permutation", "0.49", "0.50", "—"],
])

doc.add_heading("2.6  Over-monotonicity is intrinsic, not architectural: the aleatoric ceiling", level=2)
rich([
    ("All models predict responses more monotone than the ground truth. Across a sweep of three "
     "architectures × five seeds under a unified 5-fold leave-drug-out protocol (Table 2, Fig. 3), "
     "per-architecture DOA is 0.91–0.97 — ", False),
    ("every one of the 15 runs is ≥ 0.90, all ≫ ground-truth 0.74", True),
    (", while Pearson-delta stays 0.24–0.27. This is not an artifact of a smooth dose scalar: the "
     "model with independent per-dose heads and no dose input is among the most over-monotone (0.971). "
     "The explanation is statistical: a feed-forward model predicts the conditional mean "
     "E[δ | drug, cell, dose], which is monotone, whereas real per-condition violations are ", False),
    ("aleatoric", True),
    (" — not recoverable from drug structure, cell line and dose. Consequence: any accurate-in-mean "
     "model under-reports the true violation rate, so a model’s wMVR must be judged relative to the "
     "ground-truth wMVR.", False),
])
para("Table 2. Multi-seed sweep (3 architectures × 5 seeds, unified 5-fold leave-drug-out; Apple "
     "MPS). Ground-truth DOA = 0.743.", italic=True, size=9, space_after=4)
table(["architecture", "DOA (mean±sd)", "range", "Pearson-δ"], [
    ["v1: MoA + continuous dose", "0.967 ± 0.012", "[0.956, 0.984]", "0.27"],
    ["v2: ECFP4 + continuous dose", "0.912 ± 0.013", "[0.899, 0.929]", "0.24"],
    ["v3: ECFP4 + independent dose heads", "0.971 ± 0.003", "[0.967, 0.974]", "0.24"],
])
figure("figures/fig3_over_monotonicity.png", "Figure 3. ",
       "Trained models over-predict monotonicity, intrinsically. Left: predicted DOA (mean ± 95% CI "
       "over 5 seeds) for three architectures, all above ground truth (red) and below the trivial "
       "log-dose ceiling (green). Right: accuracy (Pearson-δ) is low — over-monotone ≠ good "
       "model.")

# ---- 3 Discussion ----
doc.add_heading("3  Discussion", level=1)
para("Monotonicity is a distinct, calibratable quality axis that accuracy-only evaluation misses, and "
     "it exposes two failure modes at once: models cannot beat a trivial log-dose prior on ordering, "
     "and their high monotonicity is a signature of predicting the conditional mean rather than "
     "capturing real structure. The prescription is concrete: report the ordering metric jointly with "
     "accuracy and against the ground-truth violation rate, and on the subset where the ground truth is "
     "itself monotonic. We contribute the metric as a pull request to cell-eval.")
doc.add_heading("3.1  Limitations", level=2)
para("(1) We evaluate trivial baselines and compact models we train; the named large models (STATE, "
     "chemCPA, CPA) are not yet evaluated (GPU inference); the aleatoric argument predicts the pattern "
     "should persist but this is untested for those models. (2) The aleatoric result is established "
     "across three architectures × five seeds on Sci-Plex pseudobulk; a second dataset and "
     "single-cell replication would harden it. (3) Monotonicity is scored on response magnitude, not "
     "the full signed profile. (4) Scale is modest (3 cell lines/dataset, 188 drugs); Tahoe uses the "
     "dataset’s DESeq2 delta, not our CPM+log1p. (5) DOA is discrete and K-dependent — cross-K "
     "comparisons use the K-robust wMVR.")

# ---- 4 Methods ----
doc.add_heading("4  Methods (summary)", level=1)
para("Datasets. Tahoe-100M: per-plate DESeq2 differential expression (log2FoldChange vs same-plate "
     "DMSO), 3 doses (0.05/0.5/5 µM), 3 cell lines; magnitude = ||LFC||₂ on the top-2000 genes "
     "by control mean expression per line. Sci-Plex (GSE139944, sci-Plex3): the 799k-cell sparse UMI "
     "matrix streamed into per-condition pseudobulk = mean over cells of log1p(count/n.umi·10⁴); "
     "vehicle-matched delta over the top-2000 vehicle-expressed genes; 4 doses (10/100/1000/10000 nM), "
     "A549/K562/MCF7. Metrics: 1000-permutation null (exact when K!≤1000), 200× condition "
     "bootstrap, half-split ceiling. Baselines: control, log-dose, linear-dose, dose-label permutation, "
     "training mean, nearest-MoA transfer; leave-drug-out. Models: conditional nets (cell-line and MoA "
     "embeddings, ECFP4 Morgan fingerprints, continuous log-dose or independent per-dose heads → "
     "2000-gene delta), AdamW, cosine schedule, early stopping, trained on Apple MPS; k-fold "
     "leave-drug-out. Reproducibility: seeded from a config; make all on CPU; the neural models add "
     "PyTorch and RDKit.")

doc.add_heading("Data and code availability", level=1)
para("Code, tests, per-condition tables and figures: github.com/[you]/dose-monotonicity. Tahoe-100M "
     "and Sci-Plex (GSE139944) are public.")

doc.add_heading("Key references", level=1)
for ref in [
    "Ahlmann-Eltze, Huber & Anders. Deep-learning perturbation predictions vs. linear baselines. Nature Methods (2025).",
    "Srivatsan et al. Massively multiplex chemical transcriptomics at single-cell resolution (sci-Plex; GSE139944). Science 367:45–51 (2020).",
    "Tahoe Bio. Tahoe-100M single-cell perturbation atlas (2025).",
    "Dixit et al. Perturb-Seq. Cell 167:1853–1866 (2016).",
    "Norman et al. Genetic interaction manifolds. Science 365:786–793 (2019).",
    "Replogle et al. Genome-scale Perturb-seq. Cell 185:2559–2575 (2022).",
    "Lotfollahi et al. Predicting cellular responses to complex perturbations (CPA). Mol. Syst. Biol. (2023).",
    "Hetzel et al. Predicting single-cell perturbation responses for unseen drugs (chemCPA). NeurIPS (2022).",
    "Roohani, Huang & Leskovec. GEARS. Nature Biotechnology 42:927–935 (2024).",
    "Piran et al. Disentanglement of single-cell data with biolord. Nature Biotechnology (2024).",
    "Cui et al. scGPT. Nature Methods 21:1470–1480 (2024).",
    "Theodoris et al. Transfer learning enables predictions in network biology (Geneformer). Nature 618:616–624 (2023).",
    "Arc Institute. STATE; cell-eval (2025).",
    "Peidli et al. scPerturb: harmonized single-cell perturbation data. Nature Methods (2024).",
    "Székely & Rizzo. Energy statistics. J. Stat. Plan. Inference 143:1249–1272 (2013).",
    "Love, Huber & Anders. DESeq2. Genome Biology 15:550 (2014).",
    "Wolf, Angerer & Theis. SCANPY. Genome Biology 19:15 (2018).",
    "Rogers & Hahn. Extended-connectivity fingerprints (ECFP). J. Chem. Inf. Model. 50:742–754 (2010).",
    "Kim et al. PubChem 2023 update. Nucleic Acids Research 51:D1373–D1380 (2023).",
    "Landrum et al. RDKit: open-source cheminformatics (2024).",
]:
    p = doc.add_paragraph(ref, style="List Number"); p.paragraph_format.space_after = Pt(2)
    for r in p.runs:
        r.font.size = Pt(9)

out = HERE / "preprint.docx"
doc.save(str(out))
print("wrote", out)
