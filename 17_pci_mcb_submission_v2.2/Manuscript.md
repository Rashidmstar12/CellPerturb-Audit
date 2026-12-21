# CellPerturb-Audit: A Validated Four-Layer Framework and Reliability Audit of Cellular Perturbation Models Across External Human Perturb-seq Cohorts

**Rashid Kadayil**¹ (corresponding author) and **Sivaranjani Chanemougame**¹

¹ Department of Biotechnology, Pondicherry University, Puducherry, 605014, India  
Corresponding author: Rashid Kadayil (rashidmstar@pondiuni.ac.in; ORCID: 0009-0009-6398-4557)  
Co-author: Sivaranjani Chanemougame (sivaranjanick4763@pondiuni.ac.in; ORCID: 0009-0005-2014-5439)

---

## Abstract

Evaluating cellular perturbation prediction models on held-out human cells requires separating genuine target-specific biology from mean-shift inheritance, gene-level heteroscedasticity, output defects, differential-expression (DE) pseudoreplication, and vocabulary limits. We present CellPerturb-Audit (v2.2.1), an MIT-licensed Python toolkit and command-line interface implementing a four-layer evaluation framework validated by six positive and negative controls (C1–C6). We audit 249 held-out targets (596 perturbation-context pairs) across three non-cancer human Perturb-seq cohorts absent from documented perturbation fine-tuning lists: EndoC-βH1 beta cells (GSE273677, CRISPRi), four-donor leave-one-donor-out primary CD4+ T cells (GSE314342, CRISPRi), and resting or LPS-stimulated primary macrophages (GSE327644, CRISPR-Cas9 knockout). On decoder-independent signed precision at top 50 (SP@50), CellGemma-E4B trailed context-trained Ridge (0.91% vs 10.64% beta, 0.32% vs 6.10% T, 1.67% vs 8.75% pooled macrophages; permutation *p* = 0.0002). However, mechanism controls showed unweighted Ridge SP@50 is perturbation-independent: test shuffling retained 65.8% in beta cells and 96.7%–103.4% in primary T cells and macrophages, training-outcome shuffling retained 6.09%–9.21%, a zero-feature top-50 highly variable coin-flip prior reached 12.05%–17.15%, and zero of five cross-cohort linear transfers reached significance. Under development-SD *z*-scoring, Ridge (0.10%–0.20%) and CellGemma (0.04%–0.27%) collapsed to shuffled controls (0.06%–0.21%). None of the 13 Stage-2 decoders improved Pearson *r* over context R5, and matched full-8,192-token dual-T4 runs (*n* = 24 paired sealed R5 cases) showed greedy decoding (*T* = 0.0) failed to resolve truncation (54.2%), contradictions (50.0%), looping (25.0%), or low SP@50 (1.08% vs 1.33% sampled, *p* = 0.447; *z*-scored 0.08%). For zero-shot PIE, four-donor moderated-*t* DE (*n* = 3,157) preserved 3.49× |Δp| enrichment (AUPRC 0.01033) while collapsing conditional log2FC ρ from +0.550 (Wilcoxon, 30.6% sparse) to −0.053 (86.5% overall predicted down). Systema perturbation-centered centroid accuracy stayed near chance across full-cohort pseudobulk models, yet revealed bounded discrimination inside STATE's 24 stronger Replogle-covered macrophage targets (28/249 [11.2%] overall coverage; stronger macrophage L2 shift, *p* = 0.0032) for STATE ST-SE (raw 0.665/0.643, *p* ≤ 0.018; LPS *z* = 0.676, *p* = 0.025; despite ~11.4× RMS over-dispersion, wR² ≈ −19) and PIE (raw 0.638/0.594; wR² = −3.4 to −3.7). Code, frozen predictions, tests, and derived summaries support full offline CPU reproduction.

**Keywords:** Single-cell transcriptomics; Perturb-seq; Perturbation prediction; Foundation models; Calibrated metrics; Reproducibility; Benchmark auditing

---

## 1. Introduction

Single-cell pooled CRISPR perturbation screens (Perturb-seq) [1] originated largely in immortalized cancer cell lines such as K562 and RPE1 [2, 3], and have recently expanded into disease-relevant human systems including pancreatic beta-cell lines [4], primary CD4+ T cells profiled across multiple donors [5], and primary macrophages in resting and inflammatory states [6]. In parallel, perturbation prediction models have progressed from graph neural networks and compositional autoencoders [7, 8] to single-cell foundation models pretrained on tens of millions of cells [9–11]. Three recent architectures exemplify distinct paradigms: CellGemma-E4B, an autoregressive gene-token language model emitting signed residual differentially expressed gene (DEG) lists relative to an empirical shift [12]; Perturbation is Everything (PIE), a continuous Perceiver IO model predicting native mean-per-cell (mpc) shifts (Δp), log2 fold changes (log2FC), and DE probabilities [13]; and STATE, a bidirectional cell-set transformer paired with learned state embeddings and pretrained Replogle closed-vocabulary checkpoints [14].

Several independent benchmarks have cautioned that deep-learning perturbation models often fail to surpass simple linear or additive baselines [15–17]. Large-scale evaluations have documented this pattern across 27 methods and 29 datasets [16], 13 methods and 25 datasets [17], out-of-distribution splits [18–20], differential-expression classification [21], drug-response mechanism fidelity [22], and perturbation reliability filtering [23], extending earlier standardized benchmarking efforts [24–28]. At the same time, two influential *Nature Biotechnology* papers sharpened the metric debate: Systema demonstrated that standard perturbation metrics reward systematic shared variation across perturbations and proposed perturbation-centered discrimination metrics [29], whereas Miller et al. [30] argued that deep-learning models can outperform uninformative baselines on DEG-weighted, calibrated metrics assessed via Dynamic Range Fraction (DRF) and interpolated-duplicate positive controls. Very recently, concurrent forensic work (AuditCell V1/V2, December 2026) examined CellGemma-E4B mathematically across all 13 bundled Stage-2 ExpressionDecoder MLPs, SMILES serialization, null-perturbation non-inversion, and batch-padding parity on Tahoe-100M and K562 profiles [31, 32], while downstream adaptations such as CAR-CellGemma have already begun fine-tuning CellGemma on primary T-cell Perturb-seq screens including GSE314342 [33].

Despite rapid benchmarking progress, existing studies rarely combine empirical reference-budget curves, variance-standardized and supervision-matched residual nulls, autoregressive output-integrity checks, replicate-aware DE, and calibrated perturbation-centered metrics in one reusable package. As a result, five practical questions remain open on primary human cells: whether unweighted residual rankings reflect target-specific biology rather than gene-variance and batch structure; whether full-length greedy decoding eliminates CellGemma's truncation and looping defects; whether any released Stage-2 decoder improves over context references; whether replicate-level DE alters fold-change fidelity in zero-shot continuous models; and whether Systema-style or calibrated metrics uncover genuine signal missed by global correlation.

Here, we introduce CellPerturb-Audit (v2.2.1), an installable, MIT-licensed Python library and CLI implementing a prospectively specified, locally version-locked four-layer evaluation framework validated against six positive and negative controls (C1–C6). Alongside our confirmatory audit of CellGemma-E4B, PIE, and STATE across 249 held-out targets in three non-cancer human cohorts, we report post-confirmatory extensions directly addressing metric calibration, supervision asymmetry, full-length greedy decoding, and four-donor replicate-aware DE.

---

## 2. Materials and Methods

### 2.1 Protocol Locking, Outcome-Blind Freeze, and Post-Confirmatory Extensions

Primary endpoints, target-disjoint cohort splits, reference budgets, pinned model revisions, baselines, and cluster-aware decision rules were written and locally version-locked before confirmatory unblinding and verified by SHA-256 checksums. Because no external public study registry record was created prior to execution, this design is prospectively specified and locally version-locked rather than externally preregistered [34]. Ground-truth matrices remained sealed until all 1,592 CellGemma generations, 596 PIE predictions, and all eligible STATE outputs passed SHA-256 freezing. Documented post-unblinding amendments affected only secondary analyses (STATE native mpc scale alignment, donor- and state-specific development calibration, and portable path handling) without changing frozen predictions or primary residual-ranking endpoints. All subsequent extensions (Supplementary Tables S14–S19: validation controls C1–C6, supervision-asymmetry controls, four-donor replicate-aware DE and mechanistic dissection, matched full-8,192-token dual-T4 greedy versus sampled runs, and the Systema and calibrated-metrics evaluation) were executed strictly as post-confirmatory analyses while leaving all locked confirmatory artifacts unchanged.

### 2.2 Human Perturb-seq Cohorts and Target-Disjoint Splits

Three publicly released non-cancer human Perturb-seq cohorts spanning distinct lineages, donor designs, and CRISPR modalities were audited with zero cross-cohort target overlap (Table 1):

1. Pancreatic beta-cell line (EndoC-βH1, GSE273677; CRISPRi): Zim3-KRAB-dCas9 CRISPRi targeting type 2 diabetes GWAS coding-variant genes and ribosome-associated quality control (RQC) genes [4] (19,138 genes shared with CellGemma). After excluding 25 pilot-development conditions, remaining targets were partitioned without overlap into 42 development, 10 validation, and 22 sealed test perturbations (13 GWAS, 9 RQC; *C* = 22, *n* = 22).
2. Primary human CD4+ T cells (GSE314342; four-donor CRISPRi): Genome-scale CRISPRi in resting primary human CD4+ T cells from four healthy donors [5] (17,995 shared genes). Targets with ≥50 cells per donor were split without overlap into 935 development, 10 validation, 19 pilot, and 60 blind confirmatory test perturbations across all four donors (*C* = 60 target clusters, *n* = 240 pairs). For each held-out donor, all references and linear fits used only the remaining three donors and only the 935 disjoint development targets, enforcing simultaneous leave-one-donor-out (LODO) and unseen-perturbation generalization.
3. Primary human CD14+ macrophages (GSE327644; CRISPR-Cas9 KO cross-modality arm): Virus-like particle CRISPR-Cas9 knockout screen in resting and LPS-stimulated macrophages from a single healthy donor [6] (17,995 shared genes). All 554 eligible perturbations were split into 277 development, 110 validation, and 167 sealed test targets evaluated in both states (*C* = 167, *n* = 334). Because CellGemma-E4B was fine-tuned on CRISPRi/a with a knockdown prompt, macrophages were analyzed prospectively as a separate cross-modality arm.

**Table 1.** Human Perturb-seq cohorts, perturbation modalities, and target-disjoint confirmatory partitions.

| Human cell system | GEO accession | Modality and evaluation arm | Shared genes | Dev / Val / Test targets | Confirmatory pairs (*n*) | Clusters (*C*) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| EndoC-βH1 beta-cell line | GSE273677 | CRISPRi (primary in-modality) | 19,138 | 42 / 10 / 22 (13 GWAS, 9 RQC) | 22 | 22 |
| Primary CD4+ T cells (4 donors) | GSE314342 | CRISPRi (primary in-modality, LODO) | 17,995 | 935 / 10 / 60 (×4 donors) | 240 | 60 |
| Primary CD14+ macrophages (resting, LPS; 1 donor) | GSE327644 | CRISPR-Cas9 KO (cross-modality arm) | 17,995 | 277 / 110 / 167 (×2 states) | 334 (167 resting, 167 LPS) | 167 |

### 2.3 Expression Scales, Nested References, and Replicate-Aware DE

To ensure matched-scale comparisons, every cohort was prepared on two expression scales. The pseudobulk scale pools raw UMIs per perturbation or control group, normalizes to counts per 10,000 (CP10k) over the shared model-vocabulary subset, and applies log1p(CP10k), matching CellGemma prompts, Stage-2 decoders, and pseudobulk baselines. The mean-per-cell (mpc) scale applies full-transcriptome (36,601-gene) CP10k and log1p per cell before averaging, matching PIE and STATE natively. Direct reconstruction of GSE273677 from raw GEO counts verified that the 19,138-gene subset retains 93.2% (GWAS) and 93.4% (RQC) of UMIs, giving nearly identical deltas (*r* = 0.9998, top-50 Jaccard = 0.949; Supplementary Material Section S8).

Empirical mean-shift references spanned a nested hierarchy: external zero-shot R0 averages four cancer cell-line CRISPRi screens (K562, RPE1, HepG2, Jurkat) [2, 3]; target-context R1–R5 average nested prefixes of 5%, 10%, 25%, 50%, and 100% of each cohort's disjoint development split. Non-negativity clipping, max(control + reference, 0) − control, enforced biological bounds. Operational cell-level Wilcoxon DE labels (using deterministic first-in-lane non-targeting control caps of 2,000 cells in macrophages and 800 in T cells) were contrasted against a fixed-prior (d0 = 4) median-variance moderated one-sample *t*-test approximating Smyth (2004) [35] across the four independent CD4+ T-cell donors (per-target Benjamini–Hochberg FDR < 0.05 [36]), directly addressing single-cell pseudoreplication [37].

### 2.4 Models, Information-Access Controls, and the cellperturb-audit Toolkit

- CellGemma-E4B (google/cellgemma-e4b, revision 6212145e, Apache 2.0) [12] ran in native BF16 (maximum 8,192 new tokens, *T* = 0.7, seed 42) across 1,592 confirmatory generations (170 HuggingFace Transformers, 1,422 vLLM 0.34.0 on A100 GPUs). All 13 bundled official Apache 2.0 Stage-2 ExpressionDecoder MLPs (k562, jurkat, parse, rpe1, hepg2, tisch, norman, vcc, dong, emeraldbay, l1000, sciplex, tahoe) were SHA-256-verified and evaluated offline on CPU. In a post-confirmatory lock, 36 sealed R5 targets (12 beta, 12 T-cell, 12 macrophage) plus 10 development smoke prompts (46 total) were queued for matched full-8,192-token decoding on dual Tesla T4 GPUs (Transformers 5.20.2, emulated BF16, finite logits verified, batch size 2 with left-padding after pilot out-of-memory failures at batch sizes 4 and 6). Both runs terminated deterministically at the Kaggle GPU wall-time cap (24/46 greedy completed, 26/46 sampled completed), yielding an exact outcome-blind paired intersection of 24 sealed R5 cases (6 beta, 12 T-cell [3 per donor], 6 macrophage [3 resting, 3 LPS]; seed 20261218) comparing greedy (*T* = 0.0) versus sampled (*T* = 0.7, seed 42) decoding (Supplementary Table S17). Because AuditCell V2 demonstrated left-padding sensitivity at batch size ≥2 [32], we disclose batch size 2 explicitly alongside our 89.3% (1,422/1,592) unpadded vLLM confirmatory runs and earlier batch-size-1 diagnostic checks (Supplementary Material Section S8).
- PIE (arc-pie 1.0.1, commit f6da9607, zero-shot) [13] covered 596/596 pairs natively on mpc (18,172 shared genes in beta cells; 17,780 in T cells and macrophages after validity filtering in confirmatory pseudobulk-aligned summaries, versus 17,887 via direct case-insensitive symbol intersection in CD4+ T-cell Supplementary Tables S16 and S19, a 107-gene universe difference).
- STATE (SE-600M with pretrained ST-SE-Replogle and ST-HVG-Replogle checkpoints, zeroshot/k562) [14] covered 28/249 targets (11.2%) across 1,835–1,904 highly variable genes on native mpc. Auditing all eight pretrained Replogle sub-checkpoints confirmed the identical 2,024-target closed vocabulary (Supplementary Table S12).
- Linear and information-access controls: Primary Layer 2 context-trained Ridge (α = 1.0, intercept) used 6–7 pre-inference features (baseline expression, four external cell-line shifts, and cohort indicators). Because Ridge accesses paired development outcomes whereas CellGemma R5 receives only an aggregate shift and zero-shot PIE/STATE receive no target-context outcomes, we added zero-pairing aggregate-only baselines (majority-sign top-50 highest-SD development genes), 20-fit training-outcome-shuffled Ridge, nested R1–R5 learning curves, and five zero-shot cross-cohort transfer Ridge models (Supplementary Table S15).
- Reusable software toolkit (cellperturb-audit v2.2.1): All core audit layers were packaged into an MIT-licensed, pip-installable Python library with zero coupling to study-specific scripts. Its CLI (`cellperturb-audit`) provides four commands: `audit` (full four-layer evaluation generating machine-readable audit cards), `validate-controls` (C1–C6 control suite on any dataset), `parse-text` (canonical signed-token integrity auditing), and `verify-paper` (offline in-repo SHA-256 verification of frozen predictions, all 13 Stage-2 decoders, revision artifacts, and Supplementary Tables S14–S19).

### 2.5 Four-Layer Framework, Validation Controls (C1–C6), and Calibrated Metrics

1. Layer 1 (Reference dependence): Full-transcriptome Pearson *r* achieved solely by clipped R0 and nested R1–R5.
2. Layer 2 (Signed residual ranking; primary confirmatory endpoint): Decoder-independent SP@50 (fixed denominator 50) comparing predicted residual rankings against observed minus clipped R5 on raw and leakage-free development-SD *z*-scored residuals, tested against Ridge and a 1,000-draw without-replacement coverage-preserving pure-rank null.
3. Layer 3 (Operational output integrity): EOS termination, 8,192-token truncation, cross-sign contradictions, severe duplicate looping (>30%), bare-sign bursts, sign balance, true vocabulary violations, and pairwise top-50 signed Jaccard mode collapse.
4. Layer 4 (Continuous, calibrated, and biological fidelity): Official 13-decoder evaluation, out-of-fold development-calibrated reconstruction, prospective DE AUPRC [38] and 10-bin expected calibration error (ECE) [39], extreme fold-change (log2FC > +5 vs < −5) sparsity stratification, on-target directional metrics, MSigDB Hallmark v2024.1.Hs pathway fidelity [40] with leave-one-target-out (LOTO) influence and 100 abundance-matched random sets, and STATE vocabulary selection bias.

We validated this framework with six positive and negative controls (C1–C6; Supplementary Table S14) across all four cohort arms: reference-only (C1), 100-permutation identity shuffling (C2), synthetic residual injection via planted top-*K* and continuous mixing (C3), controlled sign reversal (C4), controlled output truncation (C5), and variance-matched random priors including top-50 highly variable gene (HVG) coin-flip signs (C6).

To address the Systema and calibrated-metrics literature directly (Supplementary Table S18), we implemented two artifact-free Layer 4 metrics inside the toolkit's calibration module:
- Systema-style perturbation-centered centroid accuracy (CA, also termed PDS) [29] under L1, L2, and cosine distance in raw and development-SD *z*-scored space, with exact tie-aware scoring so constant zero-residual baselines score exactly 0.50. For zero-shot PIE and STATE, we applied true cohort-mean perturbation centering (subtracting cohort mean observed and predicted profiles separately) without subtracting a shared external reference vector, eliminating shared-reference cosine inflation.
- DEG-weighted calibrated metrics (weighted MSE, weighted *R*² versus baseline, weighted cosine similarity) and Dynamic Range Fraction (DRF) [30]. On all cohorts we evaluated interpolated-duplicate positive controls; on four-donor GSE314342 we additionally constructed a true biological positive control by taking the leave-one-donor-out mean of the other three human donors predicting the held-out fourth donor, using leakage-free three-donor DEG weights.

### 2.6 Cluster-Aware Statistical Inference

Because T-cell targets repeat across four donors (*C* = 60, *n* = 240) and macrophage targets repeat across two states (*C* = 167, *n* = 334), primary paired inferences used target-cluster resampling (5,000-resample cluster bootstrap 95% CIs and two-sided 5,000-permutation cluster sign-flip tests; minimum *p* = 0.0002) with within-family Benjamini–Hochberg FDR control [36] (*m* = 4 in-modality CRISPRi; *m* = 6 macrophage KO arm). All confirmatory scripts reproduced 4,175 outputs identically across Linux (Python 3.13) and Windows (Python 3.12), and the full automated test suite (86 pytest tests) passed offline [41].

---

## 3. Results

### 3.1 Integrity Verification and Framework Validation (C1–C6)

Integrity verification confirmed 18/18 locked confirmatory files intact, 7/7 matching pre-unblinding prediction hashes, 1,592/1,592 CellGemma outputs with zero missing IDs or prompt-hash mismatches, 596/596 finite PIE predictions, 28/249 STATE-supported targets, and 86/86 passing automated tests.

All six framework validation controls behaved cleanly across every cohort arm (Supplementary Table S14; Figure 6A). Reference-only R5 (C1) achieved full Layer 1 Pearson *r* (0.044–0.289) with exact 0.00% Layer 2 residual SP@50. Identity shuffling (C2, 100 permutations) confirmed that Ridge retained 65.8% in EndoC-βH1, 102.1% in CD4+ T cells, 103.4% in resting macrophages, and 96.7% in LPS macrophages of its unweighted SP@50. Synthetic residual injection (C3) yielded strictly monotonic dose-response curves from 0.00 to 1.00 for both planted top-*K* (*K* = 0 to 50) and continuous mixing (α = 0 to 1) on raw and *z*-scored SP@50. Controlled sign reversal (C4) collapsed oracle SP@50 from 1.00 to 0.00 while preserving 1.00 unsigned overlap. Controlled truncation (C5) scaled fixed-denominator SP@50 linearly (*L* = 5→0.10, 10→0.20, 25→0.50, 50→1.00). Critically, variance-matched coin-flip random selection on the top-50 highest-variance development genes (C6) inflated unweighted SP@50 to 12.05%–17.15% (84.7–127.9× uniform chance), collapsing to 0.04%–0.07% (0.39–0.49×) once residuals were *z*-scored.

### 3.2 Primary Residual Ranking and Supervision-Asymmetry Decomposition

On confirmatory unweighted SP@50 (Figure 1; Table 2; Supplementary Table S1), CellGemma-E4B trailed context-trained Ridge regression in every cohort, donor, and state: 0.91% vs 10.64% in EndoC-βH1 (−9.73 pp, 95% CI −11.91 to −7.64, *p* = 0.0002, *q* = 0.0004), 0.32% vs 6.10% in four-donor CD4+ T cells (−5.78 pp, 95% CI −6.26 to −5.28, *p* = 0.0002, *q* = 0.0004; replicated in all four donors), and 1.67% vs 8.75% in pooled macrophages (−7.09 pp, 95% CI −7.67 to −6.50, *p* = 0.0002, *q* = 0.0002; resting 1.59% vs 8.02%, LPS 1.74% vs 9.49%). Direct-target exclusion widened the beta-cell gap (0.64% vs 10.73%, −10.09 pp) and left T-cell (0.31% vs 6.14%) and macrophage (1.66% vs 8.76%) gaps unchanged. Relative to the pure-rank null (0.08%–0.14%), mean CellGemma lifts were positive (+0.23 to +1.53 pp) but strongly right-skewed, with negative median cluster differences in both CRISPRi cohorts (beta cells −0.09 pp, Wilcoxon *p* = 0.115; T cells −0.04 pp, *p* = 0.067).

**Table 2.** Confirmatory primary Layer 2 signed precision at top 50 (SP@50) and direct-target exclusion sensitivity (Supplementary Tables S1, S12).

| Cohort and modality arm | *C*, *n* | CellGemma R5 | Ridge R5 | Pure-rank null | CG − Ridge (pp, 95% CI) | Perm *p* / *q* | Target-excluded CG vs Ridge |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| EndoC-βH1 beta cells (CRISPRi) | 22, 22 | 0.91% | 10.64% | 0.13% | −9.73 (−11.91, −7.64) | 0.0002 / 0.0004 | 0.64% vs 10.73% |
| Primary CD4+ T cells (CRISPRi, LODO) | 60, 240 | 0.32% | 6.10% | 0.08% | −5.78 (−6.26, −5.28) | 0.0002 / 0.0004 | 0.31% vs 6.14% |
| Primary macrophages, resting (KO) | 167, 167 | 1.59% | 8.02% | 0.14% | −6.43 (−7.09, −5.75) | 0.0002 / 0.0002 | 1.58% vs 8.02% |
| Primary macrophages, LPS (KO) | 167, 167 | 1.74% | 9.49% | 0.14% | −7.75 (−8.67, −6.81) | 0.0002 / 0.0002 | 1.74% vs 9.50% |
| Primary macrophages, pooled (KO) | 167, 334 | 1.67% | 8.75% | 0.14% | −7.09 (−7.67, −6.50) | 0.0002 / 0.0002 | 1.66% vs 8.76% |

Mechanism and information-access controls (Supplementary Tables S12, S15) showed that Ridge's unweighted advantage did not arise from pairing target identities with outcomes. In beta cells, a two-column library-only indicator (GWAS vs RQC, zero gene features) scored 12.91%, whereas removing library indicators dropped Ridge to 4.91% and library-specific R5 dropped Ridge to 5.09%. Across all seven evaluation slices (EndoC-βH1, four CD4+ T-cell donors, resting and LPS macrophages), destroying covariate-outcome pairing during Ridge training retained 6.09%–9.21% unweighted SP@50, and a zero-feature majority-sign prior over the top-50 highest-SD development genes beat Ridge on all seven slices (11.20%–17.56%). Under fair test-SD *z*-scoring, zero of five zero-shot cross-cohort transfer Ridge models reached significance (*p* = 0.071–0.673). When evaluated on *z*-scored observed residuals (Supplementary Table S12), refit Ridge (0.18% beta, 0.10% T, 0.16% resting macrophages, 0.20% LPS macrophages; *p* = 0.079–1.000 vs row-shuffled controls at 0.06%–0.21%) and CellGemma's existing signed rankings (0.27%, 0.09%, 0.04%, 0.12%) were comparable to null controls; CellGemma never significantly exceeded its own 1,000-draw *z*-scored pure-rank null (*p* = 0.268 beta, 0.434 T, 0.642 LPS, and below null in resting *p* = 0.0002 and pooled macrophages *p* = 0.0086).

![](Figures/Figure%201.png)

**Figure 1.** Confirmatory primary residual ranking (SP@50), direct-target exclusion sensitivity, and four-donor leave-one-donor-out generalization. (A) Primary SP@50 (%) comparing context-trained Ridge, CellGemma-E4B (R5), and the 1,000-draw empirical pure-rank null (95% cluster-bootstrap CIs; vertical dotted line separates in-modality CRISPRi cohorts from cross-modality macrophage KO arm). (B) Direct-target exclusion sensitivity. (C) Per-donor LODO replication across all four held-out primary CD4+ T-cell donors.

### 3.3 Autoregressive Defects, Engine Audit, and Full-8,192-Token Greedy Decoding

Across all 1,592 confirmatory CellGemma generations (Supplementary Table S10; Figure 2), 62.0% (987/1,592) reached the 8,192-token limit without EOS termination. Three cohort-specific defect signatures appeared: beta-cell R5 (Transformers, *n* = 22) showed 95.5% truncation, 95.5% cross-sign contradictions (86.4% in top 50, median rank 13), and 31.8% bare-sign bursts; macrophages showed 83.8%–86.5% truncation, 76.7%–84.2% severe duplicate looping (>30% duplicates) under both engines, and cross-target mode collapse (13.8% resting and 13.0% LPS pairwise top-50 signed Jaccard vs 4.4% and 4.9% observed); CD4+ T cells (vLLM) terminated frequently (76.3%–89.3% EOS) yet emitted 91.1%–97.7% upregulated genes. Within the resting macrophage R0 shared stratum (alphabetical split: 38 Transformers vs 129 vLLM), EOS (15.8% vs 10.1%, *p* = 0.383), contradictions (50.0% vs 58.9%, *p* = 0.356), and SP@50 (1.00% vs 1.12%, *p* = 0.707) showed no statistically significant gap, though engine and cohort remain confounded in pooled summaries.

![](Figures/Figure%202.png)

**Figure 2.** Post-confirmatory inference-engine audit and generative failure modes across CellGemma generations. (A) Resting macrophage R0 alphabetical split (38 Transformers vs 129 vLLM). (B) Representative operational failure-mode rates across 4 of 19 strata (Supplementary Table S10). (C) Matched development comparison across 10 identical prompts.

To test directly whether sampling temperature (*T* = 0.7) caused low accuracy or operational defects, our matched full-8,192-token dual-T4 experiment (*n* = 24 paired sealed R5 cases, identical Transformers 5.20.2 engine, emulated BF16, batch size 2; Supplementary Table S17; Figure 6C) demonstrated that greedy decoding (*T* = 0.0) did not rescue performance or reliability. Greedy and sampled runs achieved SP@50 of 1.08% vs 1.33% raw (paired −0.25 pp, 95% CI −0.67 to +0.17, *p* = 0.447; frozen A100: 0.83%) and 0.08% vs 0.08% *z*-scored (*p* = 1.000; A100: 0.17%). In fact, greedy runs exhibited numerically worse defect rates than sampled runs on these 24 cases: truncation 54.2% vs 41.7% (EOS 45.8% vs 58.3%), contradictions 50.0% vs 33.3% (100% in beta cells), and severe duplicate looping 25.0% vs 8.3% (50.0% in macrophages). Pairwise top-50 signed Jaccard between greedy and sampled outputs was only 0.1924 (greedy vs A100: 0.1873; sampled vs A100: 0.1256).

### 3.4 Reference-Budget Curves and All-13 Official Stage-2 Decoders

In 20-repeat nested CPU curves (R1–R5; Figure 3B), reference-only Pearson *r* grew monotonically with development targets in every cohort (beta cells 0.128→0.289; macrophages 0.050–0.052→0.108–0.110; T cells across all four donors). In 100-condition GPU stress curves (Figure 3A; Supplementary Table S6), truncated beta-cell and macrophage generations overwrote the input reference and stayed near *r* ≈ 0 (0.018 and 0.003 at R5), whereas short EOS-terminated T-cell runs left ~96% of genes untouched and passively rose with the reference (−0.024→+0.061) while SP@50 stayed flat (0.14%–0.29%).

Complementary to AuditCell V2's mathematical and synthetic truncation-coupling audit of all 13 ExpressionDecoder MLPs [32], our offline empirical benchmark on external non-cancer human cohorts (Supplementary Table S12) showed that none of the 13 released Google Stage-2 decoders improved mean Pearson *r* over context R5: all 13 were significantly worse in beta cells (R5 = 0.2893; decoders −0.0015 to 0.0707, all *p* = 0.0002) and pooled macrophages (R5 = 0.1089; decoders 0.0010 to 0.0161, all *p* = 0.0002), while 4/13 were significantly worse in CD4+ T cells (R5 = 0.0439; best decoder vcc = 0.0431, *p* = 0.874). Out-of-fold development-calibrated CellGemma reconstruction also failed to beat magnitude-calibrated shuffled controls (beta 0.1156 vs 0.1275, *p* = 0.23; T 0.0255 vs 0.0234, *p* = 0.087; macrophages 0.0194 vs 0.0196, *p* = 0.946). Results were invariant to clipping, the 550-gene truncation floor, and contradiction-resolution policy (maximum SP@50 shift ≤ 0.025 pp; Figure 3C; Supplementary Table S7).

![](Figures/Figure%203.png)

**Figure 3.** Reference-budget dependence stress curves and parser sensitivity. (A) 100-condition GPU stress curves (R0→R5) comparing clipped reference-only *r* against K562-decoded CellGemma *r*. (B) Nested 20-repeat CPU reference-only curves (R1→R5). (C) Contradiction-policy parsing sensitivity (Supplementary Table S7).

### 3.5 Cross-Architecture Audit of PIE, Replicate-Aware DE, and STATE

On PIE's native mpc scale (Figure 4; Supplementary Tables S8, S11–S11c), global Δp Pearson *r* was near zero in every cohort (−0.0001 beta, −0.0018 T, +0.0058 macrophages), and predicted DE probabilities were miscalibrated (ECE = 0.316–0.360 vs empirical prevalence 0.27%–1.49%). Extreme predicted fold changes were 100% one-sided positive (log2FC > +5: 21.0% beta, 35.7% T, 34.4% macrophages vs 0.00% < −5) and concentrated sharply in low-expression deciles D1–D3 (96.2%–100%). Yet PIE |Δp| achieved 11.14× (AUPRC 0.1018) and 4.85× (0.0131) prospective DE enrichment over prevalence in beta cells and macrophages (trailing Ridge in T cells: 1.65× vs 2.34×), and retained exploratory macrophage Hallmark concordance (20/50 pathways FDR < 0.05; mean *r* = 0.1220 vs random 0.0710; mean Spearman ρ = 0.0668; *TYK2* LOTO lowered IFN-α by 76% and IFN-γ by 47%, whereas Apical junction remained stable at *r* = 0.326, minimum LOTO *r* = 0.297; Figure 5A).

![](Figures/Figure%204.png)

**Figure 4.** Secondary cross-architecture audit of PIE and STATE. (A) Prospective DE AUPRC fold-enrichment over cohort prevalence. (B) Baseline expression-decile concentration of PIE log2FC > +5 (0.00% < −5 in all cohorts). (C) STATE zeroshot/k562 ST-SE and ST-HVG native mpc Pearson *r* over supported targets (28/249) vs clipped R0 and R5.

Comparing cell-level and donor-level DE in primary CD4+ T cells clarified an apparent contradiction in PIE's fold-change accuracy (Supplementary Tables S16, S19; Figure 6D). Replacing cell-level Wilcoxon DE (significant in at least one donor, *n* = 43,912) with four-donor empirical-Bayes moderated-*t* DE (FDR < 0.05, *n* = 3,157; 4.2% Jaccard overlap, with 95.6% of cell-level calls failing donor-level FDR) preserved PIE |Δp| enrichment (3.49×; AUPRC 0.01033, exceeding R0 at 2.41× and Ridge at 2.59×) but inverted the conditional log2FC Spearman correlation from +0.5497 (59.77% sign agreement) to −0.0529 (38.55% agreement). Direct on-target knockdown checks confirmed zero sign-orientation error (96.49% of 57 shared targets observed negative, median log2FC = −3.0366; 80.7% of PIE Δp values negative). Stratification by baseline expression traced the high cell-level correlation to sparse-tail trans-acting calls (<0.05 CP10k; 30.6% of calls, 13,438/43,876), where 91.26% were observed upregulated and 100.0% were predicted upregulated by PIE (55.74% with log2FC > +5), yielding log2FC ρ = +0.556 (91.26% match) despite negative correlation in native Δp (ρ = −0.2936, 6.27% sign agreement). Removing genes below 0.05 CP10k from cell-level Wilcoxon calls (*n* = 30,438) reduced log2FC ρ from +0.5497 to +0.0645 (45.83% match). In donor-replicated moderated-*t* DE (25 direct on-target and 3,132 trans-acting calls), 99.71% (3,123/3,132) of trans-calls were expressed (≥0.05 CP10k; only 9 sparse calls remained), and PIE exhibited a global log2FC downregulation prior predicting negative shifts on 86.71% of expressed trans-DEGs (12.52% match on observed-up genes vs 84.61% on observed-down genes; log2FC ρ = −0.0741; native Δp ρ = +0.0454, 48.19% match).

On-target total-expression directional accuracy (Table 3; Supplementary Table S5) remained below the trivial always-downregulate baseline (86.8%–95.5%) for every evaluated model. For pretrained STATE zeroshot/k562, only 28/249 targets (11.2%) fell inside the 2,024-target Replogle vocabulary across all eight sub-checkpoints (Supplementary Table S12), with macrophage selection bias toward stronger perturbations (mean L2 3.362 vs 2.937, Mann–Whitney *p* = 0.0032). On native mpc Pearson *r*, ST-SE trailed context R5 in every cohort (beta 0.208 vs 0.219; macrophages 0.031 vs 0.129; T-cell *MZF1* −0.018 vs 0.102; Supplementary Table S9).

**Table 3.** Separated total-expression on-target evaluation (Supplementary Table S5). Sample counts reflect perturbed genes in shared universes (22/22 beta, 228/240 T, 326/334 pooled macrophages).

| Cohort (*n* pairs) | Scale | Obs. downreg. prev. (Trivial acc.) | Model | Pred. downreg. | Overall dir. agreement | Two-dir. balanced acc. |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| EndoC-βH1 (22) | pb | 95.5% | R5 / Ridge | 36.4% / 40.9% | 40.9% / 45.5% | 0.691 / 0.714 |
| EndoC-βH1 (22) | pb | 95.5% | CellGemma official / dev-cal. | 63.6% / 54.5% | 68.2% / 59.1% | 0.833 / 0.786 |
| EndoC-βH1 (22) | mpc | 95.5% | PIE (clipped) vs Ridge (mpc) | 77.3% vs 50.0% | 72.7% vs 54.5% | 0.381 vs 0.762 |
| CD4+ T cells (228) | pb | 92.5% | R5 / Ridge | 60.5% / 58.8% | 60.1% / 58.3% | 0.315 / 0.306 |
| CD4+ T cells (228) | pb | 92.5% | CellGemma official / dev-cal. | 61.0% / 61.0% | 60.1% / 60.1% | 0.318 / 0.318 |
| CD4+ T cells (228) | mpc | 93.0% | PIE (clipped) vs Ridge (mpc) | 73.3% vs 39.5% | 78.5% vs 39.9% | 0.639 vs 0.328 |
| Macrophages pooled (326) | pb | 86.8% | R5 / Ridge | 46.3% / 44.2% | 49.4% / 48.5% | 0.532 / 0.551 |
| Macrophages pooled (326) | pb | 86.8% | CellGemma official / dev-cal. | 52.5% / 46.0% | 53.1% / 46.6% | 0.505 / 0.468 |
| Macrophages pooled (326) | mpc | 86.8% | PIE (clipped) vs Ridge (mpc) | 81.9% vs 47.6% | 74.8% vs 51.8% | 0.455 vs 0.570 |

![](Figures/Figure%205.png)

**Figure 5.** Exploratory target-cluster-aware MSigDB Hallmark v2024.1.Hs pathway concordance (A), out-of-fold development-calibrated CellGemma vs shuffled controls (B), and PIE |Δp| DE AUPRC stratified by operational target sets (C).

### 3.6 Calibrated-Metrics and Systema Evaluation

Applying artifact-free Systema perturbation-centered centroid accuracy (CA) and DEG-weighted calibrated metrics (weighted *R*² versus baseline, weighted cosine similarity, and DRF) yielded a balanced picture across models and cohorts (Table 4; Supplementary Table S18; Figure 6B):

- Full-cohort pseudobulk models remained at chance in primary human cells: across CD4+ T cells, resting macrophages, and LPS macrophages, Ridge, training-shuffled Ridge, the top-50 HVG random-sign baseline, CellGemma R5 signed ranks, and the median of all 13 CellGemma decoders all clustered at CA L2 ≈ 0.498–0.525 (*p* = 0.925–1.000) with weighted *R*² ≤ 0. Even in EndoC-βH1, Ridge (CA L2 raw = 0.606, *p* = 0.166; *z* = 0.587, *p* = 0.247; weighted *R*² = +0.031) reflected GWAS/RQC library structure (training-shuffled Ridge CA cosine *z* = 0.604).
- True biological cross-donor ceiling (CD4+ T cells): predicting each held-out CD4+ T-cell donor from the empirical mean of the other three human donors achieved CA L2 raw = 0.542 (*p* = 0.032), *z* = 0.512 (*p* = 0.443), weighted cosine 0.102, and weighted *R*² = −0.629, empirically illustrating how subtle single-donor residual predictability is in primary resting T cells.
- Full-cohort zero-shot PIE: after removing shared external-reference subtraction, PIE's weighted cosine moved modestly above the external R0 mpc reference (+0.043 vs −0.072 beta; +0.011 vs −0.019 T; +0.028 vs −0.127 resting macrophages; +0.025 vs −0.114 LPS macrophages), while full-cohort CA L2 remained non-significant (0.495–0.534, all *p* ≥ 0.115) and weighted *R*² remained negative (−0.230 to −0.485).
- Bounded positive discrimination inside STATE's 24 covered macrophage targets: on native mpc over the exact 24 stronger Replogle-overlapping targets (*n* = 24 per state), pretrained STATE ST-SE discriminated perturbation identity significantly above chance (CA L2 raw = 0.665, *p* = 0.0105, *z* = 0.592, *p* = 0.132 in resting macrophages; raw = 0.643, *p* = 0.0175, *z* = 0.676, *p* = 0.0245 in LPS macrophages), outperforming matched-subset mpc Ridge (0.498–0.502) and R5 (0.500). Notably, PIE on the same 24 stronger targets also rose (CA L2 raw = 0.638, *p* = 0.0425, CA cosine *z* = 0.685 in resting macrophages; 0.594, CA cosine *z* = 0.658 in LPS macrophages). Yet STATE ST-SE exhibited ~11.4-fold RMS over-dispersion (RMS 0.2468 vs observed 0.0216), yielding weighted *R*² ≈ −18.6 to −19.5 despite positive centroid ordering.

<!-- PAGEBREAK -->

**Table 4.** Selected Systema perturbation-centered centroid accuracy (CA L2, raw and development-SD *z*-scored) and DEG-weighted calibrated metrics (Supplementary Table S18, artifact-free native scales). Complete rows including L1, absolute bracketed 95% CIs, DRF, guarded recovery fraction (undefined when positive control weighted *R*² ≤ 0), and all 52 individual rows for the 13 CellGemma Stage-2 decoders appear in Supplementary Table S18.

| Cohort | Model (scale) | *n* | Pearson *r* | CA L2 raw (*p*) | CA L2 *z* (*p*) | CA cos *z* | wR² vs base | wCos (base) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| EndoC-βH1 | Ridge R5 (pb) | 22 | 0.176 | 0.606 (0.166) | 0.587 (0.247) | 0.755 | +0.031 | 0.175 (0.000) |
| EndoC-βH1 | CellGemma R5 rank (pb) | 22 | −0.012 | 0.500 (1.000) | 0.500 (1.000) | 0.526 | −0.012 | −0.011 (0.000) |
| EndoC-βH1 | PIE (mpc vs R0) | 22 | 0.000 | 0.519 (0.754) | 0.478 (0.766) | 0.513 | −0.230 | 0.043 (−0.072) |
| CD4+ T cells | Bio 3-donor LODO (pb) | 240 | 0.048 | 0.542 (0.032) | 0.512 (0.443) | 0.512 | −0.629 | 0.102 (0.000) |
| CD4+ T cells | Ridge R5 (pb) | 240 | 0.002 | 0.500 (0.998) | 0.500 (0.999) | 0.505 | −0.001 | 0.000 (0.000) |
| CD4+ T cells | CellGemma R5 rank (pb) | 240 | 0.001 | 0.500 (1.000) | 0.500 (0.999) | 0.503 | −0.002 | 0.003 (0.000) |
| CD4+ T cells | PIE (mpc vs R0) | 240 | −0.002 | 0.495 (0.811) | 0.497 (0.850) | 0.498 | −0.485 | 0.011 (−0.019) |
| Resting mac. | Ridge R5 (pb) | 167 | 0.000 | 0.500 (0.995) | 0.500 (0.993) | 0.499 | −0.005 | −0.021 (0.000) |
| Resting mac. | CellGemma R5 rank (pb) | 167 | 0.005 | 0.500 (0.993) | 0.500 (0.998) | 0.509 | −0.019 | 0.019 (0.000) |
| Resting mac. | PIE (mpc vs R0) | 167 | 0.006 | 0.533 (0.152) | 0.513 (0.571) | 0.520 | −0.374 | 0.028 (−0.127) |
| Resting mac. (*n*=24) | STATE ST-SE (mpc vs R5) | 24 | 0.030 | **0.665 (0.011)** | 0.592 (0.132) | 0.583 | −18.63 | 0.060 (0.107) |
| Resting mac. (*n*=24) | PIE subset (mpc vs R5) | 24 | 0.037 | **0.638 (0.043)** | 0.611 (0.100) | 0.685 | −3.42 | 0.083 (0.107) |
| Resting mac. (*n*=24) | Ridge subset (mpc vs R5) | 24 | 0.101 | 0.502 (0.990) | 0.498 (0.987) | 0.556 | −0.005 | 0.102 (0.107) |
| LPS mac. | Ridge R5 (pb) | 167 | 0.004 | 0.499 (0.975) | 0.499 (0.980) | 0.512 | −0.002 | −0.001 (0.000) |
| LPS mac. | CellGemma R5 rank (pb) | 167 | −0.002 | 0.498 (0.925) | 0.500 (0.993) | 0.493 | −0.024 | −0.001 (0.000) |
| LPS mac. | PIE (mpc vs R0) | 167 | 0.006 | 0.534 (0.115) | 0.521 (0.364) | 0.555 | −0.401 | 0.025 (−0.114) |
| LPS mac. (*n*=24) | STATE ST-SE (mpc vs R5) | 24 | 0.032 | **0.643 (0.018)** | **0.676 (0.025)** | 0.665 | −19.50 | 0.073 (0.128) |
| LPS mac. (*n*=24) | PIE subset (mpc vs R5) | 24 | 0.041 | 0.594 (0.137) | 0.583 (0.190) | 0.658 | −3.71 | 0.088 (0.128) |
| LPS mac. (*n*=24) | Ridge subset (mpc vs R5) | 24 | 0.126 | 0.498 (0.991) | 0.502 (0.993) | 0.498 | −0.008 | 0.110 (0.128) |

![](Figures/Figure%206.png)

**Figure 6.** Post-confirmatory framework validation, calibrated Systema evaluation, full-8,192-token greedy decoding, and replicate-aware DE dissection. (A) Variance-matched top-50 HVG coin-flip control (C6, Supplementary Table S14) versus context-trained Ridge (Supplementary Table S12) on raw and development-SD *z*-scored SP@50 across all four cohort arms (dashed line: ~0.13% uniform chance). (B) Systema perturbation-centered centroid accuracy (CA L2, *z*-scored; bracketed 95% cluster-bootstrap CIs; square marker denotes the 13-decoder point median without a single bootstrap CI; Supplementary Table S18) across full-cohort pseudobulk models, the biological 3-donor LODO positive control (CD4+ T cells), and STATE ST-SE or PIE on the 24 stronger Replogle-covered macrophage targets (dashed line: 0.50 chance). (C) Matched full-8,192-token dual-T4 comparison (*n* = 24 paired sealed R5 cases; Supplementary Table S17) between greedy (*T* = 0.0), sampled (*T* = 0.7, seed 42), and frozen A100 runs across truncation, contradictions, severe duplicate looping (>30%), raw SP@50, and *z*-scored SP@50. (D) Mechanistic dissection of PIE conditional Spearman ρ in primary CD4+ T cells (Supplementary Tables S16, S19), comparing log2FC versus native Δp across all cell-level Wilcoxon calls (*n* = 43,912, including 36 on-target), trans-only sparse tail (<0.05 CP10k, *n* = 13,438, 55.7% log2FC > +5), trans-only expressed Wilcoxon calls (≥0.05 CP10k, *n* = 30,438), and trans-only expressed donor-replicated moderated-*t* calls (*n* = 3,123; excludes 25 on-target and 9 sparse calls; 86.7% predicted down).

---

## 4. Discussion

Rather than reducing evaluation to a single leaderboard score, our four-layer audit reconciles apparently conflicting conclusions in recent perturbation benchmarks [15–17, 29, 30] by separating metric artifacts, generative failure modes, and genuine localized signal. Packaging these controls into an installable MIT-licensed toolkit (cellperturb-audit) allows models to be audited offline under identical checks.

### 4.1 Variance Concentration and Supervision Asymmetry

Context-trained Ridge outperformed CellGemma by 5.78–9.73 pp on unweighted SP@50, yet training-shuffled Ridge, identity-shuffled Ridge, GWAS/RQC batch indicators, and a zero-feature top-50 HVG coin-flip control (12.05%–17.15%) showed that unweighted rankings primarily reward variance concentration and pooled-batch drift. Under development-SD standardization (*z*-scoring), both Ridge and CellGemma dropped to shuffled-control levels (0.06%–0.21%), and zero of five cross-cohort zero-shot transfers reached significance.

### 4.2 Intrinsic Autoregressive Failure Modes

Matched full-8,192-token dual-T4 runs (*n* = 24 paired sealed R5 cases) ruled out *T* = 0.7 sampling as the primary cause of CellGemma's truncation (54.2% greedy vs 41.7% sampled), contradictions (50.0% vs 33.3%), duplicate loops (25.0% vs 8.3%), or near-null SP@50 (1.08% vs 1.33%, *z*-scored 0.08%). Together with AuditCell V2's mathematical characterization of Stage-2 decoder truncation coupling and SMILES fragility [32], and noting downstream fine-tuning initiatives such as CAR-CellGemma [33], our empirical external benchmark of all 13 bundled Google Stage-2 decoders demonstrates that zero-shot transfer of base CellGemma-E4B requires substantial architectural or domain adaptation before generalizing to primary non-cancer human cells.

### 4.3 Pseudoreplication and Sparsity Bias in Continuous Models

Our four-donor CD4+ T-cell dissection (Supplementary Tables S16, S19) shows that PIE |Δp| genuinely captures DE magnitude and salience (3.49× donor-replicated enrichment, beating R0 and Ridge), whereas its apparent +0.55 conditional log2FC correlation under cell-level Wilcoxon DE was created by the 30.6% sparse-tail calls (<0.05 CP10k, 55.74% log2FC > +5), where native Δp actually correlated negatively (−0.2936, 6.27% direction match). On expressed donor-replicated DEGs (≥0.05 CP10k), PIE defaulted to a downregulation prior (86.71% predicted down), leaving direction match near chance in native Δp (48.19%). These findings extend recent DE-classification and calibration studies [21, 23] by showing that replicate-level DE filtering and expression-decile stratification are mandatory before interpreting conditional fold-change correlations.

### 4.4 Bounded Signal Under Calibrated Perturbation-Centered Metrics

Consistent with Systema [29] and Miller et al. [30], pretrained STATE ST-SE recovered statistically significant perturbation-centered centroid accuracy (CA L2 raw 0.643–0.665, LPS *z*-scored 0.676, *p* = 0.025) on its 24 stronger Replogle-overlapping macrophage targets, and PIE rose similarly on that same subset, despite trailing R5 on global Pearson *r* and suffering ~11.4× RMS over-dispersion (wR² ≈ −19). Conversely, outside Replogle's 2,024-target vocabulary (88.8% of our targets) and across full cohorts of primary resting T cells (where even the true three-donor biological positive control reached only CA L2 raw = 0.542 and *z* = 0.512), perturbation-specific predictability remains sharply bounded.

### 4.5 Limitations

Several limitations apply to these conclusions: (1) Ridge had paired development-outcome access unavailable to CellGemma, PIE, and STATE, which Supplementary Table S15 controls address directly; (2) primary CellGemma runs used pooled pseudobulk inputs at *T* = 0.7, and the matched full-8,192-token greedy versus sampled check used batch size 2 left-padding on emulated-BF16 T4 GPUs (disclosed explicitly given AuditCell V2's left-padding finding [32]; 89.3% of confirmatory runs used unpadded vLLM); (3) cohort-specific native CellGemma decoders trained on these three external datasets do not exist; (4) cloud-credit depletion split CellGemma engines across Transformers (170) and vLLM (1,422) in a cohort-confounded manner; (5) macrophages derive from one donor under Cas9 KO (kept as a separate cross-modality arm); and (6) our protocol was locally version-locked rather than externally preregistered, and non-overlap applies strictly to documented perturbation fine-tuning lists. We make no claim of universal failure across all future foundation models.

---

## 5. Conclusions

By pairing a reusable, validated four-layer audit toolkit (cellperturb-audit v2.2.1) with pre-unblinding SHA-256 locking across 249 held-out targets in three non-cancer human Perturb-seq cohorts, this audit distinguishes passive variance and sparse-tail inflation from intrinsic generative defects, over-dispersion, and localized signals such as PIE |Δp| enrichment (3.49× under donor-replicated DE) and STATE ST-SE or PIE discrimination on strong, covered macrophage targets. Standardizing perturbation evaluations around variance-standardized residual controls, autoregressive output-integrity checks, replicate-aware DE filtering, and calibrated perturbation-centered metrics provides a clearer baseline for assessing model generalization in primary human cells.

---

## Declarations

### Ethics Approval and Consent to Participate
This study is a secondary computational analysis of publicly available, de-identified human single-cell transcriptomic datasets deposited in NCBI GEO (GSE273677, GSE314342, GSE327644) under their original institutional ethics approvals. No new human participants, biological specimens, or animal experiments were involved, and additional ethics approval or informed consent was not required.

### Data and Code Availability
All three experimental cohorts are publicly available from NCBI GEO (GSE273677, GSE314342, GSE327644). The installable cellperturb-audit Python toolkit (v2.2.1), unit tests, locked protocols, frozen predictions, all 13 bundled Apache-2.0 Stage-2 decoders, analysis scripts, and Supplementary Tables S1–S19 are openly archived alongside the companion archive of six derived experimental NPZ summary matrices (CellPerturb-Audit-Experimental-Data-NPZ-v2.1.1.zip). The public source repository is available at https://github.com/Rashidmstar12/CellPerturb-Audit and the versioned reproducibility archive (code, frozen predictions, bundled Stage-2 decoders, and companion derived experimental summary matrices) is deposited on Zenodo at https://doi.org/10.5281/zenodo.25444253 (DOI: 10.5281/zenodo.25444253).

### Funding
This independent research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors. Direct cloud compute costs (USD 9.86 for A100 runs; remaining runs executed on free Kaggle dual-T4 GPUs and local CPU) were self-funded by the authors.

### Competing Interests
The authors declare that they have no competing financial or non-financial interests.

### Author Contributions
**Rashid Kadayil:** Conceptualization, methodology, protocol locking, software engineering (cellperturb-audit), confirmatory and post-confirmatory computational execution, visualization, and writing (original draft and revision). **Sivaranjani Chanemougame:** Independent review, reproduction auditing, validation, and writing (review and editing). Both authors approved the final manuscript.

### Use of AI-Assisted Tools
Google Gemini was used under author supervision for code debugging and writing improvement during scripting and manuscript preparation. All experimental provenance, SHA-256 checksums, statistical outputs (verified via 86 automated tests and offline cross-platform CPU reproduction), figure source values, and DOI citations were verified directly against primary files and published records.

---

## References

[1] Dixit A, Parnas O, Li B et al. (2016) Perturb-Seq: Dissecting molecular circuits with scalable single-cell RNA profiling of pooled genetic screens. *Cell* 167(7):1853–1866.e17. https://doi.org/10.1016/j.cell.2016.11.038

[2] Replogle JM, Saunders RA, Pogson AN et al. (2022) Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq. *Cell* 185(14):2559–2575.e28. https://doi.org/10.1016/j.cell.2022.05.013

[3] Nadig A, Replogle JM, Pogson AN et al. (2025) Transcriptome-wide analysis of differential expression in perturbation atlases. *Nature Genetics* 57:1228–1237. https://doi.org/10.1038/s41588-025-02169-3

[4] Nan J, He X, Liu X et al. (2026) Single-cell perturbations decipher ribosomal stress-surveillance regulators in type 2 diabetes. *Nature Metabolism* 8:139–158. https://doi.org/10.1038/s42255-025-01407-6

[5] Zhu R, Dann E, Yan J et al. (2026) Genome-scale perturb-seq in primary human CD4+ T cells maps context-specific regulators of T cell programs and human immune traits. *Cell* 189(22):6988–7012.e17. https://doi.org/10.1016/j.cell.2026.08.002

[6] Jung H, Devant P, Ching C et al. (2026) Virus-like particles enable targeted gene engineering and pooled CRISPR screening in primary human myeloid cells. *Nature Biotechnology*. https://doi.org/10.1038/s41587-026-03258-2

[7] Roohani Y, Huang K, Leskovec J (2024) Predicting transcriptional outcomes of novel multigene perturbations with GEARS. *Nature Biotechnology* 42:927–935. https://doi.org/10.1038/s41587-023-01905-6

[8] Lotfollahi M, Klimovskaia Susmelj A, De Donno C et al. (2023) Predicting cellular responses to complex perturbations in high-throughput screens. *Molecular Systems Biology* 19(6):e11517. https://doi.org/10.15252/msb.202211517

[9] Cui H, Wang C, Maan H et al. (2024) scGPT: toward building a foundation model for single-cell multi-omics using generative AI. *Nature Methods* 21:1470–1480. https://doi.org/10.1038/s41592-024-02201-0

[10] Theodoris CV, Xiao L, Chopra A et al. (2023) Transfer learning enables predictions in network biology. *Nature* 618:616–624. https://doi.org/10.1038/s41586-023-06139-9

[11] Hao M, Gong J, Zeng X et al. (2024) Large-scale foundation model on single-cell transcriptomics. *Nature Methods* 21(8):1481–1491. https://doi.org/10.1038/s41592-024-02305-7

[12] Wang E, Mahmoudieh P, Zhou W et al. (2026) Predicting transcriptional responses to diverse perturbations with CellGemma. Google DeepMind Technical Report (Dec 1, 2026) and *bioRxiv* preprint (Dec 2, 2026; non-peer-reviewed). https://doi.org/10.64898/2026.12.02.770332

[13] Verma R, Adduri A, Bevilacqua B et al. (2026) PIE: Generalizing perturbation effects across unseen perturbations, contexts and datasets. *bioRxiv* preprint (Oct 2026; non-peer-reviewed). https://doi.org/10.64898/2026.10.02.756297

[14] Adduri AK, Gautam D, Bevilacqua B et al. (2026) Predicting cellular responses to perturbation across diverse contexts with State. *Cell* 189(19):5914–5931.e20. https://doi.org/10.1016/j.cell.2026.07.052

[15] Ahlmann-Eltze C, Huber W, Anders S (2025) Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines. *Nature Methods* 22(8):1657–1661. https://doi.org/10.1038/s41592-025-02772-6

[16] Wei Z, Wang YH, Gao Y et al. (2026) Benchmarking algorithms for generalizable single-cell perturbation response prediction. *Nature Methods* 23(2):451–464. https://doi.org/10.1038/s41592-025-02980-0

[17] Li L, You Y, Fu Y et al. (2026) A systematic comparison of single-cell perturbation response prediction models. *Science Advances* 12(37):eaed3414. https://doi.org/10.1126/sciadv.aed3414

[18] Tiwari K, Mahajan G, Bellad R et al. (2026) Genetic perturbation prediction models fail out-of-distribution: a rigorous benchmark and systematic evaluation. *bioRxiv* preprint (Oct 2026; non-peer-reviewed). https://doi.org/10.64898/2026.10.16.759604

[19] Wu Y, Wershof E, Schmon SM et al. (2025) PerturBench: Benchmarking machine learning models for cellular perturbation analysis. *NeurIPS 2025 Datasets and Benchmarks Track*. https://doi.org/10.52202/085713-3225

[20] Wenteler A, Occhetta M, Branson N et al. (2025) PertEval-scFM: Benchmarking single-cell foundation models for perturbation effect prediction. *ICML 2025*, PMLR 267:66633–66677. https://doi.org/10.1101/2024.10.02.616248

[21] Sun J, He Y, Zhu O et al. (2026) Beyond expression prediction: benchmarking differential expression classification in single-cell perturbation models. *bioRxiv* preprint (Jul 2026; non-peer-reviewed). https://doi.org/10.64898/2026.07.20.739620

[22] Li L, Duan S, Zha X et al. (2026) A mechanism-annotated benchmark reveals limited fidelity to drug-response signatures in single-cell perturbation models. *bioRxiv* preprint (Aug 2026; non-peer-reviewed). https://doi.org/10.64898/2026.08.19.745729

[23] Wang X, Kuipers J, Hugi F et al. (2026) Reliable single-cell perturbations explain and improve model performance. *bioRxiv* preprint (Aug 2026; non-peer-reviewed). https://doi.org/10.64898/2026.08.11.744177

[24] Csendes G, Sanz G, Szalay KZ et al. (2025) Benchmarking foundation cell models for post-perturbation RNA-seq prediction. *BMC Genomics* 26:393. https://doi.org/10.1186/s12864-025-11600-2

[25] Kedzierska KZ, Crawford L, Amini AP et al. (2025) Zero-shot evaluation reveals limitations of single-cell foundation models. *Genome Biology* 26:101. https://doi.org/10.1186/s13059-025-03574-x

[26] Roohani YH, Goodarzi H, Hsu PD et al. (2025) Virtual Cell Challenge: Toward a Turing test for the virtual cell. *Cell* 188(13):3370–3374. https://doi.org/10.1016/j.cell.2025.06.008

[27] Luecken MD, Gigante S, Burkhardt DB et al. (2025) Defining and benchmarking open problems in single-cell analysis. *Nature Biotechnology* 43:1035–1040. https://doi.org/10.1038/s41587-025-02694-w

[28] Peidli S, Green TD, Shen C et al. (2024) scPerturb: harmonized single-cell perturbation data. *Nature Methods* 21:531–540. https://doi.org/10.1038/s41592-023-02144-y

[29] Viñas Torné R, Wiatrak M, Piran Z et al. (2026) Systema: a framework for evaluating genetic perturbation response prediction beyond systematic variation. *Nature Biotechnology* 44:1050–1059. https://doi.org/10.1038/s41587-025-02777-8

[30] Miller HE, Mejia GM, Leblanc FJA et al. (2026) Deep learning perturbation models can outperform baselines on calibrated metrics. *Nature Biotechnology* (online Oct 1, 2026). https://doi.org/10.1038/s41587-026-03307-w

[31] Choi H (2026) AuditCell V1: Mechanistic auditing of CellGemma. *ChemRxiv* preprint (Dec 7, 2026; non-peer-reviewed). https://doi.org/10.26434/chemrxiv.15013466/v1

[32] Choi H (2026) AuditCell V2: End-to-end mechanistic auditing of CellGemma: SMILES serialization non-invariance, residual sparsity, Stage 2 sign inversion, and external reference alignment. *ChemRxiv* preprint (Dec 9, 2026; non-peer-reviewed). https://doi.org/10.26434/chemrxiv.15013466/v2

[33] Ling R, Zhang C, Zhou G et al. (2026) Single-cell perturbation and outcome prediction in CAR-T therapy with CAR-CellGemma. *bioRxiv* preprint (Dec 2026; non-peer-reviewed). https://doi.org/10.64898/2026.12.09.772501

[34] Nosek BA, Ebersole CR, DeHaven AC et al. (2018) The preregistration revolution. *PNAS* 115(11):2600–2606. https://doi.org/10.1073/pnas.1708274114

[35] Smyth GK (2004) Linear models and empirical Bayes methods for assessing differential expression in microarray experiments. *Statistical Applications in Genetics and Molecular Biology* 3(1):Article 3. https://doi.org/10.2202/1544-6115.1027

[36] Benjamini Y, Hochberg Y (1995) Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B* 57(1):289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x

[37] Zimmerman KD, Espeland MA, Langefeld CD (2021) A practical solution to pseudoreplication bias in single-cell studies. *Nature Communications* 12:738. https://doi.org/10.1038/s41467-021-21038-1

[38] Saito T, Rehmsmeier M (2015) The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE* 10(3):e0118432. https://doi.org/10.1371/journal.pone.0118432

[39] Guo C, Pleiss G, Sun Y et al. (2017) On calibration of modern neural networks. *ICML 2017*, PMLR 70:1321–1330. arXiv:1706.04599

[40] Liberzon A, Birger C, Thorvaldsdóttir H et al. (2015) The Molecular Signatures Database (MSigDB) hallmark gene set collection. *Cell Systems* 1(6):417–425. https://doi.org/10.1016/j.cels.2015.12.004

[41] Sandve GK, Nekrutenko A, Taylor J et al. (2013) Ten simple rules for reproducible computational research. *PLOS Computational Biology* 9(10):e1003285. https://doi.org/10.1371/journal.pcbi.1003285
