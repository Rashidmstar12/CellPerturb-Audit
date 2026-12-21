# Supplementary Material

**Manuscript Title:** CellPerturb-Audit: A Validated Four-Layer Framework and Reliability Audit of Cellular Perturbation Models Across External Human Perturb-seq Cohorts (v2.2.1)

---

## Section S1. Exploratory Two-Study Meta-Analysis Across In-Modality CRISPRi Cohorts

Only two independent in-modality CRISPRi cohorts were evaluated: the EndoC-βH1 pancreatic beta-cell line (C = 22, n = 22) and primary human CD4+ T cells (C = 60, n = 240). Pooling their primary signed precision at top 50 (SP@50) differences therefore provides an exploratory cross-cohort summary rather than confirmatory meta-analytic inference. Across these two cohorts, the inverse-variance fixed-effects pooled CellGemma minus Ridge SP@50 difference was -5.98 percentage points (pp; SE = 0.25 pp, 95% CI -6.47 to -5.49 pp), with substantial between-cohort heterogeneity (Cochran Q = 11.64, DerSimonian-Laird tau squared = 0.000711). The DerSimonian-Laird random-effects pooled difference was -7.60 pp (SE = 1.97 pp, 95% CI -11.46 to -3.75 pp). Because random-effects variance estimates from two studies carry high uncertainty, primary conclusions rely on the cohort-specific cluster-aware estimates in Main Table 2 and Supplementary Table S1.

---

## Section S2. Target-Level Pretrained STATE Checkpoint Selection-Bias Audit

In primary human macrophages (GSE327644), each of the 167 sealed test targets was profiled in two stimulation states (resting and LPS; n = 334 total pairs). To avoid repeated-target pseudoreplication when testing whether the evaluated pretrained STATE Replogle perturbation checkpoint preferentially retains stronger perturbations, we evaluated observed pseudobulk perturbation L2 norms at the independent target level (C = 167 unique targets: 24 STATE-supported vs 143 STATE-unsupported):

| Cohort / Scope | Independent Targets (Supported vs Unsupported) | Supported Mean (Median) L2 Norm | Unsupported Mean (Median) L2 Norm | Two-Sided Mann-Whitney p |
| :--- | :---: | :---: | :---: | :---: |
| Macrophages, target-averaged across Ctrl & LPS | 24 vs 143 | 3.362 (3.106) | 2.937 (2.824) | 0.00318 |
| Macrophages, resting (Ctrl) only | 24 vs 143 | 3.451 (3.217) | 3.024 (2.883) | 0.00168 |
| Macrophages, LPS-stimulated only | 24 vs 143 | 3.273 (3.050) | 2.851 (2.729) | 0.00641 |
| EndoC-βH1 beta-cell line | 3 vs 19 | 6.003 (3.308) | 3.539 (3.405) | 0.71818 |

In every macrophage specification, STATE-supported targets exhibited significantly larger observed perturbation magnitudes than unsupported targets at the independent target level.

---

## Section S3. Exact-Zero Handling and Nonzero-Only On-Target Directional Agreement

In Main Table 3, on-target evaluation includes only perturbed genes present in both shared output gene universes. This retained 22/22 beta-cell targets, 57/60 CD4+ T-cell targets across 4 donors (n = 228/240 pairs; excluding *CNTF*, *NPIPA1*, and *POMK*), and 163/167 macrophage targets across 2 states (n = 326/334 pairs; excluding *FUT2*, *NOTCH4*, *RPSA*, and *SAA1*). Overall directional agreement measures exact sign agreement, sign(predicted delta) = sign(observed delta), across all in-universe target-context pairs. Exact-zero observed changes (obs = 0) count as matches when clipped predicted delta also equals 0. Two-direction balanced accuracy is computed over nonzero observed responses (obs ≠ 0) as 0.5 × (sensitivity on obs < 0 + specificity on obs > 0).

In primary human CD4+ T cells on PIE's native mpc scale (n = 228 in-universe pairs across 57 unique targets × 4 donors):
1. 212 pairs exhibited negative observed target change (obs < 0), 4 pairs exhibited positive observed target change (obs > 0, spanning 4 unique targets), and 12 pairs exhibited exact zero change (obs = 0, unexpressed target-donor pairs).
2. Zero-shot PIE (clipped mpc) matched 165/212 negative pairs (sensitivity = 0.7783), 2/4 positive pairs (specificity = 0.5000), and 12/12 exact-zero pairs.
3. Overall directional agreement was 179/228 (78.51%); excluding the 12 exact-zero pairs, nonzero-only directional agreement was 167/216 (77.31%).
4. Because only 4 observed positive target-donor pairs exist in CD4+ T cells (and only 1 observed positive target exists in the beta-cell line), two-direction balanced accuracy values in both CRISPRi cohorts are descriptive only.

---

## Section S4. Secondary Wilcoxon Signed-Rank Computation Method Audit

Primary statistical inference for Layer 2 SP@50 relies on two-sided cluster sign-flip Monte Carlo permutation tests (5,000 permutations, minimum achievable p = 0.0002). Benjamini-Hochberg FDR was controlled separately within each family (m = 4 tests in the in-modality CRISPRi family; m = 6 tests in the cross-modality macrophage knockout arm). For transparency, secondary cluster-level Wilcoxon signed-rank tests (SciPy 1.13.1) were audited explicitly for sample size, zeros, and tied absolute ranks:

| Cohort Slice | Clusters (C) | CellGemma vs Ridge: Method & p | CellGemma vs Pure Null: Method & p |
| :--- | :---: | :--- | :--- |
| EndoC-βH1 beta-cell line | 22 | Exact sign-flip (W = 0, all 22 negative): 4.77 × 10^-7 (tie-corrected approx: 3.88 × 10^-5) | Tie-corrected normal approx (6 ties, W = 78.0): 0.11521 |
| Primary CD4+ T cells (LODO) | 60 | Tie-corrected normal approx (W = 0): 2.33 × 10^-11 | Tie-corrected normal approx (W = 666.0): 0.06679 |
| Primary macrophages, resting | 167 | Tie-corrected normal approx (W = 184.0): 6.62 × 10^-26 | Tie-corrected normal approx (W = 4,186.0): 6.20 × 10^-6 |
| Primary macrophages, LPS | 167 | Tie-corrected normal approx (W = 277.5): 1.65 × 10^-25 | Tie-corrected normal approx (W = 3,828.0): 3.56 × 10^-7 |
| Primary macrophages, pooled | 167 | Tie-corrected normal approx (W = 76.5): 2.90 × 10^-28 | Tie-corrected normal approx (W = 1,378.0): 2.13 × 10^-19 |

---

## Section S5. Ridge SP@50 Mechanism Decomposition, Variance-Standardized Sensitivity, and All-13 Google Decoders

To determine what drives linear baseline performance on unweighted residual SP@50, we ran three post-confirmatory controls on the frozen confirmatory matrices (Supplementary Table S12). First, 50-permutation row shuffling of test covariates destroyed target-to-feature correspondence while keeping Ridge's learned output subspace. Second, a zero-feature hypervariable-gene top-50 random-sign baseline selected the 50 highest-SD development residual genes with random signs. Third, gene-variance-standardized (z-scored) residual SP@50 divided each gene's residual by its development SD.

Perturbation-independent hypervariable selection dominated unweighted SP@50. Row-shuffling test covariates retained 98% of Ridge SP@50 in CD4+ T cells (5.99% vs 6.10%; +0.11 pp gain), even beating true Ridge in Donor 2 (6.15% vs 5.73%). In macrophages, shuffling retained 96% to 102% of Ridge SP@50 (8.21% vs 8.02% resting; 9.10% vs 9.49% LPS). The zero-feature hypervariable random-sign predictor beat Ridge in every cohort: 13.71% in beta cells, 12.10% in T cells, 16.06% in resting macrophages, and 17.12% in LPS macrophages.

In EndoC-βH1 beta cells, pooling GWAS and RQC sub-libraries into a single R5 mean shift left a strong library residual. A two-column library-only batch model ([GWAS, RQC], zero gene features) scored 12.91% SP@50, exceeding seven-feature Ridge at 10.64%. Dropping library indicators lowered Ridge to 4.91%, and library-specific R5 references lowered Ridge to 5.09%.

When observed residuals were standardized by development SD, Ridge regression was refit directly on z-scored development residuals. Refit Ridge scored 0.18% in beta cells, 0.10% in T cells, 0.16% in resting macrophages, and 0.20% in LPS macrophages (paired p = 0.079 to 1.000 vs row-shuffled Ridge controls at 0.06% to 0.21%). Because CellGemma-E4B emits ranked signed gene lists rather than continuous residual magnitudes, its existing signed rankings were evaluated directly against z-scored observed residuals (0.27%, 0.09%, 0.04%, and 0.12%). We tested these rankings against a CellGemma-specific 1,000-draw empirical pure-rank null (0.13% beta cells, 0.12% T cells, 0.14% macrophages). CellGemma never exceeded its own null significantly (beta cells p = 0.268; T cells p = 0.434; LPS macrophages p = 0.642) and scored below its own null in resting (p = 0.0002) and pooled macrophages (0.08% vs 0.14%, p = 0.0086).

All 13 Apache 2.0 Google Stage-2 decoders (k562, jurkat, parse, rpe1, hepg2, tisch, norman, vcc, dong, emeraldbay, l1000, sciplex, and tahoe; pinned revision 6212145e) were recomputed offline on CPU from frozen R5 outputs. None of the 13 decoders improved mean Pearson correlation over the context-specific R5 baseline in any cohort. All 13 scored significantly below R5 in beta cells (best emeraldbay 0.0707 vs R5 0.2893, cluster permutation p = 0.0002) and pooled macrophages (best emeraldbay 0.0161 vs R5 0.1089, p = 0.0002). In CD4+ T cells (R5 0.0439), four decoders scored significantly below R5: l1000 (0.0050, p = 0.0006), parse (0.0182, p = 0.0036), tisch (0.0221, p = 0.0054), and dong (0.0287, p = 0.031). The remaining nine decoders stayed slightly below R5 without a statistically significant difference (jurkat 0.0408, p = 0.548; highest tested vcc 0.0431, difference -0.0008, p = 0.874).

Finally, auditing all eight pretrained Replogle STATE checkpoints (fewshot and zeroshot across k562, jurkat, rpe1, and hepg2) confirmed an identical 2,024-target perturbation vocabulary. This covered 28/249 confirmatory targets: 3 beta-cell, 24 macrophage, and 1 T-cell target (*MZF1*).

---

## Section S6. PIE Macrophage Hallmark Leave-One-Target-Out Influence and Spearman Sensitivity

Across all 50 MSigDB Hallmark pathways in pooled macrophages (C = 167, n = 334; Supplementary Table S11c), PIE's mean Hallmark correlation (Pearson r = 0.1220) was unchanged by state demeaning (r = 0.1218) and direct-target exclusion (r = 0.1218). This indicates that the observed concordance was not primarily driven by state shifts or direct-target inclusion. However, mean rank-based Spearman concordance nearly halved (rho = 0.0668), and leave-one-target-out (LOTO) auditing across the 167 targets showed strong single-target influence from *TYK2* (present in Replogle training screens). Dropping *TYK2* reduced Interferon alpha response by 76% (r = 0.2778 to 0.0660; Spearman rho = 0.1221) and Interferon gamma response by 47% (r = 0.2591 to 0.1374; rho = 0.1510). By contrast, Apical junction remained consistent across LOTO and rank correlation (r = 0.3263, rho = 0.2205, min LOTO r = 0.2972, resting r = 0.3112, LPS r = 0.3428).

---

## Section S7. Index of Supplementary Tables (S1 to S19) and Offline Evaluation Reproduction

All 21 Supplementary Tables (S1 to S19, including S11b and S11c) accompany this submission as separate tab-separated files:

1. **Supplementary Table S1:** Primary Layer 2 SP@50, cluster-level inference, within-family BH-FDR q-values, ICC, DEFF, and audited Wilcoxon methods.
2. **Supplementary Table S2:** Stratification of all 1,592 finalized CellGemma generations by inference engine, cohort, stimulation state, and reference level.
3. **Supplementary Table S3:** Within-stratum observational inference-engine comparison in resting macrophages at R0 (nonrandom alphabetical target split: AAGAB–E2F7 vs EIF2AK2–ZNF79).
4. **Supplementary Table S4:** Pre-execution matched development-set engine comparison across 10 identical prompts spanning all three cohorts.
5. **Supplementary Table S5:** Direct-target exclusion sensitivity and separated total-expression versus residual on-target directional agreement (including trivial always-downregulate baseline).
6. **Supplementary Table S6:** Disaggregated 100-condition GPU stress curves from external R0 to target-context R5 (explicitly noting 10 Transformers and 40 vLLM runs at macrophage R0).
7. **Supplementary Table S7:** Reference clipping, official 550-gene truncation floor, and contradiction-resolution parsing sensitivity analyses.
8. **Supplementary Table S8:** PIE baseline expression-decile audit (including macrophage D1–D2 zero-tie pooling and signed log2FC > +5 vs < -5 rates) and exploratory operational target-group stratification.
9. **Supplementary Table S9:** Per-gene STATE zero-shot evaluation on native mpc scale (with clipped pb sensitivity columns) across all 28 supported targets (55 cohort-context rows; zeroshot/k562 checkpoint).
10. **Supplementary Table S10:** Operational failure-mode summary across 19 inference-engine, cohort, and reference-level strata covering all 1,592 CellGemma generations.
11. **Supplementary Tables S11, S11b, and S11c:** Exploratory target-cluster-aware MSigDB Hallmark v2024.1.Hs pathway summary across 20 cohort-model combinations, including scale-matched Ridge mpc and PIE matched random controls (Table S11). Table S11b lists the top-10 individual pathways per cohort and model, and Table S11c reports PIE macrophage LOTO target-influence and Spearman rank sensitivity across all 50 Hallmark pathways.
12. **Supplementary Table S12:** Post-confirmatory sensitivity audit covering Ridge row-shuffled, hypervariable random-sign, beta-cell library-batch, and z-scored residual SP@50 controls (including CellGemma's 1,000-draw z-scored empirical pure-rank null). It also reports CellGemma R5 vs R0 paired SP@50 and mode-collapse Jaccard, offline CPU-recomputed all-13 Google Stage-2 decoders, and vocabulary parity across all 8 STATE sub-checkpoints.
13. **Supplementary Table S13:** Live dual-T4 GPU CellGemma-E4B decoding-temperature sensitivity (greedy temperature 0.0 vs stochastic temperature 0.7 across nine stratified prompts), raw-GEO GSE273677 subset-versus-full CP10k denominator verification, cross-CPU top-1,000 prompt argsort tie audit, and Python 3.12 PIE RAM verification.
14. **Supplementary Table S14:** Post-confirmatory Stage A2 framework validation controls (`C1–C6`: reference-only, identity shuffling, synthetic injection dose-response, sign reversal, truncation, and variance-matched HVG coin-flip priors) across all four cohort arms (112 rows).
15. **Supplementary Table S15:** Post-confirmatory information-access-matched Ridge controls (`ShufTrain` training-outcome permutation, zero-feature `AggTop50SD`, nested `R1–R5` learning curves, and 5 zero-shot cross-cohort linear transfers) across all 7 slices.
16. **Supplementary Table S16:** Four-donor replicate-aware DE sensitivity on primary CD4+ T cells (`GSE314342`), contrasting cell-level Wilcoxon calls (`any1of4` to `4of4`) against donor-level empirical-Bayes moderated *t*-tests (`FDR < 0.05`).
17. **Supplementary Table S17:** Matched full-8,192-token dual-T4 greedy (`T = 0.0`) versus sampled (`T = 0.7`, seed 42) sealed `R5` comparison (`n = 24` paired cases) alongside frozen A100 outputs.
18. **Supplementary Table S18:** Artifact-free Systema perturbation-centered Centroid Accuracy (`CA` under `L1`, `L2`, cosine; raw and dev-SD `z`-scored, with absolute bracketed 95% cluster-bootstrap CIs `[CA_lo, CA_hi]`) and DEG-weighted calibrated metrics (`WMSE`, `wR²_vs_base`, `wCos`, `DRF`, Model Recovery Fraction guarded against non-positive denominators) across all four cohorts, **all 52 individual rows for the 13 bundled Google Stage-2 decoders** (`13 × 4`), `PIE` (native `mpc`), and `STATE` (`ST-SE` and `ST-HVG`, native `mpc`).
19. **Supplementary Table S19:** Mechanistic stratification of PIE's conditional `log2FC` and native `Δp` Spearman correlations across direct on-target vs trans-downstream genes, baseline expression strata (`<0.05` vs `≥0.05 CP10k`), observed sign, and strong effect sizes (`|Δp| ≥ 0.10`) in `GSE314342` (48 rows).

**Offline Cross-Platform Evaluation Verification and Runtime Requirements:** Both SHA256-verified research archives are required for complete offline CPU reproduction: the code-and-prediction archive (with all 13 bundled Apache 2.0 Stage-2 decoders) and the companion archive of six derived experimental summary files (`CellPerturb-Audit-Experimental-Data-NPZ-v2.1.1.zip`, NPZ format), archived on Zenodo at https://doi.org/10.5281/zenodo.25444253 alongside the public source repository at https://github.com/Rashidmstar12/CellPerturb-Audit. Running the portable CPU evaluator reproduces all 4,175 confirmatory outputs computed from finalized frozen predictions with identical numerical values (maximum absolute difference 0.00; verified on offline Linux CPU in 19.0 min and on Windows CPU). All repository unit tests pass completely offline on both Python 3.12 and Python 3.13, whereas independent re-inference of arc-pie 1.0.1 requires Python 3.12 and more than 32 GiB RAM.

---

## Section S8. Limited Dual-T4 GPU Greedy Decoding Sensitivity Analysis, Raw-GEO Denominator Audit, Prompt Tie Determinism, and PIE RAM Boundary

We conducted a limited greedy versus stochastic decoding sensitivity analysis to test whether CellGemma-E4B's low residual ranking and operational defects stemmed from sampling temperature 0.7 rather than Google's greedy default (temperature 0.0 in the reference implementation). Experiments ran on dual NVIDIA Tesla T4 GPUs (29.12 GiB VRAM, 5,013.1 s total runtime; Supplementary Table S13). Because this check spans nine stratified prompts capped at 2,048 tokens rather than all 1,592 confirmatory prompts at 8,192 tokens, it provides bounded diagnostic context rather than proof of general stochastic-greedy equivalence. First, a hardware precision check confirmed that FP16 immediately produced NaN logits on T4, whereas emulated bfloat16 ran cleanly with finite logits. Second, we ran 18 live emulated-bfloat16 generations across the nine prompts spanning all three cohorts (three matched development prompts and six sealed R5 prompts, capped at 2,048 new tokens per run):

| Cohort and Target (Prompt) | Frozen A100 BF16 (8,192 tokens, T = 0.7) | Live T4 Emulated BF16 (2,048 tokens, T = 0.7) | Live T4 Emulated BF16 (2,048 tokens, greedy T = 0.0) |
| :--- | :--- | :--- | :--- |
| Beta dev: *ANKH* | Truncated; 75 contra.; 18% dup. | Truncated; 0 contra.; 14.5% dup. | Truncated; 3 contra.; 17.2% dup. |
| Mac dev: *A4GALT* | Truncated; 42% dup.; +*CXCL10* | Truncated; 0 contra.; +*CXCL10* | Truncated; 0 contra.; +*CXCL10*/+*GBP1* |
| T-cell dev: *A1BG* | EOS at 107 tokens (100% up) | Truncated; 2 contra.; 50.4% up | EOS at 47 tokens (21 genes, 100% up) |
| Beta R5: *ANKRD36C* | Truncated; 95.3% up; SP@50 2.0% | Truncated; 2 contra.; SP@50 0.0% | Truncated; 0 contra.; SP@50 0.0% |
| Beta R5: *ABCF2* | Truncated; 110 contra.; SP@50 2.0% | Truncated; 2 contra.; SP@50 0.0% | Truncated; 2 contra.; SP@50 4.0% |
| T-cell R5: *ADK* | Truncated; 99.4% up; SP@50 0.0% | EOS at 39 tokens (100% up); SP@50 0.0% | Truncated; 23 contra.; SP@50 0.0% |
| T-cell R5: *AKAP13* | EOS at 15 tokens (100% up); SP@50 0.0% | Truncated; 96.5% up; SP@50 0.0% | EOS at 187 tokens (100% up); SP@50 0.0% |
| Mac R5: *AAGAB* | Truncated; 41% dup.; SP@50 0.0% | Truncated; +*CXCL10*; SP@50 0.0% | Truncated; +*CXCL10*/+*GBP1*; SP@50 0.0% |
| Mac R5: *ACVR1B* | Truncated; 4 contra.; SP@50 2.0% | Truncated; +*CXCL10*; SP@50 2.0% | Truncated; +*CXCL10*/+*GBP1*; SP@50 2.0% |
| **Six-Sealed Mean SP@50** | **1.00%** | **0.33%** | **1.00%** |

Note: Abbreviations denote end-of-sequence termination (EOS), cross-sign contradictions (contra.), duplicate gene ratio (dup.), and sampling temperature (T).

Two methodological caveats apply to this live T4 verification. First, capping generation at 2,048 tokens preserves top-50 SP@50, early EOS termination, contradictions, and recurrent macrophage interferon-related gene lists, whereas late-sequence duplicate ratios (which typically exceed 30% beyond token 2,500 on A100) are lower within the first 2,048 tokens (1.9% to 17.2%). Second, prompt formatting matched Google's reference implementation (NumPy argsort on float32 control vectors), which contains exact float32 ties within the top 1,000 expressed genes (69 extra tied genes in beta GWAS, 39 in beta RQC, 5 to 13 per T-cell donor, and 2 to 3 in macrophages). Cross-architecture NumPy SIMD tie-breaking matched 1,592/1,592 prompt hashes on matching CPU hardware, but differed on the T4 host (334/1,592 exact matches, where only the 334 LPS macrophage prompts matched cleanly while all 534 resting macrophage, beta-cell, and T-cell prompts differed on exact float32 ties). The manifest builder retains Google's default tie order for exact frozen-manifest parity while providing an optional deterministic lexicographic tie-breaker for future runs.

Finally, two independent preprocessing and environment checks completed on CPU. Rebuilding GSE273677 directly from raw NCBI GEO counts confirmed that the 19,138-gene model-vocabulary subset captures 93.24% (GWAS) and 93.44% (RQC) of full-transcriptome UMIs. Relative to full 36,601-gene normalization, it produces nearly identical perturbation deltas (mean Pearson r = 0.99984, minimum r = 0.99975, mean absolute difference 0.00071, maximum absolute difference 0.04161, top-50 Jaccard 0.9491). Separately, installing arc-pie 1.0.1 in a Python 3.12.3 environment succeeded and completed preprocessing cleanly. During inference, however, downloading five upstream HuggingFace datasets formed a 10,967 by 31,675 evidence tensor that exceeded 30 GiB RAM and terminated after 841.7 s, establishing a practical requirement of Python 3.12 and more than 32 GiB RAM for independent PIE re-inference.


---

## Section S9. Post-Confirmatory Framework Validation Controls C1–C6 (Table S14)

All six positive and negative validation controls (`cellperturb_audit.controls.run_control_suite`) were executed across all four cohort arms (`D03`, `D01`, `D02_Ctrl`, `D02_LPS`; 112 rows in `Supplementary Table S14.tsv`):

- **C1 (Reference-only `R5_eff`):** Full Layer 1 Pearson *r* (`0.0439–0.2893`) with exact `0.00%` Layer 2 residual `SP@50`.
- **C2 (Perturbation identity shuffle, 100 permutations):** Ridge retains `65.8%` (`D03`), `102.1%` (`D01`), `103.4%` (`D02_Ctrl`), and `96.7%` (`D02_LPS`) of its unweighted `SP@50`.
- **C3 (Synthetic residual injection):** Strictly monotonic dose-response from `0.00` to `1.00` across both planted top-*K* (`K = 0, 5, 10, 25, 50`) and continuous mixing (`α = 0.00` to `1.00`) on raw and `z`-scored `SP@50`.
- **C4 (Controlled sign reversal):** Oracle `SP@50` collapses `1.00` to `0.00` while unsigned top-50 overlap stays `1.00`.
- **C5 (Controlled output truncation):** Fixed-denominator `SP@50` scales linearly with emitted list length (`L = 5 → 0.10, 10 → 0.20, 25 → 0.50, 50 → 1.00`).
- **C6 (Variance-matched random priors):** Selecting the top-50 highest-variance development residual genes with coin-flip signs inflates unweighted `SP@50` to `12.05%–17.15%` (`84.7–127.9×` uniform chance), collapsing to `0.04%–0.07%` (`0.39–0.49×`) once standardized by development residual SD. For primary CD4+ T cells (`D01`), `run_a2_framework_validation.py` uses strict per-donor 3-donor LODO development residual SDs per 60-row donor block (`12.05%`, matching `Table S12`'s `12.10%` within 50-draw Monte Carlo coin-flip variance).

---

## Section S10. Information-Access-Matched Linear and Cross-Cohort Controls (Table S15)

To address information-access asymmetry between context-trained Ridge and aggregate/zero-shot models, `Supplementary Table S15.tsv` reports across all 7 evaluation slices (`D03`, `D01` D1–D4, `D02_Ctrl`, `D02_LPS`):

- **Training-shuffled Ridge (`ShufTrain`, 20 fits):** Permuting `y_dev` during training destroys `(x_i, y_i)` pairing yet retains `6.09%–9.21%` unweighted `SP@50` (`0.06%–0.20%` `z`-scored).
- **Zero-feature aggregate prior (`AggTop50SD`):** Predicting majority development signs on the top-50 highest-SD genes exceeds Ridge on 7/7 slices (`11.20%–17.56%`).
- **Zero-shot cross-cohort transfer Ridge (5 pairs, shared 17,995 genes, fair test-SD `z`-scoring, 50-perm row shuffle):** 0/5 cross-cohort transfers reach statistical significance (*p* = 0.071–0.673).

---

## Section S11. Four-Donor Replicate-Aware DE and Mechanistic PIE Dissection (Tables S16 and S19)

In primary human CD4+ T cells (`GSE314342`, 4 independent donors, 60 targets), we computed a fixed-prior (`d0 = 4`) median-variance moderated one-sample *t*-test (approximating Smyth, 2004; per-target BH-FDR < 0.05) across the full 17,995-gene matrix before intersecting with PIE's 17,887 shared genes (107 genes more than the `17,780`-gene `valid_mask` universe reported in the confirmatory `pb`-aligned summaries because `Tables S16/S19` intersect symbols case-insensitively before applying `valid_mask`; `Supplementary Table S16.tsv` and `Supplementary Table S19.tsv`):

- Direct on-target knockdown sign sanity check (`n = 57` shared targets) verified zero orientation errors: observed median `Δp = −0.1596` (`96.49%` negative), observed median `log2FC = −3.0366` (`96.49%` negative), PIE median `Δp = −0.0122` (`80.7%` negative), and PIE median `log2FC = −0.1333` (`66.67%` negative).
- Overlap between cell-level `Wilcoxon_any1of4` (`n = 43,912`) and donor-level `Donor_ModT_FDR05` (`n = 3,157`: 25 direct on-target + 3,132 trans-downstream) was only 4.2% Jaccard; 95.6% of cell-level calls failed donor FDR.
- `PIE |Δp|` preserved `3.49×` prospective DE enrichment (`AUPRC = 0.01033`) on `Donor_ModT_FDR05` (beating external `R0` `2.41×` and Ridge `R5` `2.59×`).
- Stratified dissection (`Table S19`, 48 rows) revealed that `30.6%` (`13,438/43,876`) of `Wilcoxon_any1of4` trans-calls lie in the sparse tail (`<0.05 CP10k`), where `91.26%` are observed up, `100.0%` are PIE-predicted up (`55.74%` exceeding `log2FC > +5`), inflating `lfc ρ` to `+0.556` (`91.26%` direction match) while native `Δp` points opposite (`ρ = −0.2936`, `6.27%` direction match). Removing `<0.05 CP10k` inside Wilcoxon (`n = 30,438`) collapses `lfc ρ` to `+0.0645` (`45.83%` match). In `Donor_ModT_FDR05`, `99.71%` (`3,123/3,132`) of trans-calls are expressed (`≥0.05 CP10k`), where PIE predicts negative `log2FC` on `86.71%` of genes (`12.52%` match on observed-up vs `84.61%` on observed-down; `lfc ρ = −0.0741`, native `Δp ρ = +0.0454`, `48.19%` match).

---

## Section S12. Matched Full-8,192-Token Dual-T4 Greedy vs Sampled Runs (Table S17)

`Supplementary Table S17.tsv` reports 24 outcome-blind paired sealed `R5` cases (6 beta, 12 T-cell [3/donor D1–D4], 6 macrophage [3 Ctrl, 3 LPS]; seed `20261218`) executed on identical hardware (`2× Tesla T4`, emulated BF16, finite logits verified), engine (`Transformers 5.20.2`), batch size (`bs = 2` left-padded after pilot OOM at `bs = 4/6`), and full `8,192`-token budget. **Deterministic stopping disclosure:** `STAGE_A3_LOCK_MANIFEST.json` pre-locked 36 sealed `R5` cases (12 beta, 12 T-cell, 12 macrophage) plus 10 development smoke prompts (46 total). Both `2×T4` Kaggle runs terminated deterministically at the platform wall-time cap (`status: STOPPED_WALL_CAP`), completing 24/46 prompts in greedy mode (`W1_core18` + `B10–B12` CD4+ T-cell extension) and 26/46 prompts in sampled mode (`W1_core18` + `B10–B13`), yielding an exact paired intersection of `n = 24` sealed `R5` cases (`0` dev) with zero post-hoc target selection.

- Raw `SP@50`: Greedy `1.08%` vs Sampled `1.33%` (paired `−0.25 pp`, 95% CI `−0.67` to `+0.17`, *p* = 0.447; frozen A100 `0.83%`).
- `z`-scored `SP@50`: Greedy `0.08%` vs Sampled `0.08%` (*p* = 1.000; A100 `0.17%`).
- Operational defects: Truncation `54.2%` greedy vs `41.7%` sampled (A100 `58.3%`); cross-sign contradictions `50.0%` vs `33.3%` (A100 `54.2%`); severe duplicate loop (`>30%`) `25.0%` vs `8.3%` (A100 `25.0%`).
- Pairwise top-50 signed Jaccard: Greedy vs Sampled `0.1924`, Greedy vs A100 `0.1873`, Sampled vs A100 `0.1256`.

---

## Section S13. Artifact-Free Systema & Calibrated-Metrics Bridge (Table S18) and `cellperturb-audit` CLI

`Supplementary Table S18.tsv` reports Systema-style perturbation-centered Centroid Accuracy (`CA` under `L1`, `L2`, cosine; raw and dev-SD `z`-scored, with absolute bracketed 95% cluster-bootstrap CIs `[CA_lo, CA_hi]`) and DEG-weighted calibrated metrics (`WMSE`, `wR²_vs_base`, `wCos`, `DRF`, Model Recovery Fraction guarded so non-positive positive-control denominators return `NaN` rather than sign-inverted percentages) across all four cohort arms, **all 52 individual rows for the 13 bundled Google Stage-2 decoders** (`13 × 4`), `PIE` (native `mpc`, true cohort-mean centering eliminating shared `-R0` subtraction), and `STATE` (`ST-SE` and `ST-HVG`, native `mpc` matching `Table S9`). On `D02`, `STATE ST-SE` RMS magnitude (`0.2468`) exceeds observed `mpc` RMS (`0.0216`) by ~11.4-fold, explaining negative `wR²` (`−18.63` Ctrl, `−19.50` LPS) alongside genuine above-chance `CA L2` (`0.665` Ctrl *p* = 0.0105; `0.643` LPS *p* = 0.0175; LPS `z`-scored `0.676`, *p* = 0.0245).

**Installing and Running `cellperturb-audit` (`v2.2.1`):** Install from repository root via `python -m pip install --no-deps --no-build-isolation -e .` and run `cellperturb-audit verify-paper --repo-root .` (verifies `7/7` frozen prediction hashes, `26/26` Stage-2 decoder files, `V2_2_ARTIFACTS_SHA256.json`, and `Tables S14–S19`; pass `--check-external-v211` when external `v2.1.1` archives are present to verify `18/18` locked `v2.1.1` hashes), `cellperturb-audit audit --dataset cohort.npz --predictions model.npz --out audit_out/ --with-controls`, `cellperturb-audit validate-controls --dataset cohort.npz --out controls_out/`, or `cellperturb-audit parse-text --input generations.json --genes genes.txt --out text_audit/`. The complete offline automated test suite (`86+` passing pytest tests) runs via `python -m pytest 12_tests 16_v2.2_revision/A2_framework_validation/test_a2_framework_controls.py 16_v2.2_revision/A3_calibrated_bridge/test_a3_calibrated_bridge.py -q`.
