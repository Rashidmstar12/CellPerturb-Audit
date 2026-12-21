# CellPerturb-Audit v2.1.1 — Data Dictionary

This dictionary documents every expression scale, array schema, frozen prediction file, bundled Apache-2.0 decoder, and Supplementary Table (`S1–S13`, including `S11b` and `S11c`) across the two Zenodo release archives (`CellPerturb-Audit-Zenodo-Code-and-Data-v2.1.1.zip` and `CellPerturb-Audit-Experimental-Data-NPZ-v2.1.1.zip`). Complete offline evaluation requires BOTH archives. Note: Independent re-inference of `arc-pie==1.0.1` requires **Python 3.12** (`>=3.12,<3.13`) and **`>32 GiB` RAM** (for its five-dataset `10,967 × 31,675` evidence tensor), whereas all offline CPU evaluation scripts and unit tests run on Python 3.12 and 3.13. Prompt generation (`build_stage_c_s2_manifest_1592.py`) defaults to Google's upstream `engine.py` line 674 (`np.argsort(v)[::-1]`) to preserve exact SHA256 parity with the frozen 1,592-prompt A100 manifest and provides an optional `tie_break="stable"` (`np.lexsort`) mode for cross-CPU deterministic tie-breaking on exact float32 ties in future runs. Historical pre-unblinding lock reconciliation (`19/20` bit-identical + single documented post-unblinding bugfix to `evaluate_stage_c_confirmatory.py`) is detailed in `00_protocol/PROTOCOL_LOCK_PROVENANCE_AND_TRANSITION_NOTE.md`. All 13 official Apache-2.0 Google Stage-2 decoders (`05_references/all_13_official_decoders/`, pinned revision `6212145e`) are bundled and verified by SHA256 (`DECODERS_MANIFEST_SHA256.json`) for 100% offline CPU recomputation (`stage_d_nb48_all13_decoders_and_zscore_null.py` and `stage_d_nb45_v19_second_depth_remediation.py`).

---

## 1. Expression Scales & Normalization Definitions

| Scale Tag | Formula / Definition | Used By |
| :--- | :--- | :--- |
| **`pb`** (`pseudobulk_pool_primary`) | Pool raw UMI counts across all cells in a perturbation/control group, normalize to counts-per-10,000 (`CP10k`) over the shared KG-intersected gene subset (~18k–19k genes), and apply `log1p(CP10k)`. Delta = `pb_pert - pb_ctrl`. | CellGemma prompts & Stage-2 decoder, `B02_R0`, `B03_R5`, `B05_Ridge`, `B07_MLP`, Primary Layer 2 `SP@50`, Layer 4 continuous `pb` metrics. |
| **`mpc`** (`mean_per_cell`) | Per-cell `CP10k` normalization over the full 36,601-gene transcriptome UMI sum (`tot_u`) followed by `log1p(CP10k)`, then averaged across cells in a perturbation/control group. Delta = `mpc_pert - mpc_ctrl`. | PIE native scale (`delta_p_pred`), STATE (`ST-SE`, `ST-HVG`) native scale, `B02_native_mpc_R0`, `B03_R5_mpc`, `B05_Ridge_mpc`, PIE DE AUPRC & MSigDB Hallmark `mpc` pathway evaluations. |
| **`lin`** (`linear_CP10k`) | Mean linear `CP10k` expression across cells (prior to `log1p`). Used to compute observed `log2FC = log2((pert_lin + 1e-4) / (ctrl_lin + 1e-4))` and PIE expression-decile audits. | PIE conditional DE Spearman $\rho$, expression-decile extreme `|lfc_pred| > 5` analysis (`NB36`). |
| **`det`** (`detection_fraction`) | Fraction of non-targeting control cells with raw UMI count `> 0` for each gene (`[0, 1]`). | Abundance- and detection-frequency-matched random gene-set stratification (`5x5` strata in MSigDB Hallmark pathway controls). |
| **`HVG_STATE`** | Cohort-specific highly variable genes intersected with STATE model output vocabulary (~1,835–1,904 genes per cohort). | STATE (`ST-SE-Replogle`, `ST-HVG-Replogle`) strictly task-eligible evaluation on supported targets (`28/249`). |

---

## 2. Companion Archive: Six Stage C Experimental Input & Custodian Ground-Truth NPZ Files

All six `.npz` files in `CellPerturb-Audit-Experimental-Data-NPZ-v2.1.1.zip` are verified by SHA256 in `NPZ-BUNDLE-SHA256.tsv`, `09_analysis/stage_d_audit/nb40_experimental_npz_bundle_sha256.json`, and `09_analysis/stage_d_v1_6_corrections/nb40_v16_companion_npz_checksums.json`. All six constituent `.npz` matrices are 100% bit-for-bit identical from `v1.5`/`v1.6` through `v2.1.1`. The outer ZIP container was repackaged once at `v1.8` solely to rename its internal checksum manifest from `NPZ_BUNDLE_SHA256.tsv` to `NPZ-BUNDLE-SHA256.tsv` (changing the outer container SHA256 from `fc3f81471e1a5b67...` in `v1.6` to `9bc200e1afea830b...` from `v1.8` through `v2.1.1`, while keeping all 6 constituent `.npz` SHA256s unchanged).

### 2.1 `D03_GSE273677` — EndoC-betaH1 Immortalized Human Pancreatic Beta-Cell Line (CRISPRi)
- **Gene axis (`genes`):** `19,138` HGNC symbols intersecting dataset & CellGemma KG vocabulary.
- **Partitions:** `dev_cids` (`42`), `val_cids` (`10`), `sealed_test_cids` (`22`: `13` GWAS library + `9` RQC library).
- **Inputs (`stage_c_gse273677_inputs_LEAKAGE_FREE.npz`, 33 arrays):**
  - `ctrl_pb19_{GWAS,RQC}`, `ctrl_mpc36_{GWAS,RQC}`, `ctrl_lin36_{GWAS,RQC}`, `ctrl_det36_{GWAS,RQC}` — Non-targeting control vectors (`(19138,)`).
  - `dev_delta_pb19`, `dev_delta_mpc36` (`(42, 19138)`); `val_delta_pb19`, `val_delta_mpc36` (`(10, 19138)`).
  - `ref_R0_external_pb`, `ref_R0_pie_native_mpc`, `ref_R0_pie_measured_mask`, `ref_R0_ext_{k562,rpe1,hepg2,jurkat}` (`(19138,)`).
  - `ref_R{1..5}_pb`, `ref_R{1..5}_mpc` — Strictly nested target-context development mean-shift references (`5%, 10%, 25%, 50%, 100%` of `dev_cids`).
- **Custodian Ground Truth (`CUSTODIAN_ONLY_stage_c_gse273677_sealed22_gt.npz`, 8 arrays):**
  - `obs_delta_pb19`, `obs_delta_mpc36`, `pert_lin36`, `de_pval`, `de_fdr`, `de_tested` (`(22, 19138)`).

### 2.2 `D02_GSE327644` — Primary Human CD14+ Monocyte-Derived Macrophages (CRISPR KO, Ctrl & LPS)
- **Gene axis (`genes`):** `17,995` HGNC symbols.
- **Partitions:** `dev_genes` (`277`), `val_genes` (`110`), `sealed_test_genes` (`167`, evaluated in both `Ctrl` and `LPS` = `334` perturbation-state pairs).
- **Inputs (`stage_c_gse327644_inputs_LEAKAGE_FREE.npz`, 47 arrays):**
  - Per-state (`Ctrl`, `LPS`): `ctrl_pb_{st}`, `ctrl_mpc_{st}`, `ctrl_lin_{st}`, `ctrl_det_{st}`, `dev_delta_pb_{st}` (`(277, 17995)`), `val_delta_pb_{st}` (`(110, 17995)`), `ref_{st}_R{1..5}_{pb,mpc}`, plus external `ref_R0_*`.
- **Custodian Ground Truth (`CUSTODIAN_ONLY_stage_c_gse327644_sealed167_gt.npz`, 14 arrays):**
  - Per-state (`Ctrl`, `LPS`): `obs_delta_pb_{st}`, `obs_delta_mpc_{st}`, `pert_lin_{st}`, `de_pval_{st}`, `de_fdr_{st}`, `de_tested_{st}` (`(167, 17995)`).

### 2.3 `D01_GSE314342` — Primary Human CD4+ Alpha-Beta T Cells (4-Donor LODO CRISPRi)
- **Gene axis (`genes`):** `17,995` HGNC symbols.
- **Partitions:** `dev_genes` (`935`), `val_genes` (`10` — Track S4a), `frozen60_genes` (`60` blind targets × `4` donors `D1–D4` = `240` LODO pairs — Track S4b).
- **Inputs (`stage_c_gse314342_inputs_LEAKAGE_FREE.npz`, 91 arrays):**
  - Per-donor (`D1..D4`): `ctrl_{pb,mpc,lin,det}_{d}`, 3-donor leave-one-donor-out `dev3_{pb,mpc}_holdout_{d}` (`(935, 17995)`), `ref_LODO_{d}_R{1..5}_{pb,mpc}`, plus external `ref_R0_*`.
- **Custodian Ground Truth (`CUSTODIAN_ONLY_stage_c_gse314342_frozen60_dual_gt.npz`, 26 arrays):**
  - Per-donor (`D1..D4`): `obs_delta_pb_{d}`, `obs_delta_mpc_{d}`, `pert_lin_{d}`, `de_pval_{d}`, `de_fdr_{d}`, `de_tested_{d}` (`(60, 17995)`).

---

## 3. Frozen Stage C.2 Prediction Files (`08_predictions/stage_c_s2_frozen/`)

All 7 prediction artifacts are cryptographically verified against `PREDICTION_FREEZE_SHA256.json`:
- `cellgemma_s2_1592_raw_predictions.json` — `1,592` CellGemma-E4B native BF16 generations (`170` `transformers_bf16`, `1,422` `vllm_bf16`) with exact `prediction_id`, `dataset_id`, `condition_id`, `reference_level`, `inference_engine`, `batch_id`, `hit_eos`, `truncated`, `new_tokens`, `prompt_sha256`, and `raw_text`.
- `pie_gse{273677,327644,314342}_s2.npz` — `596` PIE zero-shot predictions containing `condition_ids`, `genes`, `delta_p_pred` (`mpc` delta), `lfc_pred` (`log2FC`), and `p_de` (predicted DE probability).
- `state_gse{273677,327644,314342}_s2.json` — `STATE` (`ST-SE-Replogle`, `ST-HVG-Replogle`) zero-shot predictions on strictly task-eligible supported targets (`28/249`: `D03=3`, `D02=24`, `D01=1`).

---

## 4. Supplementary Tables (`09_analysis/stage_d_publication/tables/`)

| Table | Tier | Contents |
| :--- | :--- | :--- |
| `Table_S1_Primary_Layer2_SP50_and_ClusterStats.tsv` | **Confirmatory Primary (Family A)** | Layer 2 `SP@50`, `CondDir@50`, `CovAdjDir@50`, cluster-equal-weighted `CG - Ridge` & `CG - PureNull` differences, 95% CIs, Monte Carlo permutation `p` (`B=5,000`, min `p=0.0002`), Wilcoxon signed-rank `p` (exact vs normal-approximation audited in `nb42_c33_wilcoxon_method_audit.json`), ICC, DEFF, and within-family BH-FDR `q` (`WithinFamily_BH_FDR_q_*`). |
| `Table_S2_InferenceEngine_Stratification_1592.tsv` | **Post-Confirmatory Audit** | All `1,592` CellGemma generations stratified by `inference_engine x dataset x state x reference_level`. |
| `Table_S3_WithinStratum_Observational_EngineComparison.tsv` | **Post-Confirmatory Audit** | Within-stratum observational comparison in `D02 Ctrl R0` (`Transformers n=38 [AAGAB–E2F7]` vs `vLLM n=129 [EIF2AK2–ZNF79]`) with explicit nonrandom alphabetical allocation disclosure. |
| `Table_S4_C1SMOKE_Matched_Dev_Parity_n10.tsv` | **Pre-Execution / Audit** | 10 exact matched development prompts evaluated under both Transformers BF16 and vLLM BF16 with dev-GT `SP@50`, official `r`, and top-50 signed Jaccard. |
| `Table_S5_DirectTarget_Exclusion_and_Separated_OnTarget.tsv` | **Post-Confirmatory Sensitivity** | Target-excluded `SP@50` & Pearson `r`, PLUS strictly separated total-expression vs residual-level on-target metrics distinguishing observed downregulation prevalence, predicted downregulation frequency (`pred < 0`), actual directional agreement accuracy (`sign(pred) == sign(obs)`), balanced directional accuracy, and the trivial always-downregulate baseline (`NB42-C32`). |
| `Table_S6_Disaggregated_StressCurve_R0_R5.tsv` | **Secondary / Exploratory** | 100-condition GPU `R0 -> R5` stress curve disaggregated by cohort (`D03`, `D02`, `D01`) and engine. |
| `Table_S7_Clipping_550Floor_Conflict_Sensitivity.tsv` | **Post-Confirmatory Sensitivity** | Reference clipping (`ON/OFF`), official `550`-gene truncation floor (`ON/OFF`), and contradiction-resolution (`first` vs `drop` vs `last`) sensitivities. |
| `Table_S8_PIE_ExpressionDecile_and_OperationalStrata.tsv` | **Secondary / Exploratory** | PIE `p_de` calibration & `|lfc_pred| > 5` rate across baseline expression deciles (`D1-D10`) and operational target strata (`RQC` vs `GWAS`; `STATE-supported` vs `STATE-unsupported`). |
| `Table_S9_STATE_Supported_PerGene_Audit.tsv` | **Secondary (Family B)** | Per-gene STATE `ST-SE` vs `ST-HVG` vs clipped `B02_R0` vs clipped `B03_R5` evaluation on STATE's native `mpc` scale (plus clipped `pb` sensitivity columns) across all `28` supported targets (`55` cohort-state-donor rows; `zeroshot/k562` checkpoint). |
| `Table_S10_FailureMode_Atlas_1592.tsv` | **Post-Confirmatory Audit** | Operational decoding failure-mode taxonomy across all `1,592` CellGemma generations (EOS, truncation, top-50 contradictions, duplicate looping, bare-sign bursts, sign balance, vocabulary violations). |
| `Table_S11_ClusterAware_Hallmark_Pathways_Exploratory.tsv` | **Secondary / Exploratory (A3/A4)** | Target-cluster-resampled (`B=1,000`) and target-cluster restricted-permutation (`P=2,000`) MSigDB Hallmark v2024.1 pathway inference across `D03`, `D01`, `D02_Pooled`, `D02_Ctrl`, and `D02_LPS` (including scale-matched `B05_Ridge_R5_mpc` and `PIE` matched random controls). |
| `Table_S11b_Top10_Individual_Hallmark_Pathways_ClusterAware.tsv` | **Secondary / Exploratory** | Individual top-10 MSigDB Hallmark pathways per cohort and model (200 rows) with cluster 95% CIs, restricted permutation `p`, BH-FDR `q`, and matched random gene-set controls. |
| `Table_S11c_PIE_Macrophage_Hallmark_LOTO_and_Spearman_Audit.tsv` | **Post-Confirmatory Sensitivity (v1.9)** | Leave-one-target-out (`LOTO`) target-leverage audit, rank-based Spearman `rho`, state-demeaned, and direct-target-excluded stress test for PIE macrophage Hallmark pathways (documenting `TYK2` leverage on IFN-alpha/gamma vs `APICAL_JUNCTION` robustness). |
| `Table_S12_SecondDepth_Ridge_Decoders_and_STATE_Audit.tsv` | **Post-Confirmatory Sensitivity (v1.9 / v2.1)** | Consolidated sensitivity tables: `B05_Ridge` row-shuffled `X_tst`, variance-standardized (z-scored) residual `SP@50` (including CellGemma's 1,000-draw z-scored empirical pure-rank null and paired cluster permutation `p`-values), and `D03` library-stratified ablations; `CellGemma R5 vs R0` paired `SP@50` and mode-collapse Jaccard; offline CPU-recomputed all-13 official Google CellGemma Stage-2 decoders (`05_references/all_13_official_decoders/`, `google/cellgemma-e4b@6212145e`) with paired cluster permutation `p`-values; and vocabulary coverage parity across all 8 `STATE` sub-checkpoints. |
| `Table_S13_Kaggle_GPU_Greedy_Decoding_and_GEO_Audit.tsv` | **Post-Confirmatory Verification (v2.0)** | Live dual-T4 GPU `CellGemma-E4B` precision probe (`FP16 NaN` vs emulated `BF16`) and 18-rollout greedy (`temp=0.0`) vs stochastic (`temp=0.7`) decoding sensitivity across 9 stratified prompts (`max_new_tokens=2048`), raw-GEO `GSE273677` `pb19`-vs-`pb36` CP10k denominator check (`mean r=0.999836`), cross-CPU `np.argsort` top-1,000 exact float32 tie counts, and independent Python 3.12 `arc-pie==1.0.1` `>32 GiB` RAM verification. |
