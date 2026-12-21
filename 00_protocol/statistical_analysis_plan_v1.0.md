# CellPerturb-Audit — Statistical Analysis Plan (Version 1.0 — Phase 0 Draft)

## 1. Experimental Units & Expression Scale

- **Primary Expression Scale:** Subset to shared HGNC protein-coding genes overlapping CellGemma's 19,881-gene vocabulary -> pseudobulk raw UMI counts per `(dataset, library/batch, donor, perturbation)` -> library-size normalize to `CP10K` -> natural `log1p`. Raw replicate pseudobulk counts are preserved in parallel for count-based differential expression (`DESeq2` / `edgeR` / `pydeseq2`).
- **Observed Shift:** $\Delta_g^{\text{obs}} = E_g^{\text{pert}} - E_g^{\text{ctrl}}$ using strictly library-, batch-, and donor-matched non-targeting control (`NTC`) pseudobulk profiles.
- **Observed Residual:** $r_g^{\text{obs}} = \Delta_g^{\text{obs}} - \Delta_g^{\text{ref}}$, where $\Delta_g^{\text{ref}}$ is constructed solely from permitted reference data (`R0` external CRISPRi banks or `R1–R5` target development splits).
- **Control-Cell Convergence (Verified in Phase 0 `NB05_13`):** Subsampling $n_{\text{ctrl}} \ge 32$ NTC cells achieves $r > 0.992$ against the full all-control pseudobulk (`GWAS`: $0.9928 \pm 0.0006$; `RQC`: $0.9925 \pm 0.0007$); $n_{\text{ctrl}} = 16$ achieves $r = 0.985$. Experimental ground truth uses all QC-passing matched NTC cells; single-cell / subsampled control sensitivity is audited via `SA05`.

## 2. Primary & Secondary Endpoints

- **Primary Endpoint (Continuous Arm E04B & Baselines):** Mean condition-level Pearson correlation $r_\Delta = \mathrm{corr}(\Delta^{\text{obs}}, \Delta^{\text{pred}})$ paired with incremental gain over the matched reference baseline $G_{\mathrm{AI}} = r_\Delta(\text{AI}) - r_\Delta(\text{ref})$.
- **Primary Endpoint (Decoder-Independent Arm E04A):** Signed Precision@50 on ranked residual genes (`+GENE` / `-GENE`) against top-50 positive and top-50 negative observed residuals $r_g^{\text{obs}}$.
- **Secondary Endpoints:** Spearman $\Delta$, RMSE, MAE, top-100 DEG AUPRC, top-100 directional accuracy, Perturbation Discrimination Score (`PDS_L1`), MSigDB Hallmark pathway NES correlation & direction agreement (primary pathway collection), operational failure/truncation rate, runtime, and peak VRAM.
- **Undefined Correlations:** Constant predictions (e.g., `B01_no_change`) explicitly report `NaN` for Pearson/Spearman and are compared via RMSE, MAE, and DEG AUPRC without imputation.

## 3. Statistical Inference & Multiple Testing

- **Paired Model Comparisons:** Two-sided paired condition-level bootstrap (2,000 resamples, 95% percentile CI) and paired sign-flip permutation test ($B = 2{,}000$).
- **Hierarchical / Donor-Clustered Data (`GSE314342`):** Cluster-aware bootstrap by donor/perturbation and mixed-effects modeling where repeated donors exist; study-specific estimates are always reported alongside pooled summaries.
- **Multiple Testing:** Benjamini–Hochberg FDR ($\alpha_{\text{FDR}} = 0.05$) across pathway collections and failure-atlas regression predictors.
- **Retrospective vs Prospective Variable Separation (E06 vs E07):** Observed response magnitude ($\|\Delta^{\text{obs}}\|_2$) and replicate agreement (`B09`) are used strictly for retrospective failure characterization (E06), never as prospective reliability features (E07).

## 4. Phase 0 Pilot-Calibrated Sample Size & Precision Target (Section 32)

From `GSE273677` pilot evaluation ($n=25$ held-out perturbations):
- Empirical SD of `R0` external baseline Pearson $\Delta$: $\hat{\sigma}_{R0} = 0.0876$.
- Empirical SD of `R5` target-context baseline Pearson $\Delta$: $\hat{\sigma}_{R5} = 0.1424$.
- At $\hat{\sigma}_{\text{pair}} = 0.088$:
  - $N = 150$ test conditions achieves **95% CI half-width $\pm 0.014$** and **$>98\%$ power** to detect a meaningful gain of $\Delta r = +0.03$ ($>79\%$ power for $\Delta r = +0.02$).
  - $N = 300$ test conditions achieves **95% CI half-width $\pm 0.010$** and **$>97\%$ power** even for $\Delta r = +0.02$.
- **Locked Core Target:** **150–300 independent external test conditions** across `D01_GSE314342` (CD4+ T cells), `D02_GSE327644` (macrophages), `D03_GSE273677` (pancreatic beta cells, $n=22$ sealed test), and `D04_GSE285092` (Grade A osteosarcoma, 22–25 conditions).

## 5. Prespecified Sensitivity Analyses (SA01–SA15)

All 15 sensitivity analyses defined in Section 33 of the Master Plan (`SA01` exclude directly targeted gene through `SA15` leave-one-dataset-out) will be reported as supplementary robustness tables without altering the primary endpoint definition.
