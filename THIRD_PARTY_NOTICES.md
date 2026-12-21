# Third-Party Notices & Redistribution Verification Audit

Every third-party file or derived dataset included in the CellPerturb-Audit v2.2.1 Zenodo release bundles (`CellPerturb-Audit-v2.2.1-Zenodo-Clean-Release.zip` and `CellPerturb-Audit-Experimental-Data-NPZ-v2.1.1.zip`) was audited for redistribution permission prior to deposit. The repository's MIT License (`LICENSE`) applies exclusively to investigator-authored code and never supersedes upstream licenses on redistributed third-party assets. Full applicable license texts and attribution notices are bundled in `THIRD-PARTY-LICENSES/APACHE-2.0.txt` and `THIRD-PARTY-LICENSES/CC-BY-4.0-NOTICE.txt`.

---

## 1. Redistributed Third-Party Components (Verified Permissive)

### 1.1 Google DeepMind CellGemma-E4B Stage-2 ExpressionDecoders (All 13 Official Decoders) & Reference Engine
- **Files included:**
  - `05_references/k562_official_decoder/config.json` (68 bytes) & `model.safetensors` (12,100 bytes)
  - `05_references/all_13_official_decoders/{k562,jurkat,rpe1,hepg2,parse,tisch,norman,vcc,dong,emeraldbay,l1000,sciplex,tahoe}/{config.json,model.safetensors}` (154.5 KB total; SHA256 manifest in `05_references/all_13_official_decoders/DECODERS_MANIFEST_SHA256.json`)
  - `02_manifests/nb01_out/raw_docs/cellgemma_space/engine.py`
- **Upstream Source:**
  - Technical report: Wang et al., *Predicting Transcriptional Responses to Diverse Perturbations with CellGemma*, Google DeepMind, December 1, 2026 (`https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf`)
  - Model repository: `https://huggingface.co/google/cellgemma-e4b` (pinned revision `6212145e0131d3744171739ea5232afc6aaa7c76`)
  - Space reference implementation: CellGemma Perturbation Studio (`engine.py`)
- **Upstream License:** **Apache License 2.0** (`THIRD-PARTY-LICENSES/APACHE-2.0.txt`; `https://www.apache.org/licenses/LICENSE-2.0`)
- **Copyright / Attribution:** Copyright Google DeepMind.
- **Redistribution Verification:** Explicitly permitted under Apache License 2.0 with attribution and license notice retention. Included solely to allow 100% air-gapped CPU reproduction of official Stage-2 ExpressionDecoder reconstruction across all 13 released decoders (`stage_d_nb48_all13_decoders_and_zscore_null.py`, `stage_d_nb45_v19_second_depth_remediation.py`) and parity unit tests (`test_direct_bit_exact_parity_against_google_bundled_engine_py`). No modification was made to the upstream weights or `engine.py` file.

### 1.2 Broad Institute GSEA MSigDB Hallmark Gene Sets (`v2024.1.Hs`)
- **File included:** `09_analysis/nb07c_dual_scale/msigdb_hallmark_versioned.json`
- **Upstream Source:** `https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/h.all.v2024.1.Hs.json`
- **Upstream License:** **Creative Commons Attribution 4.0 International (CC BY 4.0)** (`THIRD-PARTY-LICENSES/CC-BY-4.0-NOTICE.txt`)
- **Attribution:** Liberzon A, Birger C, Thorvaldsdottir H, Ghandi M, Mesirov JP, Tamayo P. *The Molecular Signatures Database (MSigDB) hallmark gene set collection.* Cell Systems 2015;1(6):417-425.
- **Redistribution & Modification Verification:** Explicitly permitted under CC BY 4.0 with attribution and modification disclosure (`Copyright (c) 2004-2024 Broad Institute, Inc., Massachusetts Institute of Technology, and Regents of the University of California`). The included `msigdb_hallmark_versioned.json` is a compactly reformatted pathway-to-gene-symbol extract derived from Broad's upstream `h.all.v2024.1.Hs.json` without modifying gene-set memberships (see `THIRD-PARTY-LICENSES/CC-BY-4.0-NOTICE.txt`).

### 1.3 Derived Summary Matrices from Public NCBI GEO Perturb-seq Studies
- **Files included (Companion NPZ Bundle only):**
  - `stage_c_gse273677_inputs_LEAKAGE_FREE.npz` & `CUSTODIAN_ONLY_stage_c_gse273677_sealed22_gt.npz`
  - `stage_c_gse327644_inputs_LEAKAGE_FREE.npz` & `CUSTODIAN_ONLY_stage_c_gse327644_sealed167_gt.npz`
  - `stage_c_gse314342_inputs_LEAKAGE_FREE.npz` & `CUSTODIAN_ONLY_stage_c_gse314342_frozen60_dual_gt.npz`
- **Upstream Public Sources (NCBI GEO):**
  - **GSE273677** (EndoC-betaH1 human pancreatic beta-cell line CRISPRi Perturb-seq; DOI: `10.1038/s42255-025-01407-6`; public release Sep 22, 2025).
  - **GSE327644** (Primary human CD14+ monocyte-derived macrophage SLICeVLP CRISPR KO Perturb-seq; DOI: `10.1038/s41587-026-03258-2`; public release Apr 10, 2026).
  - **GSE314342** (Primary human CD4+ alpha-beta T-cell 4-donor genome-scale CRISPRi Perturb-seq; DOI: `10.1016/j.cell.2026.08.002`; public release Feb 06, 2026).
- **Privacy & Redistribution Verification:** Contains ONLY aggregated gene-level summary statistics (pseudobulk and mean-per-cell `log1p(CP10k)` expression deltas, control means, gene detection fractions, and aggregate Wilcoxon differential-expression `p`/FDR arrays). Contains ZERO raw sequencing reads (FASTQ/BAM), ZERO genotype calls, and ZERO individually identifiable human subject data.

### 1.4 Derived External Replogle / Nadig Mean-Shift Reference Vector (`R0`)
- **File included:** `05_references/pie_native_r0_replogle_nadig_mpc.npz` (with lineage in `05_references/pie_native_r0_lineage.json`)
- **Upstream Source:** Aggregated across four public CRISPRi cell-line perturbation screens (K562, RPE1, HepG2, Jurkat; Replogle et al. *Cell* 2022; Nadig et al. *Nature Genetics* 2025) accessed via `arcinstitute/pie_replogle_nadig_essential` (revision `20c9faef76fc96fdc809871340bd93499413dfe7`).
- **Redistribution Verification:** Contains ONLY a single 1D aggregate mean-shift vector (length 6,642 genes) summarizing cross-context mean perturbation responses; zero upstream model weights or raw single-cell matrices are redistributed.

---

## 2. Third-Party Model Weights & Code NOT Redistributed (License-Restricted)

To respect upstream model-license restrictions, **NO upstream weights or source code** from the following models are redistributed in this archive:
1. **Arc Institute PIE (*Perturbation is Everything*; Verma et al., *bioRxiv* 2026, doi:`10.64898/2026.10.02.756297`; `arcinstitute/PIE_replogle_wdataset`, `arcinstitute/PIE_replogle_xdataset`):** Governed by `pie-model-license` (`MODEL_LICENSE.md`). Only frozen numerical inference outputs generated on public GEO evaluation cohorts (`pie_*_s2.npz`) are archived for benchmark auditability. Users wishing to re-run PIE inference from scratch must obtain PIE weights directly from Arc Institute under `pie-model-license`.
2. **Arc Institute STATE (Adduri et al., *Cell* 2026, doi:`10.1016/j.cell.2026.07.052`; `arcinstitute/ST-SE-Replogle`, `arcinstitute/ST-HVG-Replogle`, `arcinstitute/SE-600M`):** Governed by `arc-institute-model-license` (`MODEL_LICENSE.md`). Only frozen numerical inference outputs (`state_*_s2.json`) are archived. Users wishing to re-run STATE inference must obtain weights directly from Arc Institute under `arc-institute-model-license`.
3. **Google DeepMind CellGemma-E4B 8B LLM Weights (`google/cellgemma-e4b`):** Not redistributed due to archive size (~16 GB); frozen inference text generations (`cellgemma_s2_1592_raw_predictions.json`) are archived under our evaluation outputs. Users wishing to re-run LLM generation may download the pinned Apache-2.0 checkpoint (`6212145e0131d3744171739ea5232afc6aaa7c76`) directly from Hugging Face.
