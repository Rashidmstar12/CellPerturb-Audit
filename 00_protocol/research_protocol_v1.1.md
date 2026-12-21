# CellPerturb-Audit — Research Protocol (Version 1.1 — Stage B Calibrated Draft — NOT LOCKED)

**Working Title:** Beyond the Mean Shift: Independent Evaluation of Biological Fidelity, Reference Dependence and Generalizability in Cellular Perturbation Prediction Models  
**Short Project Name:** CellPerturb-Audit  
**Status:** **DRAFT — NOT LOCKED** (Confirmatory Stage C execution and protocol locking explicitly held pending Go/No-Go authorization)  
**Compute Architecture:** Hybrid Kaggle CPU (all dataset streaming, QC, baseline modeling, evaluation, and statistical inference — ₹0) + **Modal Cloud GPU** (`NVIDIA A100-SXM4-40GB` native `bfloat16` for CellGemma; `NVIDIA L4 24GB` for PIE and STATE). Kaggle dual-T4 (`6.0h/week` quota; CC 7.5 lacks native BF16 and Gemma 4 E4B exhibits hard `FP16` NaN overflow) is retired from confirmatory CellGemma execution.  
**Primary Target Journal:** *Briefings in Bioinformatics* (Backup: *NAR Genomics and Bioinformatics*)

---

## 1. Central Scientific Question & Pre-Specified Hypotheses

**Question:** How much independent, biologically meaningful predictive information do modern cellular foundation models contribute beyond empirical reference responses, and under which experimental conditions do they become unreliable?

- **H1:** Foundation models provide measurable predictive improvement beyond matched empirical references ($G_{\mathrm{AI}} = S_{\mathrm{AI}} - S_{\mathrm{ref}} > 0$). *(Stage B pilot on `GSE273677` $n=25$ shows strongly negative $G_{\mathrm{AI}}$ for global Pearson $\Delta$ across CellGemma and PIE; negative outcomes are pre-specified as primary publishable methodological findings.)*
- **H2:** Predictive performance depends substantially on the availability of target-context experimental reference data (`R0` external vs `R1–R5` nested target development budgets).
- **H3:** Global transcriptomic accuracy (Pearson $\Delta$) does not necessarily imply accurate pathway-level predictions or perturbation discrimination (`PDS_L1`). *(Directly supported in Stage B pilot: PIE achieves $r=+0.855$ on `RIBOSOME_RQC_TRANSLATION` and `80%` on-target knockdown recovery despite global $r=-0.015$; STATE `ST-SE` achieves `PDS_L1=1.000` and `72.2%` pathway direction accuracy despite lower global $r$ than `B02_R0`.)*
- **H4:** Predictive errors differ systematically across molecular and cellular contexts (lineage-specific vs conserved essential perturbations, expression level, OOD decoding failure modes).
- **H5:** Model disagreement and input stability provide prospective reliability signals *(deferred as optional secondary extension after core confirmatory Stage C completes)*.

---

## 2. Verified Mandatory Model Registry (Stage B End-to-End Validated)

Secondary models (`GEARS`, `scGPT`, `TxPert`) and drug-perturbation extensions remain **deferred** until the mandatory 3-model confirmatory benchmark (`CellGemma`, `PIE`, `STATE`) + statistical baselines (`B01–B09`) is complete.

| Model | Priority | Pinned Revision | License | Verified Hardware & Precision | Track A (Zero-Target) | Track B (Controlled Ref) | Stage B End-to-End Findings |
|---|---|---|---|---|---|---|---|
| **CellGemma** (`google/cellgemma-e4b`) | Mandatory | `6212145e0131d3744171739ea5232afc6aaa7c76` | Apache-2.0 | Modal `A100-40GB` **native GPU `bfloat16`** (`batch_size=10`, `32.1s/pred`, `22.35 GB` peak VRAM). `FP16` **REJECTED** (`NaN` on first forward pass); `4-bit NF4` **RESTRICTED TO E08 SUPPLEMENT** (degrades EOS & Jaccard `0.324`). | Yes (`R0`, E04A rank + E04B uncalibrated `k562` transfer) | Yes (`R1–R5`, E04A rank + E04B dev-calibrated, explicitly labeled) | Verified on official `k562 MYC` (`eos=True`, `inv=0`) and 25 external `GSE273677` conditions (`50` prompts). Discovered 3 OOD decoding failure modes (`98%` 4,096-token truncation including greedy `temp=0.0`, English word leakage `+ women`/`+ EVEN`, bare-sign `- - -` degeneration). |
| **PIE** (`ArcInstitute/pie`, `PIE_replogle_xdataset`) | Mandatory | Repo `e6eae9f7`; HF `f6da9607226139a1040b6992736118c9b5c7c313` | Arc Non-Commercial / CC-BY-NC-SA-4.0 | Modal `L4 24GB` (`209s` for 25 queries after 10-min one-time evidence cache build). | Yes (`controls_only=true`, unseen ctx + pert; gene axis intersected with `gene_text`). | Compared against matched baselines on harmonized gene intersection. | Verified end-to-end on all 25 `GSE273677` conditions (`18,172` shared genes). `25/25` coverage on `esm2`, `ncbi_text`, `string_space`, `depmap_gene_effect`, `gene_text`; `18/25` on `perturbation_text`; `0/25` on `context_text`. Trained on `PIE_arc_vcc_25` -> VCC excluded. |
| **STATE** (`ArcInstitute/state`, `SE-600M` + `ST-SE-Replogle` & `ST-HVG-Replogle`) | Mandatory | Repo `9bbfe78a`; `SE-600M` `5a9a80f4`; `ST-SE` `0fa8874b`; `ST-HVG` `60c38102` | Arc Model License | Modal `L4 24GB` (`SE-600M` `566s` for 512 NTC cells; `ST-SE` `21.8s`; `ST-HVG` `18.4s`). | **S2 ONLY** (supported subset of `pert_onehot_map.pt` 2,024 genes); **S3 `UNSUPPORTED`** (tracked strictly separately from `FAILED`). | Optional restricted fine-tuning deferred. | Verified end-to-end on EndoC-βH1 NTC cells via `--tsv` virtual padding (`obsm['X_hvg']` decoded predictions). Vocabulary coverage: `GSE273677` `14/96` (`14.6%`, `3/25` pilot), `GSE327644` `89/554` (`16.1%`), `GSE285092` `0/10` (`0%`). |
| **B01–B09** (Statistical Baselines) | Mandatory | In-repo `07_src/baselines/` | MIT | Kaggle CPU | `B01` zero-shift, `B02` external `R0`, `B04` cross-context | `B03` nested `R1–R5`, `B05` Ridge, `B07` Residual MLP | Exact 7 strictly pre-perturbation features audited; hyperparameters tuned strictly on `validation` split (`Ridge alpha=1.0`, `MLP (32,) alpha=1.0`). `B09` is the replicate noise ceiling. |

---

## 3. Extended External Dataset Provenance & Qualified Contamination Grades (`NB02c`)

No dataset is claimed "certified uncontaminated" or "proven training-free" because undisclosed model pretraining cutoffs and private pre-publication access cannot be ruled out from public metadata alone. All grades reflect explicit, dated public provenance evidence (`NB02c`):

| ID | GEO / BioProject | Biological System & Assay | Earliest Public Footprint (Preprint / GEO / SRA) | CZ CELLxGENE Hits | CellGemma Grade | PIE Grade | STATE Grade | Confirmatory Stage C Role & Caveats |
|---|---|---|---|---|---|---|---|---|
| `D04_GSE285092` | `GSE285092` | Human osteosarcoma (`OS384`, `OS742`, `OS833`), dCas9-KRAB CRISPRi | GEO & SRA public **2026-12-01** *(submitted 2024-12-20; private pre-access unknown)* | `0` | **Provisional Grade A** | **Provisional Grade A** | **Provisional Grade A** | **Post-Cutoff Exploratory Validation ONLY** (25 conditions inspected in Phase 0; NOT untouched confirmatory test; 0/10 genes in STATE vocab). |
| `D03_GSE273677` | `GSE273677` / `PRJNA1142603` | EndoC-βH1 pancreatic beta cells, Zim3-KRAB CRISPRi (*Nat Metab* Jan 2026) | GEO & SRA public `2025-09-22` | `0` | **Grade B** | **Grade B** | **Grade B** | **Primary External Cohort:** 101 targeted -> **99 eligible** (`42` dev + `10` val + `25` **PERMANENTLY QUARANTINED** pilot + **`22` untouched `sealed_final_test`**) + `2` excluded (`FOXA2` n=8, `HNF1A` n=3). |
| `D01_GSE314342` | `GSE314342` / `PRJNA1359008` | Primary human CD4+ T cells, 10x Flex CRISPRi, **4 donors (`D1–D4`)** (*Cell* Aug 2026) | GEO public `2026-02-06`; SRA `2026-05-28` | `0` | **Grade B** | **Grade B** | **Provisional Grade A (ST)** | **Primary Multi-Donor External Cohort (S1 + S4 unseen donor `D4`):** 16-lane Stage B stream verified **1.21M single-sgRNA cells**, `17,995` HGNC-aligned genes (`R1`/`R2` reordering fixed), `57` 4-donor-eligible targets (`28` dev / `10` val / **`19` untouched `sealed_final_test`**). Expandable to additional lanes from 284 available `.h5` files in Stage C if >19 S4 targets are needed. |
| `D02_GSE327644` | `GSE327644` / `PRJNA1450051` | Primary human CD14+ monocyte-derived macrophages (`Ctrl` & `LPS`) (*Nat Biotech* Aug 2026) | **bioRxiv `2025-12-14`** (`10.64898/2025.12.14.692434`); GEO `2026-04-10` | `0` matching *(11 unrelated myeloid hits)* | **Grade B** | **Grade B** | **Provisional Grade A (ST)** | **Primary High-Power External Cohort (State-Dependent `Ctrl`/`LPS`):** All 8 `.h5` lanes streamed; official `guide_role` NTC mapping (`593` Control / `2,332` Targeting); `554` shared eligible perturbations (`277` dev / `110` val / **`167` untouched `sealed_final_test`**). **Single-donor caveat (`RG5581`) — NO S4 donor generalization.** |
| `D00_VCC` | Virtual Cell Challenge | hESC CRISPRi | `2025-06-01` | `0` | **Grade D** | **Grade D** | **Grade C** | **EXCLUDED** from external validation (`decoders/vcc` in CellGemma; `PIE_arc_vcc_25` in PIE). |

---

## 4. Two-Arm Evaluation & Strict Separation of Uncalibrated vs Calibrated Predictions (Experiment E04)

- **Arm E04A (Decoder-Independent Residual Ranking — Primary for CellGemma):** Evaluates raw `+GENE`/`-GENE` residual token lists directly against observed residuals $r^{\text{obs}} = \Delta^{\text{obs}} - \Delta^{\text{ref}}$ via `Signed Precision@20/50/100`, unsigned top-50 overlap, directional accuracy on predicted genes, and rank-weighted residual correlation. Completely immune to decoder calibration confounds.
- **Arm E04B (Continuous Transcriptomic Reconstruction):** Explicitly separates:
  1. **Uncalibrated External Transfer (`Track A` / `Track B Uncalibrated`):** Applies CellGemma's frozen official `k562` `ExpressionDecoder` with zero target-dataset fitting.
  2. **Dev-Only Calibrated Reconstruction (`Track B Calibrated`):** Maps CellGemma's ranked residual tokens onto empirical order-statistic magnitudes learned strictly from the target dataset's `development` split (zero `validation`, `pilot`, or `sealed_final_test` leakage).
- **Gene-Axis Harmonization:** Every head-to-head comparison is evaluated on BOTH the full CellGemma shared HGNC universe (`19,138` in `GSE273677`; `17,995` in `GSE314342`/`GSE327644`) AND the exact pairwise harmonized intersection for PIE (`18,172` genes in `GSE273677`) and STATE (`1,904` shared HVGs).

---

## 5. Leakage Controls, Audit Trails & Publication Governance

- **Quarantine Enforcement:** All 25 `GSE273677` `pilot_eval` conditions are permanently quarantined from confirmatory `sealed_final_test` (`n=22`). All 25 `GSE285092` conditions inspected in Phase 0 are classified as exploratory post-cutoff validation.
- **Auditable Reference Lineage Manifests:** Every reference vector (`R0–R5`) records `source_condition_ids`, `source_donors`, `source_studies`, `split_membership`, `normalization_version`, and `vector_sha256` (`gse273677_reference_lineage.json`, `gse314342_reference_lineage.json`, `gse327644_reference_lineage.json`).
- **Deliberate Leakage-Injection Test Suite (`12_tests/test_leakage_injection.py`):** 14/14 automated unit tests pass, explicitly verifying that direct test-split injection, silent mean-vector contamination (SHA256 mismatch), donor-holdout (`D4`) contamination, and post-perturbation feature injection all trigger hard assertion failures.
- **Authorship & AI-Disclosure Policy (*Briefings in Bioinformatics*):** No manuscript text is auto-generated as final copy; human authors will author the manuscript and disclose AI-assisted engineering/analysis transparently per journal policy.
