# CellPerturb-Audit — Research Protocol (Version 1.0 — Phase 0 Feasibility-Calibrated Draft)

**Working Title:** Beyond the Mean Shift: Independent Evaluation of Biological Fidelity, Reference Dependence and Generalizability in Cellular Perturbation Prediction Models  
**Short Project Name:** CellPerturb-Audit  
**Status:** Phase 0 Execution-Audited Pre-Registration Draft (Lock pending completion of GPU pilot `NB03`/`NB12`)  
**Compute Platform:** Kaggle CPU and GPU (dual NVIDIA Tesla T4, 2 × 14.56 GB VRAM, CUDA 13.0, PyTorch 2.11+cu130, `transformers 5.20.2`)  
**Primary Target Journal:** *Briefings in Bioinformatics* (Backup: *NAR Genomics and Bioinformatics*)

---

## 1. Central Scientific Question & Pre-Specified Hypotheses

**Question:** How much independent, biologically meaningful predictive information do modern cellular foundation models contribute beyond empirical reference responses, and under which experimental conditions do they become unreliable?

- **H1:** Foundation models provide measurable predictive improvement beyond matched empirical references ($G_{\mathrm{AI}} = S_{\mathrm{AI}} - S_{\mathrm{ref}} > 0$).
- **H2:** Predictive performance depends substantially on the availability of target-context experimental reference data (`R0` external vs `R1–R5` nested target development budgets).
- **H3:** Global transcriptomic accuracy (Pearson $\Delta$) does not necessarily imply accurate pathway-level predictions (MSigDB Hallmark primary; Reactome/GO secondary).
- **H4:** Predictive errors vary systematically across pre-specified biological properties (gene class, baseline abundance, CRISPR mechanism, primary vs cell-line context, donor variance).
- **H5:** Model disagreement and input stability provide prospective predictive signal for unreliable predictions (optional E07 extension).

Negative findings on any hypothesis are explicitly pre-specified as scientifically informative outcomes.

---

## 2. Verified Model Registry & Fair Comparison Tracks (Audited via Kaggle `NB01` & `NB04`)

| Model | Priority | Pinned Revision | License | Track A (Zero-Target) | Track B (Controlled Ref) | Key Phase 0 Compatibility Findings |
|---|---|---|---|---|---|---|
| **CellGemma** (`google/cellgemma-e4b`) | Mandatory | `6212145e0131d3744171739ea5232afc6aaa7c76` | Apache-2.0 | Yes (`R0` external ref, E04A rank arm) | Yes (`R1–R5`, E04A + E04B calibrated decoder) | Open (`gated=False`); 13 dataset-specific MLP decoders (`input_dim=12, hidden=[32,32,32]`); requires `kg_sentences.json` (19,881 genes) + exact prompt preamble. Trained on 10 perturbation datasets incl. Norman, Nadig/Replogle, **VCC**. |
| **PIE** (`ArcInstitute/pie`, `PIE_replogle_xdataset`) | Mandatory | Repo `e6eae9f7`; HF `f6da9607226139a1040b6992736118c9b5c7c313` | Non-Commercial / CC-BY-NC-SA-4.0 | Yes (`controls_only=true` query on unseen ctx/pert) | Yes (evaluated alongside matched baselines) | `arc-pie 1.0.1` installs cleanly in isolated Python 3.12 `uv` venv on Kaggle (55s); 922 MB checkpoint. Outputs `p_de`, `lfc_pred`, `delta_p_pred`. Trained on Tahoe, Jiang, **ARC VCC 25**, Orion. |
| **STATE** (`ArcInstitute/state`, `ST-SE-Replogle`) | Mandatory | Repo `9bbfe78a`; HF `0fa8874b6e3bdf909b09c53c97ad5dc58b18a08f` | Arc Model License | **S2 ONLY** (known pert in unseen ctx, 2,024 Replogle genes); **S3 UNSUPPORTED** | Yes (restricted fine-tuning) | `arc-state` installs cleanly in isolated Python 3.12 `uv` venv (40s). `pert_rep: onehot` (2,024 genes); requires `SE-600M` (`X_state`) embeddings. Per Section 6, unseen perturbations absent from `pert_onehot_map.pt` are logged `UNSUPPORTED`. |
| **GEARS** (`snap-stanford/GEARS`) | Secondary | `f374e43e197b295016d80395d7a54ddb81cc6769` | MIT | Unsupported (requires target training) | Yes (Track B) | Dataset-specific graph model. |
| **scGPT** (`bowang-lab/scGPT`) | Secondary | `cebd6fae655b9c585a4807daa3ac31bb764f06b4` | MIT | Unsupported without fine-tuning | Yes (Track B) | Pretrained 2023–2024; post-2025 datasets are Grade A. |
| **B01–B09** (Statistical Baselines) | Mandatory | In-repo `07_src/baselines/` | MIT | `B01`, `B02` (external R0), `B04`, `B08` | `B03` (`R1–R5`), `B05` Ridge, `B06` k-NN, `B07` Residual MLP | `B09` is the empirical replicate agreement ceiling, not a predictive model. |

---

## 3. Verified External Dataset Portfolio & Contamination Audit (Audited via Kaggle `NB02`, `NB02b`, `NB05b`)

| ID | GEO / Source | Biological System | First Public Release | CellGemma Grade | PIE Grade | STATE Grade | Role & Phase 0 Verification |
|---|---|---|---|---|---|---|---|
| `D04_GSE285092` | `GSE285092` | Human osteosarcoma (`OS384`, `OS742`, `OS833`), dCas9-KRAB CRISPRi | **2026-12-01** | **A** | **A** | **A** | **True Post-Cutoff Grade A** (372 MB; 25 TF perturbations `>=30` cells / 22 `>=50` cells across 3 lines; 19,138 KG gene overlap; verified knockdown). |
| `D03_GSE273677` | `GSE273677` | EndoC-βH1 pancreatic beta cells, Zim3-KRAB CRISPRi (*Nat Metab* Jan 2026) | 2025-09-22 | **B** | **B** | **B** | **Primary External & Pilot Dataset** (1.41 GB; 99/101 eligible perturbations `>=50` cells; 9 replicates; B09 top-500 median $r=0.515$; 19,138 KG genes). |
| `D01_GSE314342` | `GSE314342` | Primary human CD4+ T cells, genome-scale CRISPRi, 4 donors (*Cell* Oct 2026) | 2026-02-06 | **B** | **B** | **A** | **Primary External (Multi-Donor S4)**. Per-GSM `.h5` streaming (~600 MB/lane; avoids 163 GB tar); 137,668 QC cells & 17,995 KG genes audited in lane 1. |
| `D02_GSE327644` | `GSE327644` | Primary human CD14+ monocyte-derived macrophages, Ctrl/LPS (*Nat Biotech* Aug 2026) | 2026-04-10 | **B** | **B** | **A** | **Primary External (Single-Donor Caveat: `RG5581`)**. Per-GSM `.h5` (~678 MB/lane); 345 targets `>=50` cells in lane 1; 17,995 KG genes. Separate from CRISPRi in SA08 if KO confirmed. |
| `D00_VCC` | Virtual Cell Challenge | hESC CRISPRi | 2025-06-01 | **D** | **D** | **C** | **EXCLUDED from external validation** — `NB01` confirmed training overlap in both CellGemma (`decoders/vcc`) and PIE (`arcinstitute/PIE_arc_vcc_25`). |
| `D00_ReplogleNadig` | scPerturb Zenodo | K562 / RPE1 / HepG2 / Jurkat CRISPRi | 2022–2024 | **D** | **D** | **D** | Technical verification & `R0` external reference bank only. |
| `D00_GSE133344` | Norman 2019 | K562 CRISPRa | 2019-08-08 | **D** | **B** | **B** | Technical verification only. |

---

## 4. Two-Arm Decoder-Independent Evaluation (Experiment E04)

- **Arm E04A (Decoder-Independent Residual Ranking — Primary for Frozen Track A):** Compute observed residual $r_g^{\text{obs}} = \Delta_g^{\text{obs}} - \Delta_g^{\text{ref}}$ relative to the identical permitted reference (`R0` external or `R1–R5` dev). Evaluate CellGemma's raw `+GENE`/`-GENE` sequence and competing continuous models' top-ranked residuals via **Signed Precision@50**, Signed Recall@50, and residual directional concordance.
- **Arm E04B (Continuous Expression Reconstruction — Labeled Calibrated/Adapted):** Fit a lightweight dataset-specific decoder using **only permitted development data** (hyperparameters tuned on `validation`, frozen prior to `sealed_final_test`). Strictly prohibited from using any target-dataset outcomes in `R0` zero-reference mode.

---

## 5. Leakage Prevention & Reproducibility Safeguards

- Strict physical dataset separation on Kaggle: inference notebooks mount ONLY `cellperturb-04-references` (zero observed outcomes); ground truth is joined exclusively in CPU evaluation notebooks.
- Automated unit tests (`12_tests/`) verify zero train/val/pilot/test condition overlap, strict nesting $R1 \subset R2 \subset R3 \subset R4 \subset R5$, zero target data in `R0`, and absence of observed outcome columns in raw `prediction_manifest.parquet`.
- Pilot conditions (`pilot_eval`, $n=25$ in `GSE273677`) are permanently quarantined from `sealed_final_test` ($n=22$).
- Manuscript preparation will adhere strictly to *Briefings in Bioinformatics* AI-use disclosure policies (human-authored manuscript; full disclosure of AI-assisted coding/data engineering).
