# CellPerturb-Audit — Research Protocol (Version 1.2 — Stage B.2 Validated Draft — NOT LOCKED)

**Working Title:** Beyond the Mean Shift: Independent Evaluation of Biological Fidelity, Reference Dependence and Generalizability in Cellular Perturbation Prediction Models  
**Short Project Name:** CellPerturb-Audit  
**Status:** **DRAFT — NOT LOCKED** (Confirmatory Stage C execution and protocol locking explicitly **HELD** pending independent scientific review of the Stage B.2 review package and explicit investigator Go/No-Go sign-off.)  
**Primary Target Journal:** *Briefings in Bioinformatics* (Backup: *NAR Genomics and Bioinformatics*)

---

## 1. Explicit Methodological & Resource Departure from Original v1.0 Plan

> **Resource Departure Disclosure:** The original v1.0 protocol targeted ₹0 execution solely on free Kaggle CPU + dual-T4 GPUs. Empirical Stage B validation demonstrated that Kaggle T4 GPUs (Compute Capability 7.5, 6.0 h/wk quota) lack native hardware `bfloat16`, while `google/cellgemma-e4b` suffers hard `NaN` overflow on the first forward pass in GPU `float16` and severe decoding degradation in 4-bit NF4 (`Jaccard = 0.324`, forced truncation). Confirmatory Stage C GPU inference therefore departs from the ₹0-only plan and requires a **hybrid architecture**: free Kaggle CPU (₹0) for all dataset streaming, QC, statistical baselines, evaluation, and statistical inference, combined with paid/credit-funded **Modal Cloud GPUs** (`NVIDIA A100-SXM4-40GB` native `bfloat16` for CellGemma; `NVIDIA L4 24GB` for PIE and STATE). Exact measured `8,192`-token costs are budgeted in Section 5 of `statistical_analysis_plan_v1.2.md`.

---

## 2. Central Scientific Question & Pre-Specified Hypotheses

**Central Question:** How much independent, biologically meaningful predictive information do modern cellular foundation models contribute beyond empirical reference responses, and under which experimental conditions do they become unreliable?

- **H1 (Incremental Information Beyond Matched References):** Foundation models provide measurable predictive improvement beyond matched empirical references ($G_{\mathrm{AI}} = S_{\mathrm{AI}} - S_{\mathrm{ref}} > 0$). Negative or null findings are pre-specified as primary publishable methodological outcomes.
- **H2 (Reference-Data Dependence):** Predictive performance depends substantially on the availability of target-context experimental reference data (`R0` external vs `R1–R5` nested target development budgets), quantified with 20-repeat sampling variability (`M09`).
- **H3 (Global vs Pathway-Level Biological Fidelity):** Global transcriptomic correlation does not necessarily imply accurate pathway-level predictions or perturbation discrimination (`PDS_L1`). Pathway correlations MUST report bootstrap 95% CIs, Monte Carlo permutation $p$-values, BH-FDR $q$-values, and size-matched random gene-set controls (`M03`).
- **H4 (Systematic Failure Modes Across Contexts):** Predictive errors and generative decoding defects (truncation without EOS, cross-sign contradictions, duplicate loops, sign-skew collapse, non-gene leakage) differ systematically across perturbation classes, cell states, donors, and input regimes.
- **H5 (Prospective Reliability Signals):** Model disagreement and multi-cell/seed stability *(deferred as optional secondary extension after core confirmatory Stage C completes)*.

---

## 3. Verified Mandatory Model Registry & Stage B.2 Fidelity Audit (`C01`, `C02`)

Secondary models (`GEARS`, `scGPT`, `TxPert`) remain **deferred** until the mandatory 3-model confirmatory benchmark (`CellGemma`, `PIE`, `STATE`) + statistical baselines (`B01–B09`) is complete.

| Model | Pinned Revision | Hardware & Precision | Stage B.2 Fidelity & Eligibility Verdict |
|---|---|---|---|
| **CellGemma** (`google/cellgemma-e4b`) | `6212145e0131d3744171739ea5232afc6aaa7c76` (Apache-2.0) | Modal `A100-40GB` **native GPU `bfloat16`** (`FP16` hard `NaN` rejected; `4-bit NF4` supplement-only). | Prompt bytes, `<bos><|turn>user\n...<turn|>\n<|turn>model\n` wrapper, `add_special_tokens=False`, `eos_token_id=[1, 106]`, and `first_emitted_sign_wins` parsing verified byte-for-byte against Google's official `engine.py`. **Stage B.2 Diagnostic Verdict:** Raising `max_new_tokens` from `4,096` to Google's recommended `8,192` AND switching from pseudobulk to **5 real individual QC-passing EndoC-βH1 NTC cells** (`n=50` prompts at `8,192`) did **not** restore EOS (`1/50 = 2.0%` EOS, identical to `1/50 = 2.0%` for `4,096` pseudobulk), did **not** eliminate contradictions (`92–96%` of outputs; `35.6–55.1` contradictions/pred), and did **not** rescue biological accuracy (5-cell aggregated `R5` $r = 0.0704$ vs matched `B03_R5` $r = 0.2993$ and `B05_Ridge` $r = 0.3596$). Even official `k562 DNMT1` and `tahoe Panobinostat` reached `8,192` (`eos=False`) serially, while `k562 MYC` (`temp=0.7`) terminated cleanly at `1,227` tokens (`0` contradictions). Serial (`bs=1`) vs left-padded batched (`bs=4`) parity confirmed zero attention-mask corruption, with 1-ULP `bfloat16` tie-breaking swaps after 6–17 tokens causing autoregressive trajectory bifurcation. |
| **PIE** (`ArcInstitute/pie`, `PIE_replogle_xdataset`) | Repo `e6eae9f7`; HF `f6da9607226139a1040b6992736118c9b5c7c313` | Modal `L4 24GB` (`~8.4s/query` after evidence cache). | Verified end-to-end on `18,172` harmonized genes (`GSE273677`). Scale audit (`M08`): `delta_p_pred` matches `log1p(CP10k)` `obs_delta` (`r = -0.0151`, target observed-sign match `76%`); `lfc_pred` (`[-3.05, +27.25]`, `21.1% > 5`) is evaluated strictly against true `obs_log2FC` (`r = +0.0632`, `rho = -0.0615`, `RMSE = 9.62`). Pathway BH-FDR audit (`M03`): `RIBOSOME_RQC_TRANSLATION` survives FDR (`r = 0.855`, 95% CI `[0.187, 0.974]`, `q = 0.016`, random control `r = -0.024`); `ER_STRESS_UPR` (`r = 0.605`, `q = 0.032`) has a 95% CI spanning zero (`[-0.134, 0.888]`). |
| **STATE** (`ArcInstitute/state`, `SE-600M` + `ST-SE-Replogle` & `ST-HVG-Replogle`) | Repo `9bbfe78a`; `SE-600M` `5a9a80f4`; `ST-SE` `0fa8874b`; `ST-HVG` `60c38102` | Modal `L4 24GB` (`SE-600M` ~9.4m/512 NTC cells; `ST` ~20s). | **S2 supported subset ONLY** (`pert_onehot_map.pt` 2,024-gene vocab); unsupported targets tracked separately as `UNSUPPORTED` (`S3`), never `FAILED`. Because only `3/25` `GSE273677` pilot genes (`ABCE1`, `HBS1L`, `NEMF`) are supported, **all pilot STATE metrics are strictly descriptive, not inferential (`M01/M02`)**. Confirmatory power for STATE comes primarily from `GSE327644` (`89/554` supported) and `GSE314342` (`v1_2_outcome_blind_test`). |
| **Statistical Baselines (`B01–B09`)** | In-repo `07_src/evaluation/evaluate_stage_b2.py` | Kaggle CPU (₹0) | Includes `B01` zero-shift (`NaN` correlations, `C10`), `B02` clipped `R0`, `B03` clipped `R1–R5`, `B04` cross-donor/cross-context same-perturbation transfer, `B05` val-tuned 7-feature Ridge, `B07` val-tuned Residual MLP, **`B08` trivial CRISPRi target-knockdown prior (`M05`)**, calibrated **shuffled-rank negative control (`C07`)**, and `B09` empirical replicate agreement reference. |

---

## 4. External Dataset Provenance, Contamination Grades & Outcome-Blind Governance (`C08`)

No public dataset is claimed "certified uncontaminated." All grades reflect dated public footprint evidence (`NB02c`) and strict outcome-blind split governance (`NB05e`):

| ID | GEO / BioProject | Biological System & Assay | Earliest Public Footprint | CellGemma / PIE / STATE Grade | Locked Split & Outcome-Blind Governance Status (v1.2) |
|---|---|---|---|---|---|
| `D04_GSE285092` | `GSE285092` | Human osteosarcoma (`OS384/742/833`), CRISPRi | GEO/SRA `2026-12-01` | Provisional A / A / A | **Post-Cutoff Exploratory Validation ONLY** (`25` conditions inspected in Phase 0; `0/10` in STATE vocab). |
| `D03_GSE273677` | `GSE273677` / `PRJNA1142603` | EndoC-βH1 pancreatic beta cells, CRISPRi (*Nat Metab* Jan 2026) | GEO/SRA `2025-09-22` | Grade B / B / B | `101` -> `99` eligible (`42` dev + `10` val + `25` **PERMANENTLY QUARANTINED** pilot + **`22` untouched `sealed_final_test`**) + `2` excluded (`FOXA2`, `HNF1A`). |
| `D02_GSE327644` | `GSE327644` / `PRJNA1450051` | Primary human CD14+ monocyte-derived macrophages (`Ctrl` & `LPS`) (*Nat Biotech* Aug 2026) | **bioRxiv `2025-12-14`** (`10.64898/2025.12.14.692434`); GEO `2026-04-10` | Grade B / B / Prov A (ST) | All 8 `.h5` lanes streamed; `554` shared targets (`277` dev / `110` val / **`167` untouched `sealed_final_test`** × 2 correlated states `Ctrl`/`LPS`). **Single-donor (`RG5581`) caveat: NO S4 donor generalization; `Ctrl`/`LPS` analyzed within-state and with paired cluster-aware tests, never as `334` independent units.** |
| `D01_GSE314342` | `GSE314342` / `PRJNA1359008` | Primary human CD4+ T cells, 10x Flex CRISPRi, **4 donors (`D1–D4`)** (*Cell* Aug 2026) | GEO `2026-02-06`; SRA `2026-05-28` | Grade B / B / Prov A (ST) | **Expanded in Stage B.2 (`NB05e`, 32 balanced lanes = 8 lanes × 4 donors, `2.45M` cells, NO 120-cap):** `2,325` 4-donor-eligible targets (`935` dev + `10` preserved val + **`19` v1.1 outcomes-exposed targets PERMANENTLY QUARANTINED** + **`1,361` genuinely outcome-blind `v1_2_outcome_blind_test` targets**, of which `303` have ≥50 cells in every donor `D1–D4`). Zero outcome-derived columns exported for blind test targets; custodian-only ground truth (`CUSTODIAN_ONLY_gse314342_v12_blind_test_gt.npz`) isolated outside review artifacts. Full **4-donor Leave-One-Donor-Out (LODO)** verified on `validation_benchmark`. |
| `D00_VCC` | Virtual Cell Challenge | hESC CRISPRi | `2025-06-01` | Grade D / D / C | **EXCLUDED** (`decoders/vcc` in CellGemma; `PIE_arc_vcc_25` in PIE). |

---

## 5. Canonical Parsing, Evaluation Tracks & Leakage Audit Controls

1. **Single Canonical Signed-Gene Parser (`C03`, `07_src/evaluation/canonical_parser.py`):** Preserves exact autoregressive emission order across ALL models and arms. Primary policy: `first_emitted_sign_wins` (matching Google's official `engine.py` `seen` set). Mandatory sensitivity policy: `exclude_contradictory`. Separately audits truncation, cross-sign contradictions, same-sign duplicates, OOV signed tokens, bare signs, and non-signed invalid tokens.
2. **Unified Clipped Reference Baseline (`C06`):** Every model (baselines, Ridge, MLP, Arm E04A, Arm E04B) uses the exact effective non-negative clipped shift $\Delta_{\text{ref,eff}} = \max(0, C + \mu_{\text{ref}}) - C$ and observed residual $r_{\text{obs}} = \Delta_{\text{obs}} - \Delta_{\text{ref,eff}}$.
3. **Strict Track A vs Track B Separation (`C07`):**
   - **Track A (Zero Target-Context Perturbation Data):** Only external `R0` references and frozen external decoders (`k562` transfer for CellGemma; zero-shot PIE; zero-shot STATE S2). Zero target-dataset calibration allowed.
   - **Track B (Controlled Target-Context Reference Budgets `R1–R5`):** Reference-specific dev calibration (`dev_res_R5` for `R5`; `dev_res_R0` strictly as an explicitly labeled Track B ablation), ALWAYS paired against a **calibrated shuffled-rank negative control** matching exact `(n_up, n_down)` budgets and a **trivial target-KD prior (`B08`)**.
4. **CellGemma Input Regime & Token Cap Policy for Stage C (Pending Go/No-Go Decision):**
   - Because Stage B.2 demonstrated that single-cell inputs at `8,192` tokens produce `98%` truncation, `92–96%` contradictions, and `r = 0.0704` (5-cell aggregated) vs `0.0790` (`8,192` pseudobulk) and `0.1026` (`4,096` pseudobulk), Stage C proposes **one deterministic real QC-passing single cell OR pseudobulk** per condition at `max_new_tokens=8192` as primary (matching Google's official specification) plus a pre-specified **`K=5` multi-cell sensitivity arm** on `GSE273677` (`n=22`) and `20`-condition subsets of `GSE327644`/`GSE314342` (or `4,096` cap ONLY if explicitly authorized by the investigator given the `4.3×` cost reduction and identical top-50/top-100 ranking behavior).
5. **Production & Real-Data Verification Suite (`12_tests/`, `20/20 PASSED`):** Exercises exact production code (`parse_cellgemma_output`, `pearson_nan`, `spearman_nan`, `evaluate_e04a_unified`, `effective_clipped_reference`) and validates SHA256 lineage and outcome-blind split governance directly on real on-disk `GSE273677`, `GSE327644`, and `GSE314342` v1.2 files.
