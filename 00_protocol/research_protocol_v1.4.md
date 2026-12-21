# CellPerturb-Audit — Research Protocol v1.4 (Stage C Confirmatory Registration)

> **REGISTRATION STATUS: LOCKED & REGISTERED (`2026-12-03T20:13:17.829700+00:00`)** — Stage C.1 dev-only smoke tests passed on genuine `NVIDIA A100-SXM4-40GB` (`39.52 GiB`) and `NVIDIA L4` (`22.08 GiB`). Zero Stage C.2 sealed test outcomes accessed prior to lock.

---

## 1. Title & Positioning

- **Working Title:** ***Beyond the Mean Shift: Auditing Reference Dependence, Decoding Reliability and Biological Fidelity in Cellular Foundation Models***
- **Short Project Name:** `CellPerturb-Audit`
- **Target Journal:** *Briefings in Bioinformatics* (alternatives: *Bioinformatics*, *NAR Genomics and Bioinformatics*)
- **Study Type:** Pre-registered independent methodological audit of cellular perturbation foundation models on three external single-cell CRISPR perturbation cohorts; no new wet-lab experiments.

---

## 2. Four-Layer Evaluation Framework

| Layer | Role | Core Scientific Question | Locked Endpoints |
|---|---|---|---|
| **Layer 1: Reference Information** | Structural Context | How much global transcriptomic correlation arises purely from context-specific empirical mean responses? | `R0` external CRISPRi mean vs strictly nested `R1–R5` target-context draws (20-repeat CPU baseline curves; 1 pre-specified nested draw GPU stress curve on `100` frozen condition pairs) |
| **Layer 2: Model-Generated Biological Information** | **PRIMARY CONFIRMATORY ENDPOINT** | Does the model rank genuine perturbation-specific residual genes better than an information-matched statistical predictor and pure chance, independent of any continuous decoder? | **Decoder-independent `Signed Precision@50` (Arm E04A)** vs `B05_Ridge` (7 pre-perturbation features) AND vs **pure decoder-independent `1,000`-draw without-replacement randomized gene-label null** (C17: preserves exact top-K sign sequence & coverage; zero dev calibration). Complemented by `CondDir@K`, `CovAdjDir@K`, and `Coverage@K` at $K \in \{20, 50, 100, 500\}$. |
| **Layer 3: Operational Output Integrity** | Reliability & Safety Audit | How reliably does generative autoregressive inference respect termination budgets, sign consistency, and vocabulary constraints? | EOS rate, truncation rate at `max_new_tokens=8192`, cross-sign contradictions, same-sign duplicates, **true model-vocabulary violations** vs **dataset-missing valid KG genes** (`19,881`-gene KG vocab), bare-sign/invalid tokens |
| **Layer 4: Continuous Reconstruction & Biological Pathways** | **SECONDARY / COMPLEMENTARY ENDPOINT** | What continuous expression fidelity, DE gene recovery, and pathway concordance emerge under official decoding, calibration, and native-scale evaluation? | Official truncation-aware `ExpressionDecoder` (`eff = max(len, 550)` when truncated, bit-exact to Google `engine.py`); reference-specific Track B dev calibration (with magnitude-calibrated shuffled control retained strictly here for Layer 4); PIE native `mpc36` scale vs **exact PIE-native `mpc` external `R0`** (C20) + conditional Wilcoxon DE `spearman_lfc`/`direction_match` + `p_de` & `|delta_p|` AUPRC vs DE prevalence & baselines; STATE strictly on task-eligible subsets; versioned **MSigDB Hallmark `v2024.1.Hs`** + domain modules against **expression-abundance & detection-frequency matched random controls** |

---

## 3. Frozen Deployment Configuration & Modality Separation (C16, C18, C19, C21)

1. **Primary CellGemma Input Representation (C18 — FROZEN):**
   - Primary Stage C Scenario `S2` uses **1 pooled pseudobulk NTC control expression profile per condition-context** (`input_representation = "pseudobulk_pool_primary"`) with `google/cellgemma-e4b` (`rev 6212145e0131d3744171739ea5232afc6aaa7c76`), native `bfloat16`, `max_new_tokens=8192`, `temperature=0.7`, `do_sample=True`, `seed=42`, `batch_size=10`.
   - All primary S2 CellGemma conclusions are explicitly scoped to this **pseudobulk deployment configuration**; single-cell vs pseudobulk deployment sensitivity is interpreted strictly from the prespecified `K=5` single-cell diagnostic experiment without claiming broad invalidation of untested multi-cell single-cell regimes.
2. **Modality Compatibility & Cohort Designation (C19 & C21):**
   - Audit of Google's `cellgemma/README.md` and `engine.py` verified that `google/cellgemma-e4b` was trained on CRISPRi (`nadig/replogle`, `vcc`) and CRISPRa (`norman`), and exposes only `Gene knockdown: {kg_sent}` for CRISPR loss-of-function (no `Gene knockout:` template exists).
   - **Primary In-Modality CRISPRi Cohorts (Analyzed Together & Per-Cohort):**
     - **`D03_GSE273677`** (EndoC-$\beta$H1 human pancreatic $\beta$-cells, CRISPRi): `42` development, `10` validation, `25` quarantined `pilot_eval`, **`22` sealed_final_test** conditions (`19,138` shared KG genes).
     - **`D01_GSE314342`** (Primary human CD4+ T cells, 32 lanes, 4 donors `D1–D4`, CRISPRi): `935` development, `10` validation_benchmark, `19` v1.1 quarantined, **`60` deterministically frozen outcome-blind test targets** (`>=50` cells in all 4 donors, `0` overlap with old `57` exposed inventory) evaluated across **ALL 4 held-out donors** (`240` donor-target pairs). Explicitly separated into **Track S4a** (known-perturbation unseen-donor on validation/dev folds; `B04` & `STATE` eligible) vs **Track S4b** (PRIMARY confirmatory unseen-perturbation unseen-donor on the `60` frozen targets; `B04` excluded).
   - **Separately Labeled Cross-Modality Loss-of-Function Transfer Arm (C19):**
     - **`D02_GSE327644`** (Primary human macrophages, single donor `RG5581`, `Ctrl` & `LPS`, CRISPR-Cas9 KO): reconciled to exact locked manifest **`277` development, `110` validation_benchmark, `167` sealed_final_test (`554` total perturbations; `334` sealed condition-states)** (C21). Evaluated via CellGemma's `Gene knockdown:` prompt strictly as a **cross-modality KO-to-KD transfer stress test**, analyzed strictly separately from CRISPRi cohorts and never used as standalone evidence of in-modality failure; single-donor limitation explicitly maintained.
   - **Cross-Dataset Target Independence:** Verified **`0` overlapping gene symbols** across all `22 + 167 + 60 = 249` confirmatory test targets.
3. **Comparator Models (No New Models Added):**
   - **PIE (`arc-pie==1.0.1`, `arcinstitute/PIE_replogle_xdataset`, rev `f6da9607226139a1040b6992736118c9b5c7c313`):** Evaluated on all `596` core pairs on BOTH unified pseudobulk and exact native `mpc` scale against **exact PIE-native `mpc` external `R0`** (`arcinstitute/pie_replogle_nadig_essential@20c9faef...`, SHA256 `8f7b0194...`, C20).
   - **STATE (`arc-state`: `SE-600M` + `ST-SE-Replogle` + `ST-HVG-Replogle`):** Evaluated **strictly** on perturbation-vocabulary-eligible overlap targets per cohort; unsupported targets are explicitly documented and never counted as failures.
   - **Statistical Baselines (`B01–B08`):** Computed on free Kaggle CPU (`₹0`) with exact scale-matching (`pb` and `mpc`) and 20-repeat strictly nested reference curves.

---

## 4. Hardware Truthfulness, Resource Departure & Spending Cap (C16)

- **Resource Departure from v1.0:** Original v1.0 planned ₹0 execution on Kaggle CPU + dual-T4 GPUs. Empirical Stage B testing established that Kaggle T4 (SM 7.5) lacks native BF16 (`google/cellgemma-e4b` overflows to `NaN` in FP16 and degrades in 4-bit NF4). Stage C uses Kaggle CPU (`₹0`) for all streaming, QC, baselines, and statistics, paired with paid Modal cloud GPUs (`A100` BF16 for CellGemma; `L4 24GB` for PIE/STATE).
- **Hardware Reporting Correction (C16):** Stage B.3 `bs=10` benchmark requested `A100-40GB` on Modal, which provisioned an **`NVIDIA A100-SXM4-80GB`** (`79.28 GiB`), measuring `22.349 GiB` peak allocated VRAM and `70.06s/pred`. Accordingly, the `A100-40GB` estimate (`\$77.45`) is explicitly treated as an extrapolation, whereas the `A100-80GB` estimate (`\$91.76`) reflects observed hardware pricing. Stage C.1 and C.2 log assigned `gpu_name`, both **allocated and reserved** peak VRAM, runtime, and cumulative estimated cost, enforcing an **automated `\$95.00` circuit-breaker strictly below the investigator's `\$100.00` S2 ceiling**.

---

## 5. Pre-Registered Execution & Outcome-Blind Governance (C23)

1. Every single one of the `1,592` CellGemma S2 generations (`44` D03 core + `88` D03 stress + `668` D02 core + `200` D02 stress + `480` D01 core + `112` D01 stress) is enumerated in `04_splits/stage_c_s2_executable_job_manifest_1592.tsv` with unique `prediction_id`, `batch_id`, `batch_position`, `control_sha256`, `reference_sha256`, `prompt_sha256`, `checkpoint_revision`, `random_seed=42`, and output destination.
2. The `100` intermediate-reference stress-curve condition pairs (`22` D03 + `50` D02 Ctrl + `28` D01 balanced `7/donor`) are frozen in `04_splits/stage_c_s2_frozen_100_stress_curve_conditions.tsv`.
3. All `CUSTODIAN_ONLY_*` ground-truth files remain completely sealed until ALL Stage C.2 predictions (CellGemma `1,592`, PIE `596`, STATE eligible subsets, CPU baselines) are frozen, verified for completeness, and SHA256-checksummed. No selective re-running of unfavorable predictions is permitted.
