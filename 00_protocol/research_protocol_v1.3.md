# CellPerturb-Audit — Research Protocol v1.3 (DRAFT — NOT LOCKED)

> **PROTOCOL LOCK STATUS: DRAFT — NOT LOCKED.** Confirmatory Stage C execution and protocol locking remain explicitly **HELD** pending independent scientific review of `CellPerturb-Audit_StageB_v1.3_Final_Readiness.zip` and formal investigator GO approval.

---

## 1. Title & Positioning

- **Working Title (Revised per v1.2 Review):**  
  ***Beyond the Mean Shift: Auditing Reference Dependence, Decoding Reliability and Biological Fidelity in Cellular Foundation Models***
- **Short Project Name:** `CellPerturb-Audit`
- **Target Journal:** *Briefings in Bioinformatics* (alternatives: *Bioinformatics*, *NAR Genomics and Bioinformatics*)
- **Study Type:** Independent methodological audit and evaluation framework using publicly available single-cell CRISPR perturbation datasets; no new wet-lab experiments.

---

## 2. Central Scientific Question & Four-Layer Evaluation Framework

**Central Question:** How much independent, biologically meaningful perturbation-specific predictive information do modern cellular foundation models contribute beyond empirical reference responses, how sensitive is that performance to decoding reliability and expression-scale conventions, and under which biological and experimental regimes do these models succeed or fail?

To prevent cross-tissue decoder transfer (`k562 -> EndoC-βH1 / primary human cells`) from confounding core foundation-model inference, all Stage C analyses are organized under a **Four-Layer Evaluation Framework**:

| Layer | Role in Manuscript | Core Question | Primary Metrics / Audits |
|---|---|---|---|
| **Layer 1: Reference Information** | Structural Context | How much global correlation comes from context-specific empirical mean responses? | `R0` external CRISPRi mean vs strictly nested `R1–R5` target-context draws (20-repeat CPU baseline curves; 1-draw GPU stress curve) |
| **Layer 2: Model-Generated Biological Information** | **PRIMARY CONFIRMATORY ENDPOINT** | Does the model rank genuine perturbation-specific residual genes better than matched statistical baselines and chance, independent of any continuous decoder? | **Decoder-independent `Signed Precision@50` (Arm E04A)** vs information-matched `B05_Ridge`, `B07_MLP`, and sign-preserving randomized ranking control; complemented by **conditional directional accuracy**, **coverage-adjusted directional accuracy**, and **output coverage** across $K \in \{20, 50, 100, 500\}$ |
| **Layer 3: Operational Output Integrity** | Reliability & Safety Audit | How reliably do generative models respect generation budgets, sign consistency, and vocabulary constraints? | EOS termination rate, truncation rate at `max_new_tokens=8192`, cross-sign contradictions, same-sign duplicates, **true model-vocabulary violations** separated from **dataset-missing valid KG genes**, bare-sign and non-signed artifacts |
| **Layer 4: Continuous Reconstruction & Biological Pathways** | **SECONDARY / COMPLEMENTARY ENDPOINT** | What continuous accuracy and pathway fidelity emerge after official decoding, context calibration, or native-scale evaluation? | Official truncation-aware `ExpressionDecoder` (`eff = max(len, 550)` when truncated) vs exact matched-cell reference-only baselines; reference-specific Track B dev calibration; PIE dual-scale (`pb19` + exact native `mpc36` + DE-masked `lfc_pred`/`p_de`); STATE strictly task-eligible subsets; versioned **MSigDB Hallmark `v2024.1.Hs`** + domain modules against **expression-abundance & detection-frequency matched random gene-set controls** |

---

## 3. Models Evaluated (Pinned Artifacts — No Unplanned Model Expansion)

| Model | Pinned Artifact / Version | Native Inference & Evaluation Rules |
|---|---|---|
| **CellGemma** | `google/cellgemma-e4b` (`rev 6212145e0131d3744171739ea5232afc6aaa7c76`), native BF16 on A100 | Prompt preamble, gene-ranking format, and Stage-2 `ExpressionDecoder` matched bit-for-bit to Google's official `engine.py` (including truncation-aware `eff = max(len, 550)` floor). Primary Stage C budget: `max_new_tokens=8192`, `batch_size=10` (empirically verified `22.349 GB` peak VRAM, `70.06s/pred` on A100-40GB). |
| **PIE** | `arc-pie==1.0.1` (Arc Institute), L4 24GB | Evaluated on BOTH unified pseudobulk `log1p(CP10k)` (`pb19`) AND its exact verified native scale (`mpc36` = mean per-cell `log1p(CP10k_all36k)` with `max(ctrl + delta_p, 0) - ctrl` clipping), plus native Wilcoxon DE-masked `spearman_lfc`, `direction_match`, and `p_de` `binary_auprc` (matching `pie/metrics.py` & `pie/model/losses.py`). |
| **STATE** | `arc-state` (Arc Institute SE-600M + ST), L4 24GB | Evaluated **strictly** on task-eligible known-perturbation transfer subsets (`Track S2` / `Track S4a`) with verified zero pretraining overlap; never scored on out-of-scope unseen-gene CRISPRi targets. |
| **Statistical Baselines** | `B01–B08` (Kaggle CPU, ₹0) | `B01` zero-shift; `B02` clipped external `R0`; `B03` clipped target-context `R5`; `B04` same-perturbation cross-donor mean (**strictly Track S4a ONLY**); `B05` validation-tuned Ridge (`alpha=1.0`); `B07` validation-tuned MLP (`(32,), alpha=1.0`); `B08` target knockdown prior (`R0+KD`, `R5+KD`); plus calibrated shuffled-rank negative control. |

---

## 4. External Cohorts, Provenance Governance & Track Separation

All 3 confirmatory cohorts have verified **zero overlap** with VCC training data, verified accession/DOI provenance (`0/11` macrophage CELLxGENE keyword hits match `GSE327644`; `GSE285092` osteosarcoma embargoed until `2026-12-01` GEO/SRA release despite 2024 PDX cell-line papers), and **verified `0` cross-dataset target-gene overlap across all `249` confirmatory test targets** (`22 + 167 + 60 = 249` unique symbols):

1. **`D03_GSE273677` (EndoC-$\beta$H1 human pancreatic $\beta$-cells, CRISPRi):** `42` development, `10` validation (used to tune `B05`/`B07`, archived in `validation_hyperparam_search_v13.tsv`), `25` quarantined `pilot_eval`, and **`22` untouched `sealed_final_test`** conditions (`19,138` shared KG genes). Because `n=22` is modest, `GSE273677` is analyzed as a dedicated biological-domain cohort with explicit `SE` and `95% CI` reporting rather than claiming high standalone power for tiny effects.
2. **`D02_GSE327644` (Primary human macrophages, single donor RG5581, Ctrl & LPS, CRISPR KO):** `330` development, `59` validation, **`167` untouched `sealed_final_test`** perturbations across `2` paired stimulation states (`334` condition-states). Because `Ctrl` and `LPS` share the same 167 perturbation targets within one donor, confirmatory inference is performed **within each state** AND with **perturbation-cluster-aware resampling** for pooled summaries; cross-donor generalization is **never** claimed from `GSE327644`.
3. **`D01_GSE314342` (Primary human CD4+ T cells, 32-lane 4-donor CRISPRi, `2.45M` QC cells):** `57` targets exposed in v1.1 are strictly quarantined (`0` overlap with `1,361` outcome-blind test targets). Exactly **`60` high-depth outcome-blind test targets** (`>=50` cells in EVERY donor `D1–D4`, `15` per total-cell quartile, `seed=20261203`, selected strictly without outcome access) are frozen in `04_splits/gse314342_v13_frozen_60_blind_targets.tsv`:
   - **Track S4a (Known-Perturbation, Unseen-Donor):** Transfers perturbations observed in 3 training donors to a held-out 4th donor (`B04` same-perturbation baseline IS eligible; evaluated on `validation_benchmark` and dev LODO folds).
   - **Track S4b (Unseen-Perturbation, Unseen-Donor — PRIMARY T-Cell Confirmatory Track):** Evaluates the `60` frozen outcome-blind targets across all 4 held-out donors (`240` donor-target pairs in preferred **Scenario S2**; `B04` is **NOT** eligible because the perturbation is unseen in all 3 training donors).

---

## 5. Explicit Resource Departure & Disciplined Interpretation Rules

- **Explicit Compute Resource Departure:** Original Protocol v1.0 planned ₹0 execution on Kaggle CPU + dual-T4 GPUs. Empirical Stage B testing established that Kaggle T4 (SM 7.5) lacks native hardware BF16, while `google/cellgemma-e4b` experiences hard NaN overflow in FP16 and severe decoding degradation in 4-bit NF4. Confirmatory Stage C therefore uses a **Hybrid Architecture**: Kaggle CPU (`₹0`) for all streaming, QC, statistical baselines, 20-repeat genuinely nested reference curves, and evaluation, paired with paid/credit-funded Modal cloud GPUs (`A100-40GB` BF16 for CellGemma; `L4 24GB` for PIE/STATE).
- **Mandatory Disciplined Interpretation Rules (Enforced Throughout Protocol, SAP, and Manuscript):**
  1. Never quote percentage-ratio attribution claims such as `"~93% of correlation comes from calibration"`; report exact paired differences, `95% CIs`, and note that non-significance (`p > 0.05`) does not prove equivalence.
  2. Describe CellGemma's truncation behavior accurately as **"frequent failure to terminate within the evaluated generation budget under the tested prompt and decoding configurations"** — never as proven universal intrinsic OOD collapse; note `n=3` official controls cannot estimate general in-distribution failure prevalence.
  3. Frame BF16 1-ULP padding rounding strictly as an **unmeasured working hypothesis** for token-level batching divergence.
  4. Restrict batching parity claims strictly to the empirically tested configurations (`bs=4` at `4,096` and `bs=10` at `8,192`) while explicitly reporting observed token-level divergence (`top-50 Jaccard 0.13–0.53`).
  5. Never describe Scenario `S1` (`1` held-out donor per target) as "full four-donor LODO"; reserve "full four-donor LODO" strictly for Scenario `S2`/`S3` (`60 targets × 4 donors = 240 donor-target pairs`).
