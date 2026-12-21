# CellPerturb-Audit — Statistical Analysis Plan (Version 1.2 — Stage B.2 Repaired Draft — NOT LOCKED)

**Status:** **DRAFT — NOT LOCKED** (Pending independent review of the Stage B.2 v1.2 Review Package and explicit investigator Go/No-Go authorization.)

---

## 1. Experimental Units, Expression Scale & Baseline Clipping (`C06`)

- **Primary Expression Scale:** Intersect to canonical HGNC symbols shared with CellGemma's 19,881-gene KG vocabulary (`19,138` in `GSE273677`/`GSE285092`; `17,995` in `GSE314342`/`GSE327644`) -> sum raw UMI counts per `(dataset, library/batch, donor, state, perturbation)` -> CP10K normalization -> natural `log1p`. Cross-lane gene-order alignment is enforced and audited (`NB05c`/`NB05e`).
- **Control Pool Policy (`NB07b`):** Experimental ground truth ($\Delta^{\text{obs}}$) MUST pool **all QC-passing matched NTC control cells** (full NTC pool). CellGemma prompt `Source:` input mode (pseudobulk vs individual real NTC cells) is treated as an explicitly evaluated model-side design factor, separate from ground-truth estimation.
- **Unified Non-Negative Clipped Reference (`C06`):** Because CellGemma's Stage-1 prompt and Stage-2 decoder clip predicted baselines at zero ($B = \max(0, C + \mu_{\text{ref}})$), ALL models and baselines are evaluated against the identical effective clipped baseline shift:
  $$\Delta_{\text{ref,eff}} = \max(0, C + \mu_{\text{ref}}) - C, \qquad r_{\text{obs}} = \Delta_{\text{obs}} - \Delta_{\text{ref,eff}}$$
  In `GSE273677` ($n=25$), clipping affects `591.4` genes/condition (`3.09%`, max shift `0.1006`) under `R0` and `312.6` genes/condition (`1.63%`, max shift `0.0105`) under `R5`.

---

## 2. Repaired Metric Definitions & Production Guarantees (`C03–C05`, `C10`, `M03–M09`)

1. **Strict Undefined-Correlation Handling (`C10`):** Production functions `pearson_nan` and `spearman_nan` return `NaN` whenever either input vector has zero variance (`std <= 1e-12`). Means/SDs use `np.nanmean`/`np.nanstd` and report explicit `n_valid` counts (`B01_zero_shift` reports `NaN`, `n_valid=0`). Zero silent `0.0` imputation is permitted anywhere.
2. **Arm E04A — Unified Matched-Denominator Residual Ranking (`C03`, `C04`, `C05`):**
   - Parsed strictly via `parse_cellgemma_output` (`first_emitted_sign_wins` primary; `exclude_contradictory` sensitivity) preserving exact autoregressive emission order.
   - Evaluated across $K \in \{20, 50, 100, 500\}$ with **identical fixed denominators** across all models:
     - **Signed Precision@K:** $|\text{signed hits in top-}K\text{ pred} \cap \text{top-}K\text{ }|r_{\text{obs}}|| / K$ (always divided by $K$, alongside explicit `output_coverage_at_K = min(len(pred), K) / K`).
     - **Matched-Denominator Directional Accuracy@K:** Fraction of top-$K$ emitted residual genes matching $\operatorname{sign}(r_{\text{obs}})$, ALWAYS paired with a **sign-preserving gene-label permutation null** (500 random gene-label permutations preserving each prediction's exact `(+/-)` sign counts) and reporting `dir_acc_excess_over_null`. Naive 50% chance assumptions are prohibited (true `GSE273677` `R5` null is `~0.450` due to residual sign imbalance).
3. **Arm E04B — Continuous Transcriptomic Reconstruction (`19,138` / `17,995` & harmonized intersections):**
   - **Pearson $\Delta$** (`pearson_all_mean`), **SA01 Excluding Directly Targeted Gene** (`pearson_sa01_excl_target_mean`, `M06`), **Spearman $\rho$**, **Top-500 Response Pearson**, **RMSE**, **Top-100 Response-Gene Recovery AUPRC** (renamed from "DEG AUPRC", `M07`; chance prevalence $= 100 / G$), **Perturbation Discrimination Score (`PDS_L1`)** (exact chance $= 0.500$ for identical predictions), and **Observed-Sign On-Target Knockdown Match** (`target_obs_vs_pred_sign_match_rate`, `M04`: matching `sign(obs_target)` rather than assuming negative).
   - **Mandatory Negative & Trivial Controls (`C07`, `M05`):** Calibrated **shuffled-rank control** (10 random seeds preserving exact `(n_up, n_down)` counts) and **`B08` trivial target-KD prior** (median dev knockdown applied only to the targeted gene).
4. **PIE Scale Verification (`M08`):** `delta_p_pred` (mean change in `log1p(CP10k)`) is compared directly against `obs_delta`; `lfc_pred` (`log2` fold change) is evaluated strictly against experimental `obs_log2FC` on the linear CP10K scale ($\log_2((\text{expm1}(C+\Delta)+\epsilon)/(\text{expm1}(C)+\epsilon))$), never interchanged with natural-log shifts.
5. **Pathway Fidelity (`M03`, H3):** Cross-condition module correlations MUST report **1,000-resample percentile bootstrap 95% CIs**, **two-sided Monte Carlo permutation $p$-values**, **Benjamini–Hochberg FDR $q$-values**, and **50 size-matched random gene-set controls** (mean and 95th percentile).
6. **STATE Descriptive Framing (`M01`, `M02`):** Unsupported targets (`S3`) are tracked separately from failures. Any cohort stratum with $<10$ supported STATE targets (including `GSE273677` pilot `n=3/25`) is reported strictly as descriptive, never inferential.
7. **Nested Reference Variability (`M09`):** `R1–R4` sub-budgets (`5%, 10%, 25%, 50%` of `dev`) are evaluated across **20 random draws** reporting mean, SD, min, and max.

---

## 3. Paired Statistical Inference & Multiplicity Control (`D8`, `C09`)

- **Primary Inference Test:** Paired per-condition differences $d_i = S_{A,i} - S_{B,i}$ evaluated via **5,000-resample paired percentile bootstrap 95% CI** and **Monte Carlo two-sided paired sign-flip permutation test ($B = 5{,}000$)** *(corrected terminology per `D8`)*.
- **Multiplicity Control:** Three primary confirmatory contrasts (`CellGemma_R0 - B02_R0`, `CellGemma_R5 - B03_R5`, `PIE - B02_R0`) controlled at **Bonferroni $\alpha = 0.05 / 3 = 0.0167$** (plus strict sensitivity at $\alpha = 0.01$); pathway families and H4 error predictors controlled at BH-FDR $\alpha_{\text{FDR}} = 0.05$.
- **Cluster & Correlation Structure:**
  - `D02_GSE327644` (`Ctrl` & `LPS` in single donor `RG5581`): states are correlated within the same `167` perturbations; confirmatory tests are conducted **separately within `Ctrl` ($n=167$) and within `LPS` ($n=167$)** plus paired state-difference tests (`LPS - Ctrl`), NEVER pooling `334` condition-states as independent units.
  - `D01_GSE314342` (4 donors `D1–D4`): evaluated via **4-donor Leave-One-Donor-Out (LODO)** reporting per-donor estimates, donor-averaged precision, and donor-cluster bootstrap CIs.

---

## 4. Endpoint-Specific & Dataset-Specific Power / Precision Analysis (`C09`)

Calibrated from empirical paired differences on the repaired Stage B.2 `GSE273677` pilot ($n=25$, iterative $t$-distribution, two-sided **Bonferroni $\alpha = 0.0167$** for 3 primary contrasts, 80% power, $\text{DEFF} \in \{1.0, 1.25, 1.5\}$):

| Endpoint | Paired Contrast | Empirical $\hat{\sigma}_d$ (n=25) | Target Effect $\Delta$ | Req. $N$ ($\alpha=0.05$, DEFF=1.0) | Req. $N$ (**Bonf. 0.0167**, DEFF=1.0) | Req. $N$ (**Bonf. 0.0167**, DEFF=1.25) | Req. $N$ (**Bonf. 0.0167**, DEFF=1.50) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Arm E04B Pearson $\Delta$** | `CellGemma_R0 − B02_R0` | `0.0559` | `0.03` | 30 | **40** | **50** | **60** |
| **Arm E04B Pearson $\Delta$** | `CellGemma_R0 − B02_R0` | `0.0559` | `0.02` | 64 | **85** | **107** | **128** |
| **Arm E04B Pearson $\Delta$** | `B05_Ridge − B03_R5` | `0.0663` | `0.03` | 41 | **54** | **68** | **81** |
| **Arm E04B Pearson $\Delta$** | `CellGemma_R5 − B03_R5` | `0.1225` | `0.05` | 50 | **66** | **83** | **99** |
| **Arm E04B Pearson $\Delta$** | `CellGemma_R5 − B03_R5` | `0.1225` | `0.03` | 133 | **178** | **223** | **267** |
| **Arm E04B Pearson $\Delta$** | `PIE_delta_p − B02_R0` | `0.1259` | `0.05` | 52 | **70** | **88** | **105** |
| **Arm E04B Pearson $\Delta$** | `PIE_delta_p − B02_R0` | `0.1259` | `0.03` | 140 | **188** | **235** | **282** |
| **Arm E04A SignedPrec@50** | `CellGemma_R5 − B05_Ridge` | `0.0992` | `0.05` | 33 | **44** | **55** | **66** |
| **Arm E04A SignedPrec@50** | `CellGemma_R5 − B05_Ridge` | `0.0992` | `0.03` | 88 | **118** | **148** | **177** |
| **Arm E04A DirAcc@50** | `CellGemma_R5 − B05_Ridge` | `0.2057` | `0.10` | 36 | **47** | **59** | **71** |
| **Arm E04A DirAcc@50** | `CellGemma_R5 − B05_Ridge` | `0.2057` | `0.05` | 135 | **180** | **225** | **270** |

### Dataset-Specific Confirmatory Power & Precision Assessment

| Cohort | Independent Untouched Test Perturbations | Independent Cohort Power Verdict (Bonferroni $\alpha = 0.0167$, 80% power) |
|---|---:|---|
| **`D03_GSE273677`** (EndoC-βH1) | **`22`** | **Underpowered standalone** for small effects ($\Delta r = 0.03$); provides high-precision **paired effect estimates** (`±0.023` SE on `R0`, `±0.051` SE on `R5`) and detects large effects ($\Delta r \ge 0.08$, e.g. observed `-0.235` `R5` gap). |
| **`D02_GSE327644`** (Macrophages, `Ctrl` & `LPS`) | **`167`** per state (correlated across `Ctrl`/`LPS`) | **Standalone powered** within each state for `CellGemma_R0` ($\Delta r \ge 0.02$), `B05_Ridge` ($\Delta r \ge 0.02$), `Arm E04A SP@50` ($\Delta \ge 0.03$), `Arm E04A Dir@50` ($\Delta \ge 0.055$), and `CellGemma_R5` / `PIE` ($\Delta r \ge 0.033$). |
| **`D01_GSE314342`** (Primary CD4+ T cells, 4-donor LODO) | **`1,361`** available (`303` with ≥50 cells in all 4 donors; **`60`** pre-specified for GPU Stage C) | At **`N = 60`** outcome-blind targets (balanced across `D1–D4`, or `60 × 4 = 240` donor-target LODO pairs): standalone powered for `CellGemma_R0` ($\Delta r \ge 0.03$), `E04A SP@50` ($\Delta \ge 0.05$), and `E04A Dir@50` ($\Delta \ge 0.10$); full 4-donor LODO characterizes donor-level heterogeneity directly. |
| **Pooled Unique Independent Perturbations** (`22 + 167 + 60`) | **`249`** unique perturbations (counting `GSE327644` once per state!) | Powered ($\ge 80\%$, Bonferroni $\alpha = 0.0167$, $\text{DEFF}=1.25$) for **$\Delta r = 0.03$ across EVERY Arm E04B contrast** (including high-variance `CellGemma_R5` and `PIE`) and **$\Delta = 0.03$ (`SP@50`) / $\Delta = 0.05$ (`Dir@50`) on Arm E04A**! |

---

## 5. Revised Stage C Computational Budget (Measured `8,192`-Token Native BF16 Telemetry)

Stage B v1.1 underestimated Stage C cost (`~7.3 GPU-hr`, `~$14–$17`) because it extrapolated from `4,096` tokens (`32.1s/pred` at `bs=10`) across `~650` prompts. Actual Stage B.2 Modal A100-40GB telemetry at Google's recommended **`max_new_tokens=8192`** (`bs=5`, `17.6–18.2 GB` VRAM) measured **`138.04s/pred`** (pseudobulk) and **`136.15s/pred`** (real single cells) — **`4.3×` slower per prompt**. Full programmatic calculation (`09_analysis/stage_b2_eval/stage_c_revised_budget_v12.json`, including model loading, PIE & STATE L4 hours, and **15% contingency**):

| Stage C Execution Scenario | Total CellGemma Prompts | Breakdown (`GSE273677` / `GSE327644` / `GSE314342` / `R1–R4` / `5-Cell`) | CellGemma A100-40GB hrs (+15%) | PIE & STATE L4 hrs (+15%) | Est. Modal USD (+15%) | Kaggle CPU |
|---|---:|---|---:|---:|---:|---:|
| **`S1`: Lean Confirmatory (`8,192`, `bs=5`)** | **`1,032`** | `44` / `668` (`167×2×2`) / `120` (`60` balanced 4-donor) / `200` / `0` | **`45.6 h`** | `2.9 h` | **`$98.19`** | ₹0 |
| **`S2`: Full 4-Donor LODO (`8,192`, `bs=5`)** | **`1,592`** | `44` / `668` / `480` (`60×4×2`) / `400` / `0` | **`70.4 h`** | `2.9 h` | **`$150.22`** | ₹0 |
| **`S3`: Full LODO + `K=5` Single-Cell Sensitivity (`8,192`)** | **`2,212`** | `44` / `668` / `480` / `400` / `620` (`62×5×2`) | **`97.8 h`** | `2.9 h` | **`$207.80`** | ₹0 |
| **`S4`: Reference Comparison ONLY (`4,096`, `bs=10`, `32.1s/pred`)** | `1,592` | Same `S2` prompt matrix if capped at `4,096` *(requires explicit investigator authorization)* | `19.7 h` | `2.9 h` | `$43.69` | ₹0 |

*Note:* Because `bs=5` at `8,192` used only `17.6–18.2 GB` of `39.52 GB` VRAM on `A100-40GB`, `bs=10` at `8,192` is expected to fit within `~26–30 GB` VRAM and could cut `S1–S3` A100 hours roughly in half (`~$55–$85` for `S1–S2`), pending a 1-batch VRAM check if Stage C is authorized.
