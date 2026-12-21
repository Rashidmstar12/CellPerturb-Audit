# CellPerturb-Audit — Statistical Analysis Plan (Version 1.1 — Stage B Pilot-Calibrated Draft — NOT LOCKED)

**Status:** **DRAFT — NOT LOCKED** (Pending Go/No-Go sign-off following Stage B multi-model pilot)

---

## 1. Experimental Units, Expression Scale & Multi-Metric Control-Cell Convergence

- **Primary Expression Scale:** Intersect to canonical HGNC protein-coding gene symbols shared with CellGemma's 19,881-gene KG vocabulary -> sum raw UMI counts per `(dataset, library/batch, donor, state, perturbation)` -> CP10K library-size normalization -> natural `log1p`. Cross-lane gene-order verification and HGNC symbol alignment are mandatory (`NB05c` detected identical 18,130 Flex genes reordered between `GSE314342` `R1` and `R2` runs).
- **Control Pool Policy (Corrected per Problem 8, `NB07b`):** Multi-metric 20-repeat subsampling proved that while all-gene pseudobulk correlation exceeds `0.992` at $n_{\text{ctrl}} = 32$, downstream decision-critical quantities fail to converge at $n_{\text{ctrl}} = 32$:
  - `GWAS` low-expression gene Pearson: `0.901` (at 32) -> `0.990` (at 256)
  - CellGemma Top-1000 `Source:` gene-rank Jaccard: `0.861` (Kendall $\tau = 0.824$) at 32 -> `0.955` ($\tau = 0.945$) at 256
  - Observed residual top-50 gene overlap: **`0.336` (GWAS) / `0.350` (RQC)** at 32 -> `0.776` at 256
  - Biological pathway score Pearson: **`0.488` (GWAS)** at 32 -> `0.766` at 128 -> `0.884` at 256
  - **Locked Policy:** Experimental ground truth and CellGemma `Source:` baseline vectors MUST pool **all QC-passing matched NTC control cells** (pseudobulk). Repeated CellGemma generation passes (stochastic decoding variance) will be analyzed separately from control-cell pooling variance in `SA05`.

---

## 2. Exact Metric Definitions & Baseline Specification (Corrected per Problem 10)

All metrics are evaluated on identical gene universes per comparison track:
- **Pearson $\Delta$ (`pearson_all_mean`)** & **Top-500 DEG Pearson (`pearson_top500_mean`)**: Condition-level Pearson correlation between $\Delta^{\text{pred}}$ and $\Delta^{\text{obs}}$ across all shared genes and across the top-500 observed $|\Delta^{\text{obs}}|$ genes. Constant vectors report `0.0` / `NaN` without imputation in paired correlation differences.
- **Top-100 DEG AUPRC (`deg_auprc_top100_mean`)**: Binary label $= 1$ for the top-100 genes ranked by $|\Delta^{\text{obs}}|$ per condition (exact chance prevalence $= 100 / 19{,}138 = 0.00523$ on `GSE273677`; $100 / 18{,}172 = 0.00550$ on PIE harmonized set); prediction score $= |\Delta^{\text{pred}}|$ (plus direct `p_de` score reported separately for PIE).
- **Perturbation Discrimination Score (`PDS_L1`)**: For condition $i$, the fraction of $N-1$ other observed conditions $j \neq i$ with strictly larger $L_1$ distance to $\Delta_i^{\text{pred}}$ than $\Delta_i^{\text{obs}}$, assigning $0.5$ credit for exact ties. Constant/identical predictions across all conditions yield **exact chance = 0.500**.
- **Biological Pathway Fidelity (H3)**: Signed module activity shifts $P_{i,m} = \text{mean}_{g \in m}(\Delta_{i,g})$ across MSigDB Hallmark (confirmatory) and curated domain modules (`BETA_CELL_INSULIN`, `RIBOSOME_RQC_TRANSLATION`, `ER_STRESS_UPR`, `OXPHOS_MITO`, `GLYCOLYSIS_METAB`, `MYC_CELL_CYCLE`, `IFN_INFLAMMATORY`, `APOPTOSIS_P53` in pilot), quantified via per-condition pathway Pearson $r$, pathway directional accuracy, and cross-condition per-module Pearson $r$.
- **Arm E04A Residual Ranking**: `Signed Precision@20/50/100` (fraction of top-$K$ predicted residual genes that fall in top-$K$ observed $|\text{residual}|$ with matching sign), unsigned top-50 overlap, and directional accuracy across all predicted residual genes (chance $= 0.500$).
- **Statistical Baselines `B05` (Ridge) & `B07` (Residual MLP)**: Strictly fit on `development` residuals ($r_{\text{dev}} = \Delta_{\text{dev}} - \Delta_{R5}$) using **7 strictly pre-perturbation features** (target NTC control expression, 4 external Replogle/Nadig decoder means of target gene, 2 assay library indicators — zero post-perturbation outcomes), with hyperparameters tuned exclusively on the held-out `validation` split (`n=10`: `Ridge alpha=1.0`; `MLP hidden=(32,), alpha=1.0`).

---

## 3. Paired Statistical Inference & Multiple Testing

- **Primary Paired Comparisons:** Every model pair $(A, B)$ is compared using paired per-condition differences $d_i = S_{A,i} - S_{B,i}$ across identical conditions, reporting mean difference $\hat{\mu}_d$, empirical paired standard deviation $\hat{\sigma}_d$, **5,000-resample paired percentile bootstrap 95% CI**, and **exact two-sided paired sign-flip permutation $p$-value** ($B = 5{,}000$).
- **Multi-Donor / Clustered Cohorts (`GSE314342`):** Donor-cluster bootstrap and study-specific estimates reported alongside pooled summaries.
- **Multiple Testing:** Benjamini–Hochberg FDR ($\alpha_{\text{FDR}} = 0.05$) within pathway families and H4 failure-atlas predictor sets; confirmatory primary H1/H2 contrasts additionally audited at Bonferroni $\alpha = 0.01$.

---

## 4. Corrected Paired-Difference Statistical Power Analysis (Problem 4)

The preliminary v1.0 power claim based on marginal `R0` SD ($\hat{\sigma}_{R0} = 0.0876$) is **formally withdrawn**. Power is now calibrated strictly from **empirical paired differences** $d_i = r_{A,i} - r_{B,i}$ measured on the $n = 25$ `GSE273677` Stage B multi-model pilot, incorporating iterative $t$-distribution critical values and cluster design effects $\text{DEFF} \in \{1.0, 1.25, 1.5\}$:

| Primary Paired Contrast | Empirical Paired $\hat{\sigma}_d$ (n=25) | Min Effect $\Delta r$ | Required $N$ ($\alpha=0.05$, 80% pwr, DEFF=1.0) | Required $N$ (DEFF=1.25) | Required $N$ (DEFF=1.50) | Required $N$ ($\alpha=0.01$, 80% pwr, DEFF=1.25) |
|---|---:|---:|---:|---:|---:|---:|
| **`CellGemma_R0_k562 − B02_R0` (H1 Track A)** | `0.0554` | `0.03` | **29** | **37** | **44** | 53 |
| **`CellGemma_R0_k562 − B02_R0` (H1 Track A)** | `0.0554` | `0.02` | **63** | **79** | **95** | 115 |
| **`B05_ridge − B03_R5` (Linear Residual Gain)** | `0.0663` | `0.03` | **41** | **52** | **62** | 74 |
| **`B05_ridge − B03_R5` (Linear Residual Gain)** | `0.0663` | `0.02` | **89** | **112** | **134** | 164 |
| **`CellGemma_R5_k562 − B03_R5` (H1 Track B)** | `0.1225` | `0.05` | **50** | **63** | **75** | 90 |
| **`CellGemma_R5_k562 − B03_R5` (H1 Track B)** | `0.1225` | `0.03` | **133** | **167** | **200** | 243 |
| **`CellGemma_R5_k562 − B03_R5` (H1 Track B)** | `0.1225` | `0.02` | **297** | **372** | **446** | 544 |
| **`PIE_delta_p − B02_R0` (H1 Track A)** | `0.1256` | `0.05` | **52** | **65** | **78** | 94 |
| **`PIE_delta_p − B02_R0` (H1 Track A)** | `0.1256` | `0.03` | **140** | **175** | **210** | 256 |

### Stage C Sample Size Adequacy Assessment
- **Available Untouched Confirmatory `sealed_final_test` Conditions (Current Stage B Splits):**
  - `D03_GSE273677` (EndoC-βH1): **`22`** sealed test conditions (after permanently quarantining 25 pilot conditions)
  - `D02_GSE327644` (Primary Macrophages, Ctrl + LPS): **`167`** sealed test perturbations × 2 states (`Ctrl`, `LPS`)
  - `D01_GSE314342` (Primary CD4+ T cells, 4 donors, unseen donor `D4`): **`19`** sealed test perturbations in the 16-lane pilot stream (expandable to **`60–100+`** by streaming 8–12 lanes/donor from the 284 available `.h5` files in Stage C!)
  - **Combined Untouched Sealed Test Pool:** **`208`** unique perturbation conditions right now (**`250–290+`** if `GSE314342` is expanded to 8 lanes/donor).
- **Power Conclusion:**
  - At **$N = 208$** combined sealed test conditions, the confirmatory study achieves **$>80\%$ power even at $\text{DEFF}=1.50$ for $\Delta r = 0.03$ across EVERY primary contrast** (`CellGemma_R0`, `CellGemma_R5`, `PIE`, and `Ridge`), and **$>90\%$ power for $\Delta r = 0.02$ on Track A `CellGemma_R0` ($\hat{\sigma}_d = 0.0554$)**!
  - Detecting a tiny $\Delta r = 0.02$ on high-variance Track B `CellGemma_R5` or `PIE` ($\hat{\sigma}_d \approx 0.125$) at $\text{DEFF}=1.25$ would require $N \approx 372\text{–}390$, so Stage C should pre-specify **$\Delta r = 0.03$ as the primary minimally important effect size** (and expand `GSE314342` to 8 lanes/donor to provide $\ge 60$ untouched S4 unseen-donor test perturbations!).

---

## 5. Measured Stage C Computational Budget (Empirical Telemetry)

| Workload | Verified Hardware | Measured Speed | Peak VRAM / RAM | Est. Time for Stage C Core (208 sealed test × {R0, R5} + R1–R4 subset) | Estimated Cost |
|---|---|---|---|---|---|
| **CellGemma (Native BF16)** | Modal `A100-40GB` (`batch_size=10`) | **`32.1s / pred`** (`~112 pred/hr`) | `22.35 GB` VRAM | ~650 prompts (`208 × {R0,R5}` + `GSE327644` LPS + `R1–R4` stress curve) = **`~5.8 A100-hrs`** | `~$12–$15` on Modal |
| **CellGemma (CPU BF16 Ref)** | Kaggle CPU | `0.049 tok/s` (`~23 hrs/pred`) | `3.37 GB` RAM | Technical verification only (infeasible for bulk inference) | ₹0 |
| **PIE (`PIE_replogle_xdataset`)** | Modal `L4 24GB` | **`~8.4s / pred`** (`209s` / 25, cached evidence) | `<16 GB` VRAM | ~400 queries across 3 cohorts = **`~0.9 L4-hrs`** | `~$0.75` on Modal |
| **STATE (`SE-600M` + `ST-SE`/`ST-HVG`)** | Modal `L4 24GB` | `SE-600M`: `~9.4 min` / 512 NTC cells; `ST-tx`: `~20s` / cohort | `<18 GB` VRAM | 3 cohorts (S2 supported subsets only: ~100–120 total perturbations) = **`~0.6 L4-hrs`** | `~$0.50` on Modal |
| **Streaming QC, Baselines & Eval** | Kaggle CPU | `10–25 min / cohort` | `<12 GB` RAM | All Stage C CPU preprocessing, bootstraps & plotting | ₹0 |
| **TOTAL STAGE C CORE BUDGET** | **Kaggle CPU + Modal GPU** | — | — | **~7.3 Modal GPU-hours** (+ free Kaggle CPU) | **~$14–$17 total** |
