# CellPerturb-Audit — Statistical Analysis Plan v1.4 (Stage C Confirmatory Registration)

> **REGISTRATION STATUS: LOCKED & REGISTERED (`2026-12-03T20:13:17.829700+00:00`)** — Stage C.1 dev-only smoke tests passed on genuine `NVIDIA A100-SXM4-40GB` (`39.52 GiB`) and `NVIDIA L4` (`22.08 GiB`). Zero Stage C.2 sealed test outcomes accessed prior to lock.

---

## 1. Strict Separation of Primary vs Secondary Confirmatory Testing Families (C22)

To eliminate ambiguity in multiplicity control, **Layer 2 Primary Ranking Hypotheses** are tested in a dedicated primary confirmatory family strictly separate from **Layer 4 Secondary Continuous/PIE Hypotheses**. Within each dataset family, Benjamini–Hochberg FDR (`q < 0.05`) is applied across the pre-specified contrasts of that family.

### A. PRIMARY Confirmatory Family — Layer 2 Decoder-Independent `Signed Precision@50` (Arm E04A)

| Dataset Family (Modality Arm) | Independent Cluster Unit ($C$) | Observations ($N$) | Primary Contrasts ($H_0: \Delta\text{SP}@50 = 0$, two-sided) | Primary Estimand & Resampling |
|---|---|---:|---|---|
| **P1: `D03_GSE273677`** (In-Modality CRISPRi, EndoC-$\beta$H1) | Perturbation (`C = 22`) | `22` | 1. `CellGemma(R5) − B05_Ridge(R5)`<br>2. `CellGemma(R5) − PureRankNull_1000(R5)` (C17) | Unclustered exact paired cluster bootstrap & sign-flip perm (`B=5,000`) |
| **P2: `D01_GSE314342`** (In-Modality CRISPRi, Track S4b, 4-Donor LODO) | Perturbation Target (`C = 60`) | `240` (`4` donors/target) | 1. `CellGemma(R5_3donor) − B05_Ridge(R5_3donor)`<br>2. `CellGemma(R5_3donor) − PureRankNull_1000(R5_3donor)` (C17) | **Target-clustered (`C=60`)** bootstrap & cluster sign-flip perm (`B=5,000`); reports BOTH `cluster_equal_weighted` (primary) and `observation_weighted` (sensitivity) |
| **P3: `D02_GSE327644`** (Cross-Modality CRISPR KO Stress Arm — **Analyzed Separately!**) | Perturbation Target (`C = 167`) | `167` Ctrl, `167` LPS (`334` pooled) | **Within `Ctrl` (`C=167`) & Within `LPS` (`C=167`):**<br>1. `CellGemma(R5) − B05_Ridge(R5)`<br>2. `CellGemma(R5) − PureRankNull_1000(R5)` (C17)<br>+ Pooled target-clustered (`C=167`) summary | Within-state paired & pooled target-clustered (`C=167`, `B=5,000`) |

### B. SECONDARY Confirmatory Family — Layer 4 Continuous Expression, PIE Native-Scale & Pathways

Evaluated strictly separately from Primary Family A (BH-FDR `q < 0.05` within each dataset's secondary family):
1. **PIE Native-Scale Continuous Accuracy (C20):** `PIE_delta_p(clipped on mpc) − B02_R0_pie_native_mpc(clipped on mpc)` evaluated BOTH across all harmonized genes AND strictly on the Replogle/Nadig-measured shared gene subset (eliminating zero-padding bias).
2. **PIE DE-Gene Identification vs Conditional Effect Recovery (Sec 6):**
   - Prospective DE identification: `PIE p_de AUPRC` and `PIE |delta_p| AUPRC` directly compared against **actual observed DE prevalence** AND `B02_native_mpc |delta|`, `B03_R5_mpc |delta|`, and `B05_Ridge_mpc |delta|` AUPRCs.
   - Conditional recovery on experimentally observed Wilcoxon DE genes (`FDR < 0.05`): `spearman_lfc_on_true_de` and `direction_match_on_true_de` — explicitly labeled as **conditional post-selection metrics reproducing PIE's native evaluation (`pie/metrics.py`), NOT prospective gene identification or biological replicate-level DE evidence** (C22).
3. **CellGemma Official Truncation-Aware Decoder & Track B Calibration:** `CellGemma_R5_k562_official − B03_R5`, `CellGemma_R0_k562_official − B02_R0`, and `CellGemma_R5_devcal − Calibrated_Shuffled_Control` (magnitude-calibrated shuffled control retained strictly here in Layer 4, C17).
4. **STATE Strictly Task-Eligible Subsets:** Descriptive and paired evaluation against `B02`/`B03` strictly on overlapping Replogle-vocabulary targets (`Track S2` / `Track S4a`), reporting exact supported vs unsupported counts.
5. **Pathway Fidelity:** Versioned **MSigDB Hallmark `v2024.1.Hs`** (`50` pathways, $\ge 15$ genes) + `8` domain modules vs `50` size-, expression-abundance-, and detection-frequency-matched random gene-set controls (BH-FDR `q < 0.05`).

---

## 2. Exact Statistical Procedures (`stage_c_stats.py`, C17 & C22)

1. **C17 Pure Decoder-Independent Ranking Null (`evaluate_e04a_pure_rank_null`):**
   - Preserves each prediction's exact valid top-$K$ sign sequence (`n_pos`, `n_neg`) and exact output coverage (`m / K`).
   - Simulates `1,000` fixed random gene-label assignments **WITHOUT replacement** from the eligible gene universe (`G`) via exact multivariate hypergeometric sampling (mathematically identical to Fisher–Yates without-replacement gene draws).
   - Computes per-condition exact null `SP@K`, `CondDir@K`, and `CovAdjDir@K` and paired differences against observed scores (`K = 20, 50, 100, 500`).
2. **C22 Unequal Cluster Sizes & Sign-Flip Symmetry Assumption (`paired_cluster_inference_v14`):**
   - **Cluster-equal-weighted estimand (primary):** $\hat{\theta}_{\text{cl}} = \frac{1}{C} \sum_{c=1}^C \bar{d}_c$, exact $\text{SE}_{\text{cl}} = \text{SD}(\bar{d}_c)/\sqrt{C}$.
   - **Observation-weighted estimand (sensitivity):** $\hat{\theta}_{\text{obs}} = \frac{\sum_c S_c}{\sum_c n_c}$, exact linearized ratio-estimator cluster SE:
     $$\text{SE}_{\text{obs}} = \frac{\sqrt{\frac{C}{C-1} \sum_{c=1}^C (S_c - \hat{\theta}_{\text{obs}} n_c)^2}}{\sum_{c=1}^C n_c}$$
   - When all clusters have equal valid counts ($n_c \equiv n_0$), both estimands and SEs agree identically.
   - **Cluster Bootstrap (`B = 5,000`):** Resamples entire clusters with replacement and evaluates the matching estimand on every draw (`95% percentile CI`, primary uncertainty summary).
   - **Cluster Sign-Flip Permutation (`B = 5,000`):** Assigns one shared $\pm 1$ flip per cluster; **explicitly assumes exchangeability / symmetry of cluster-level paired differences around zero under $H_0$**.
3. **Multiplicity-Adjusted Conditional Planning MDEs (Not Unconditional Power Claims, C22):**
   - Accounting for Bonferroni/BH effective $\alpha_{\text{eff}} = 0.025$ (2 primary contrasts per dataset family; $z_{1-\alpha_{\text{eff}}/2} = 2.241$, $z_{0.80} = 0.842$, multiplier $3.083$):
     - `D03_GSE273677` (`C=22`, pilot $\sigma_d = 0.099$): $\text{SE} = 0.0211$, multiplicity-adjusted 80% conditional MDE $\approx 0.068$ (bootstrap CIs are primary over simplified analytical MDEs).
     - `D01_GSE314342` (`C=60`, planning $\sigma_d \in [0.07, 0.10]$): $\text{SE} \in [0.0090, 0.0129]$, multiplicity-adjusted conditional MDE $\approx 0.028\text{–}0.040$.
     - `D02_GSE327644` (`C=167`, planning $\sigma_d \in [0.07, 0.10]$): $\text{SE} \in [0.0054, 0.0077]$, multiplicity-adjusted conditional MDE $\approx 0.017\text{–}0.024$.

---

## 3. Operational Integrity, Failure Reporting & Budget Safeguards

- Every failed, truncated, empty, contradictory, or unsupported prediction is recorded and reported transparently in the locked results table (zero silent drops, zero selective re-runs).
- Strict `NaN` correlation handling (`pearson_nan`, `spearman_nan` return `NaN` on constant/zero-variance vectors; `n_valid` always reported).
- Modal Stage C.2 execution runs with automated per-batch SHA256 checkpointing and an automated **`\$95.00` hard spend circuit-breaker** strictly below the **`\$100.00`** S2 ceiling.
