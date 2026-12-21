# CellPerturb-Audit — Statistical Analysis Plan v1.3 (DRAFT — NOT LOCKED)

> **LOCK STATUS: DRAFT — NOT LOCKED.** No Stage C confirmatory test data (`GSE273677 sealed_final_test`, `GSE327644 sealed_final_test`, `CUSTODIAN_ONLY_gse314342_v12_blind_test_gt.npz`) has been accessed or analyzed.

---

## 1. Confirmatory Hypothesis Family & Multiplicity Control

All confirmatory tests are pre-specified per dataset and biological state, avoiding any pseudo-replication across correlated states or donor folds. Within each dataset family, Benjamini–Hochberg FDR (`q < 0.05`) is applied across the pre-specified confirmatory contrasts below:

| Dataset Family | Independent Sampling Unit (Cluster) | Primary Confirmatory Endpoint (Layer 2) | Primary Pre-Specified Contrasts ($H_0: \Delta = 0$) | Secondary Endpoints (Layer 4 & Layer 3) |
|---|---|---|---|---|
| **Family 1: `D03_GSE273677`** (EndoC-$\beta$H1, `n=22` sealed test) | Perturbation condition (`22` unique targets) | Decoder-independent `Signed Precision@50` (Arm E04A) | 1. `CellGemma(R5) − B05_Ridge(R5)`<br>2. `CellGemma(R5) − ShuffledRank(R5)`<br>3. `PIE(mpc36) − B02_R0(mpc36)` (secondary Layer 4) | Continuous Pearson $\Delta$ (official truncation-aware `k562`, Track B dev-calibrated, matched-cell ref), PIE DE-masked `spearman_lfc` & `p_de AUPRC`, MSigDB Hallmark `v2024.1.Hs` + abundance/detection-matched random controls |
| **Family 2: `D02_GSE327644`** (Primary Macrophages, `n=167` sealed test × 2 states) | Perturbation target (`167` unique target clusters; `Ctrl` & `LPS` analyzed **separately within state**, and via **target-cluster resampling** when pooled!) | Decoder-independent `Signed Precision@50` within `Ctrl` (`n=167`) and within `LPS` (`n=167`) | Within `Ctrl` and within `LPS`:<br>1. `CellGemma(R5) − B05_Ridge(R5)`<br>2. `CellGemma(R5) − ShuffledRank(R5)`<br>3. `PIE(mpc36) − B02_R0(mpc36)` (Layer 4) | Pooled target-clustered (`167` clusters, `334` obs) difference; state-shift contrast (`LPS − Ctrl`); Layer 3 EOS/contradiction/vocab-violation rates; MSigDB Hallmark + matched controls |
| **Family 3: `D01_GSE314342`** (Primary CD4+ T cells, **Track S4b**, `n=60` frozen blind targets × `4` donors = `240` pairs in S2) | Perturbation target (`60` clusters across 4 held-out donors; **target-cluster resampling** prevents 4× pseudo-replication!) | Decoder-independent `Signed Precision@50` (Track S4b, `B04` excluded) | Target-clustered across `60` clusters (`240` pairs):<br>1. `CellGemma(R5_3donor) − B05_Ridge(R5_3donor)`<br>2. `CellGemma(R5_3donor) − ShuffledRank`<br>3. `PIE(mpc36) − B02_R0(mpc36)` (Layer 4) | Per-donor fold summaries (`D1–D4`); **separate Track S4a** (known-perturbation unseen-donor, `B04` & `STATE` eligible) on validation/dev folds; Layer 3 & Hallmark pathway fidelity |

---

## 2. Inference Procedures & Cluster-Aware Resampling (`evaluate_stage_b3.py`)

1. **Cluster-Aware Paired Bootstrap & Sign-Flip Permutation (`B = 5,000`):**
   - Implemented in `paired_cluster_bootstrap_and_perm(vals_a, vals_b, cluster_ids, n_resamples=5000, seed=20261203)`.
   - When `cluster_ids` groups correlated replicates (macrophage `Ctrl`/`LPS` pairs sharing a target, or T-cell 4-donor folds sharing a target), bootstrap draws entire clusters with replacement ($n_{\text{cl}}$ clusters) and sign-flip permutation assigns one shared $\pm 1$ flip per cluster (two-sided $p = (\sum |\bar{d}^*_b| \ge |\bar{d}_{\text{obs}}| + 1)/(B + 1)$).
   - For unclustered single-state cohorts (`GSE273677` $n=22$, within-state `GSE327644` $n=167$), each target is a singleton cluster.
   - Standard error (`SE = SD_cluster / sqrt(n_clusters)`) and approximate $t_{0.975, n_{\text{cl}}-1} \times \text{SE}$ `95% CI half-width` are reported separately and never conflated.
2. **Strict `NaN` Correlation Policy (C10):** `pearson_nan` and `spearman_nan` return `NaN` (never `0.0`) whenever either input vector has near-zero variance (`SD <= 1e-12`); `n_valid` is always reported alongside every mean.
3. **Effective Non-Negative Reference Clipping (C06):** All reference baselines are evaluated via $\Delta_{\text{ref,eff}} = \max(0, C + \mu_{\text{ref}}) - C$ using the **exact same control vector $C$** supplied to the corresponding model (`pilot_ctrl` for pooled prompts, individual `cell_k` vectors for single-cell and 5-cell aggregated prompts — C12 & C13).

---

## 3. Arm E04A Residual Ranking Metrics (Layer 2 Primary, Sec 5.2)

For every $K \in \{20, 50, 100, 500\}$, **three distinct quantities** are reported separately alongside sign-preserving gene-label permutation nulls (`500` draws preserving exact $(n_+, n_-)$ counts):
1. **Signed Precision@K (`PRIMARY` at $K=50$):** $\text{SP}@K = \frac{\text{exact signed hits in top-}K\text{ observed } |r|}{K}$ (fixed denominator $K$, so incomplete outputs cannot inflate precision).
2. **Conditional Directional Accuracy:** $\text{CondDir}@K = \frac{\text{sign matches among emitted top-}K}{n_{\text{emitted}}}$ (`NaN` if $n_{\text{emitted}} = 0$).
3. **Coverage-Adjusted Directional Accuracy:** $\text{CovAdjDir}@K = \frac{\text{sign matches among emitted top-}K}{K}$ (`0.0` if $n_{\text{emitted}} = 0$).
4. **Output Coverage:** $\text{Cov}@K = n_{\text{emitted}} / K$.

---

## 4. Model-Specific Fidelity & Expression-Scale Rules

- **CellGemma Official Truncation-Aware Decoder (C11/C12):** Feature construction matches Google's `engine.py` lines 761–772 bit-for-bit: when `is_truncated=True`, `eff_up = max(len(up_in_dataset), 550)` and `eff_dn = max(len(down_in_dataset), 550)`; when `is_truncated=False`, `eff = actual length`. Always uses exact per-record `is_truncated` and exact per-prediction control vector (verified bit-exact against bundled `engine.py`, `atol=1e-7`).
- **CellGemma Vocabulary Audit (B5):** Out-of-dataset signed tokens are split explicitly into **valid CellGemma KG genes missing from the external dataset** (`in_model_vocab_not_in_eval_dataset`, checked against the `19,881`-gene KG list) vs **true model-vocabulary violations** (`true_model_vocab_violations`).
- **PIE Dual-Scale & Native DE-Masked Evaluation (C14):**
  - Source audit of pinned `arc-pie==1.0.1` confirmed `delta_p_pred` targets mean per-cell `log1p(CP10k_all36k)` (`mpc36`, 121 bins over `[-0.5924, +0.5924]`), whereas `lfc_pred` is trained with Huber loss masked **strictly to Wilcoxon `DE (FDR < 0.05) & fc > 0` genes** (zero gradient on non-DE/unexpressed genes).
  - Consequently, PIE is evaluated on **BOTH** `pb19` (unified pseudobulk) and exact native `mpc36` (with `max(ctrl_mpc36 + delta_p, 0) - ctrl_mpc36` clipping matching `pie/metrics.py`), AND `lfc_pred` / `p_de` are evaluated strictly on native Wilcoxon true DE genes (`spearman_lfc_on_true_de`, `direction_match_on_true_de`, `binary_auprc_p_de`), with full-transcriptome `lfc_pred` sensitivity audited across pseudocounts $\epsilon \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$.
- **Pathway Fidelity & Matched Random Controls (Sec 7):** Evaluated on official versioned **MSigDB Hallmark `v2024.1.Hs`** (`50` gene sets, $\ge 15$ expressed genes) plus curated domain modules (`8` modules, $\ge 10$ genes), with bootstrap `95% CI`, Monte Carlo permutation $p$, BH-FDR $q$, and **50 size-, expression-abundance-, and detection-frequency-matched random gene-set controls** (stratified on a $5 \times 5$ joint expression $\times$ detection-frequency grid).

---

## 5. Nested Reference Curves & Conditional Planning Precision Scenarios

- **Reference Curves (Sec 5.4):**
  - **CPU Statistical Baselines (`₹0`):** `20` strictly nested permutation draws across `R1 (5%) ⊂ R2 (10%) ⊂ R3 (25%) ⊂ R4 (50%) ⊂ R5 (100%)` (verified strict subset nesting per replicate).
  - **GPU Foundation-Model Stress Curve:** `1` pre-specified nested draw across `R1–R4` on a bounded subset (`100` conditions = `400` prompts in Scenario `S2`; `50` conditions = `200` prompts in `S1`) to control GPU cost.
- **Conditional Planning Precision Scenarios (NOT Unconditional Power Claims):**
  Using empirical pilot paired SDs strictly as conditional planning inputs (recognizing true confirmatory SDs may differ across tissues and models):

| Cohort | Independent Clusters ($n_{\text{cl}}$) | Planning Input Paired SD ($\sigma_d$, Pilot Reference) | Exact SE ($\sigma_d / \sqrt{n_{\text{cl}}}$) | Approx. 95% CI Half-Width ($t_{0.975, n_{\text{cl}}-1} \cdot \text{SE}$) | Conditional MDE at 80% Power ($\alpha=0.05$ two-sided) |
|---|---|---|---|---|---|
| `D03_GSE273677` (`SP@50`, Layer 2 Primary) | `22` | `0.0992` (pilot `CellGemma − B05`) | `0.0211` | `±0.0440` | `~0.062` (pilot observed gap `-0.111` well above MDE; tiny effects `<0.04` underpowered) |
| `D03_GSE273677` (Pearson $\Delta$, Layer 4) | `22` | `0.0663` (pilot `B05 − B03`) | `0.0141` | `±0.0294` | `~0.042` |
| `D02_GSE327644` (Within-state `Ctrl` or `LPS`) | `167` | `0.07–0.10` (planning band) | `0.0054–0.0077` | `±0.0107–0.0153` | `~0.015–0.022` |
| `D01_GSE314342` (Track S4b, `60` frozen targets) | `60` clusters (`240` LODO pairs in S2) | `0.07–0.10` (cluster-mean planning band) | `0.0090–0.0129` | `±0.0181–0.0258` | `~0.026–0.037` |

---

## 6. Empirically Measured Stage C Compute Budget (`bs=10` vs `bs=5`)

All timing and VRAM numbers come from live Modal A100-40GB runs (`stage_b3_bs10_8192_bench.json`: **`bs=10`, `max_new_tokens=8192`, `22.349 GB` peak VRAM, `70.06s/pred` — `1.97×` faster than `bs=5` `138.04s/pred`**) plus `15%` contingency:

| Scenario | Description | Prompts | A100-40GB Hr (+15%) | L4 Hr (+15%) | Est. Cost (A100-40GB `\$2.10/hr`) | Upper Bound (A100-80GB `\$2.50/hr`) |
|---|---|---:|---:|---:|---:|---:|
| **`S2 (bs=10)` [PREFERRED]** | **Full 4-Donor LODO** (`60 × 4 = 240` T-cell pairs) + full `GSE273677` (`22`) + full `GSE327644` (`167 × 2`) + `100 × 4` `R1–R4` stress curve | `1,592` | `35.8 h` | `2.9 h` | **`\$77.45`** | `\$91.76` |
| `S2 (bs=5)` | Same S2 scope at conservative `bs=5` fallback | `1,592` | `70.4 h` | `2.9 h` | `\$150.23` | `\$178.40` |
| `S1 (bs=10)` | Lean **1-donor-per-target** balanced subset (NOT full 4-donor LODO) + `50 × 4` stress curve | `1,032` | `23.2 h` | `2.4 h` | `\$50.68` | `\$59.97` |
| `S3 (bs=10)` | S2 + `K=5` single-cell sensitivity extension (`62 × 5 × 2 = 620` extra prompts) | `2,212` | `49.7 h` | `2.9 h` | `\$106.71` | `\$126.59` |
| `S4 (4096 ref)` | S2 prompt set capped at `4,096` tokens (reference ONLY — not recommended) | `1,592` | `19.7 h` | `2.9 h` | `\$43.64` | `\$51.50` |
