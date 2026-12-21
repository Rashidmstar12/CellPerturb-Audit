# Publication Assets Change Log: v1.5 -> v1.6

Original v1.5 figures, supplementary tables, and source data are preserved untouched in `v1_5_archive/`.

## Main Figures
- **Figure 1 (`Fig1_Primary_Layer2_SP50_and_TargetExclusion`):**
  - Added exact cluster-bootstrap 95% CI annotations for primary `Δ(CG - Ridge)` in Panel A and target-excluded `Δ(CG - Ridge)` in Panel B.
  - Updated legend to describe `B05 Ridge (Context-Trained, d=6–7)` accurately per Item A7.
  - Corrected cell-system labels (`D03 Beta Line` vs primary `D01 CD4+ T Cell` and `D02 Mac`) per Item A10.
  - Explicitly distinguished Confirmatory Primary (Panels A, C) vs Post-Confirmatory Sensitivity (Panel B).
- **Figure 2 (`Fig2_Engine_Confounding_and_Failure_Atlas`):**
  - Renamed Panel A from "Unconfounded Within-Stratum Control" to **"Within-Stratum Observational Comparison (D02 Ctrl R0)"** and added exact nonrandom alphabetical split disclosure (`Transformers: AAGAB–E2F7, n=38` vs `vLLM: EIF2AK2–ZNF79, n=129`) per Items A1–A2.
- **Figure 3 (`Fig3_Reference_Dependence_and_Robustness`):**
  - Retained visual curves intact; clarified `Secondary Stress Curves` / `Sensitivity` tier labels and corrected `D03 Beta Line` label; exported panel-complete source data (`Fig3A`, `Fig3B`, `Fig3C`).
- **Figure 4 (`Fig4_PIE_NativeScale_and_STATE_Audit`):**
  - Retained Panels A, B, C visually intact; refined Panel B title neutrally per Item A9 (removing causal/bug framing), clarified Secondary Family B vs Exploratory tiers, corrected `D03 Beta Line` label, and exported panel-complete source data (`Fig4A`, `Fig4B`, `Fig4C`).
- **Figure 5 (`Fig5_Biological_Pathways_and_H4_Stratification`):**
  - **Panel A updated per Items A3–A4:** Replaced unclustered pathway significance with target-cluster-aware inference (`NB41`: target-cluster bootstrap `B=1,000`, target-cluster restricted permutation `P=2,000` preserving state/donor blocks, `100` matched random sets) and explicitly labeled as `Exploratory`.
  - **Panel C updated per Item A6:** Renamed strata strictly to operational definitions (`D03 RQC Library (n=9)`, `D03 GWAS Library (n=13)`, `D02 STATE-Sup. (n=48)`, `D02 STATE-Unsup. (n=286)`).

## Supplementary Tables & Source Data
- **Table S1:** Added `Analysis_Tier`, `Cell_System`, `B05_Ridge_Feature_Dim`, `B05_Ridge_N_Dev_Trained`, `Cluster_SE`, global BH-FDR `q`, and exact scientific-notation Wilcoxon `p`-values (zero `0.0` rounding per Item A10).
- **Table S3:** Renamed to `Table_S3_WithinStratum_Observational_EngineComparison.tsv` with explicit nonrandom alphabetical allocation (`AAGAB–E2F7` vs `EIF2AK2–ZNF79`) per Item A1.
- **Table S5:** Renamed to `Table_S5_DirectTarget_Exclusion_and_Separated_OnTarget.tsv`, strictly separating apples-to-apples total-expression knockdown (`pb` and `mpc` scales) from residual-level on-target emission signs per Item A5.
- **Table S8:** Renamed to `Table_S8_PIE_ExpressionDecile_and_OperationalStrata.tsv` with operational target-stratum definitions per Item A6.
- **Table S11 (New):** Added `Table_S11_ClusterAware_Hallmark_Pathways_Exploratory.tsv` reporting target-cluster-aware pathway inference across `D03`, `D01`, `D02_Pooled`, `D02_Ctrl`, and `D02_LPS` per Items A3–A4.
- **Panel-Complete Source Data:** Replaced 5 partial files with **15 panel-level TSV files (`Fig1A`–`Fig5C`)** covering every panel of all 5 figures per Section B.
