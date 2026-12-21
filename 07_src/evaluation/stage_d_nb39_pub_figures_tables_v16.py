"""NB39 (v1.6): Publication-Quality Main Figures 1-5 (300-DPI PNG + Vector PDF),
Supplementary Tables S1-S11 (.tsv), Complete Panel-Level Source Data (Fig1A-Fig5C .tsv),
and Change Log (v1.5 -> v1.6) for publication.

Strictly enforces Final Publication Authorization v1.5 (Sections A & B):
  - Preserves original v1.5 figures/tables/source_data in `v1_5_archive/`.
  - Clearly distinguishes Confirmatory Primary (Family A) vs Secondary (Family B) vs
    Post-Confirmatory Sensitivity/Exploratory analyses.
  - Adds primary effect-size 95% cluster-bootstrap CIs to Figure 1.
  - Renames Figure 2A & Table S3 strictly as Within-Stratum Observational Inference-Engine
    Comparison documenting nonrandom alphabetical allocation (AAGAB-E2F7 vs EIF2AK2-ZNF79).
  - Updates Figure 5A & Table S11 with target-cluster-aware Hallmark pathway inference (NB41).
  - Updates Figure 5C & Table S8 strictly to operational target-group definitions
    (RQC vs GWAS library; STATE-supported vs STATE-unsupported).
  - Separates CellGemma emitted residual signs from reconstructed total-expression on-target
    knockdown in Table S5 (apples-to-apples total-expression comparison).
  - Eliminates all zero-rounded p-values across all tables (scientific notation for Wilcoxon;
    explicit Monte Carlo resolution p >= 0.0002 for B=5,000 permutation tests).
  - Exports dedicated source-data TSV files for EVERY panel (Fig1A through Fig5C).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, extra_dir: Path | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    if extra_dir is not None and extra_dir.exists():
        fig.savefig(extra_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_publication_assets_v16(
    stage_c_json: Path,
    stage_d_dir: Path,
    v16_corr_dir: Path,
    pub_dir: Path,
    artifact_dir: Path | None = None,
) -> dict[str, Any]:
    fig_dir = pub_dir / "figures"
    tbl_dir = pub_dir / "tables"
    src_dir = pub_dir / "source_data"
    for d in (fig_dir, tbl_dir, src_dir):
        d.mkdir(parents=True, exist_ok=True)

    sc = json.loads(stage_c_json.read_text(encoding="utf-8"))
    nb32 = json.loads((stage_d_dir / "nb32_engine_confounding_audit.json").read_text(encoding="utf-8"))
    nb33 = json.loads((stage_d_dir / "nb33_statistical_multiplicity_audit.json").read_text(encoding="utf-8"))
    nb34 = json.loads((stage_d_dir / "nb34_direct_target_exclusion.json").read_text(encoding="utf-8"))
    nb35 = json.loads((stage_d_dir / "nb35_reference_robustness.json").read_text(encoding="utf-8"))
    nb36 = json.loads((stage_d_dir / "nb36_pie_state_deep_audit.json").read_text(encoding="utf-8"))
    nb37 = json.loads((stage_d_dir / "nb37_pathways_and_failure_atlas.json").read_text(encoding="utf-8"))

    a1 = json.loads((v16_corr_dir / "nb41_a1_within_stratum_engine_comparison.json").read_text(encoding="utf-8"))
    a3 = json.loads((v16_corr_dir / "nb41_a3_cluster_aware_pathway_inference.json").read_text(encoding="utf-8"))
    a5 = json.loads((v16_corr_dir / "nb41_a5_ontarget_separated_total_vs_residual.json").read_text(encoding="utf-8"))
    a6 = json.loads((v16_corr_dir / "nb41_a6_operational_target_stratification.json").read_text(encoding="utf-8"))
    a7 = json.loads((v16_corr_dir / "nb41_a7_ridge_baseline_specification.json").read_text(encoding="utf-8"))
    a10 = json.loads((v16_corr_dir / "nb41_a10_exact_pvalues_audit.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 8.4,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # Clean old single-file source_data names so source_data/ has crisp panel-complete Fig1A..Fig5C
    for old_sd in src_dir.glob("Fig[1-5]_source_data.tsv"):
        old_sd.unlink()
    # Clean old Table S3/S5/S8 filenames that are being renamed cleanly
    for old_tb in (
        "Table_S3_Unconfounded_D02_Ctrl_R0_NaturalControl.tsv",
        "Table_S5_DirectTarget_Exclusion_and_OnTarget.tsv",
        "Table_S8_PIE_ExpressionDecile_Audit.tsv",
    ):
        p_old = tbl_dir / old_tb
        if p_old.exists():
            p_old.unlink()

    # =========================================================================
    # SUPPLEMENTARY TABLES S1-S11 (.tsv) — ZERO 0.0 P-VALUES, EXPLICIT TIERS
    # =========================================================================
    # Table S1: Confirmatory Primary Layer 2 E04A & Cluster-Aware Family A Inference
    s1_rows = []
    slice_map = [
        ("D03_GSE273677", "EndoC-betaH1 (Immortalized Beta Line)", "Primary In-Modality CRISPRi", "transformers_bf16", "D03", sc["cohorts"]["D03_GSE273677"], nb33["slices"]["D03"], 7, 42),
        ("D01_GSE314342_S4b", "Primary Human CD4+ T Cells (4-Donor LODO)", "Primary In-Modality CRISPRi", "vllm_bf16", "D01", sc["cohorts"]["D01_GSE314342_TrackS4b"], nb33["slices"]["D01"], 6, 935),
        ("D02_GSE327644_Ctrl", "Primary Human Macrophages (Ctrl)", "Cross-Modality CRISPR KO Arm", "vllm_bf16 (R5) / mixed (R0)", "D02_Ctrl", sc["cohorts"]["D02_GSE327644_CrossModality_KO"]["Ctrl"], nb33["slices"]["D02_Ctrl"], 6, 277),
        ("D02_GSE327644_LPS", "Primary Human Macrophages (LPS)", "Cross-Modality CRISPR KO Arm", "vllm_bf16", "D02_LPS", sc["cohorts"]["D02_GSE327644_CrossModality_KO"]["LPS"], nb33["slices"]["D02_LPS"], 6, 277),
        ("D02_GSE327644_Pooled", "Primary Human Macrophages (Pooled Target-Clustered)", "Cross-Modality CRISPR KO Arm", "vllm_bf16 (R5)", "D02_Pooled", sc["cohorts"]["D02_GSE327644_CrossModality_KO"]["Pooled_TargetClustered"], nb33["slices"]["D02_Pooled"], 6, 277),
    ]
    for nm, ctype, arm, eng, skey, s_c, s_33, ridge_d, ridge_ndev in slice_map:
        l2 = s_c["layer2_primary_e04a"]
        r_test = s_33["SP50_CellGemma_minus_Ridge"]["cluster_equal_weighted"]
        r_diag = s_33["SP50_CellGemma_minus_Ridge"]["diagnostics_tCI_ICC_DEFF_wilcoxon"]
        n_test = s_33["SP50_CellGemma_minus_PureNull"]["cluster_equal_weighted"]
        n_diag = s_33["SP50_CellGemma_minus_PureNull"]["diagnostics_tCI_ICC_DEFF_wilcoxon"]
        fdr_map = nb33["global_bh_fdr_primary_in_modality_CRISPRi"] if skey in ("D03", "D01") else nb33["global_bh_fdr_cross_modality_KO_arm"]
        s1_rows.append({
            "Cohort": nm, "Cell_System": ctype, "Modality_Arm": arm,
            "Analysis_Tier": "Confirmatory_Primary_FamilyA",
            "R5_Engine": eng, "n_obs": s_c["n_observations"], "n_clusters_C": s_c["n_unique_clusters"],
            "B05_Ridge_Feature_Dim": ridge_d, "B05_Ridge_N_Dev_Trained": ridge_ndev,
            "CellGemma_R0_SP50": l2["CellGemma_R0"]["by_K"]["50"]["signed_precision"],
            "CellGemma_R5_SP50": l2["CellGemma_R5"]["by_K"]["50"]["signed_precision"],
            "PureNull1000_SP50": l2["CellGemma_R5"]["by_K"]["50"]["pure_rank_null_sp"],
            "B05_Ridge_R5_SP50": l2["B05_Ridge_R5"]["by_K"]["50"]["signed_precision"],
            "B07_MLP_R5_SP50": l2["B07_MLP_R5"]["by_K"]["50"]["signed_precision"],
            "CG_R5_Cov50": l2["CellGemma_R5"]["by_K"]["50"]["output_coverage"],
            "CG_R5_CondDir50": l2["CellGemma_R5"]["by_K"]["50"]["conditional_directional_accuracy"],
            "CG_R5_CovAdjDir50": l2["CellGemma_R5"]["by_K"]["50"]["coverage_adjusted_directional_accuracy"],
            "Diff_CG_minus_Ridge": r_test["mean_diff"],
            "Cluster_SE_CG_minus_Ridge": r_test["se_matched_to_estimand"],
            "CI95_low_ClusterBoot": r_test["ci95_low"], "CI95_high_ClusterBoot": r_test["ci95_high"],
            "MC_Perm_p_CG_vs_Ridge_B5000": r_test["mc_perm_p_two_sided"],
            "Global_BH_FDR_q_CG_vs_Ridge": fdr_map[f"{skey}::CG_vs_Ridge"]["global_bh_fdr_q"],
            "Wilcoxon_p_CG_vs_Ridge_ExactSci": a10[skey]["CG_vs_Ridge_wilcoxon_p_fmt"],
            "ICC_Cluster": r_diag["icc_oneway_random"], "DEFF": r_diag["design_effect_deff"],
            "Diff_CG_minus_PureNull": n_test["mean_diff"],
            "CI95_low_CG_minus_PureNull": n_test["ci95_low"], "CI95_high_CG_minus_PureNull": n_test["ci95_high"],
            "MC_Perm_p_CG_vs_PureNull_B5000": n_test["mc_perm_p_two_sided"],
            "Global_BH_FDR_q_CG_vs_PureNull": fdr_map[f"{skey}::CG_vs_PureNull"]["global_bh_fdr_q"],
            "Wilcoxon_p_CG_vs_PureNull_ExactSci": a10[skey]["CG_vs_PureNull_wilcoxon_p_fmt"],
            "Median_Cluster_Diff_CG_minus_PureNull": n_diag["cluster_median_diff"],
        })
    df_s1 = pd.DataFrame(s1_rows)
    df_s1.to_csv(tbl_dir / "Table_S1_Primary_Layer2_SP50_and_ClusterStats.tsv", sep="\t", index=False)

    # Table S2: Engine Stratification across all 1,592 CellGemma generations
    df_s2 = pd.DataFrame(nb32["stratified_by_engine_dataset_state_ref"])
    df_s2.insert(0, "Analysis_Tier", "PostConfirmatory_Methodological_Audit")
    df_s2.to_csv(tbl_dir / "Table_S2_InferenceEngine_Stratification_1592.tsv", sep="\t", index=False)

    # Table S3: Within-Stratum Observational Inference-Engine Comparison (D02 Ctrl R0; nonrandom AAGAB-E2F7 vs EIF2AK2-ZNF79)
    nc = a1["observed_metrics"]
    s3_rows = [
        {"Analysis_Tier": "PostConfirmatory_Observational_Audit", "Allocation_Note": "Nonrandom alphabetical batch split: TF (AAGAB-E2F7, n=38) vs vLLM (EIF2AK2-ZNF79, n=129)", "Metric": "obs_delta_L2_norm_balance", "Transformers_n38_AAGAB_E2F7": nc["baseline_target_balance_check"]["obs_delta_L2_norm"]["mean_a"], "vLLM_n129_EIF2AK2_ZNF79": nc["baseline_target_balance_check"]["obs_delta_L2_norm"]["mean_b"], "Diff_TF_minus_vLLM": nc["baseline_target_balance_check"]["obs_delta_L2_norm"]["mean_diff_a_minus_b"], "Test": "MC_Permutation_B5000", "p_value": nc["baseline_target_balance_check"]["obs_delta_L2_norm"]["perm_p_two_sided"]},
        {"Analysis_Tier": "PostConfirmatory_Observational_Audit", "Allocation_Note": "Nonrandom alphabetical batch split: TF (AAGAB-E2F7, n=38) vs vLLM (EIF2AK2-ZNF79, n=129)", "Metric": "EOS_rate", "Transformers_n38_AAGAB_E2F7": nc["eos_rate"]["transformers_rate"], "vLLM_n129_EIF2AK2_ZNF79": nc["eos_rate"]["vllm_rate"], "Diff_TF_minus_vLLM": round(nc["eos_rate"]["transformers_rate"] - nc["eos_rate"]["vllm_rate"], 4), "Test": "Fisher_exact", "p_value": nc["eos_rate"]["fisher_exact_p"]},
        {"Analysis_Tier": "PostConfirmatory_Observational_Audit", "Allocation_Note": "Nonrandom alphabetical batch split: TF (AAGAB-E2F7, n=38) vs vLLM (EIF2AK2-ZNF79, n=129)", "Metric": "Contradiction_presence_rate", "Transformers_n38_AAGAB_E2F7": nc["contradiction_presence_rate"]["transformers_rate"], "vLLM_n129_EIF2AK2_ZNF79": nc["contradiction_presence_rate"]["vllm_rate"], "Diff_TF_minus_vLLM": round(nc["contradiction_presence_rate"]["transformers_rate"] - nc["contradiction_presence_rate"]["vllm_rate"], 4), "Test": "Fisher_exact", "p_value": nc["contradiction_presence_rate"]["fisher_exact_p"]},
    ]
    for mk in ("new_tokens", "valid_unique_genes", "same_sign_duplicates", "SP50_primary", "CondDir50", "Pearson_r_official_decoder", "RMSE_official_decoder"):
        d = nc[mk]
        s3_rows.append({"Analysis_Tier": "PostConfirmatory_Observational_Audit", "Allocation_Note": "Nonrandom alphabetical batch split: TF (AAGAB-E2F7, n=38) vs vLLM (EIF2AK2-ZNF79, n=129)", "Metric": mk, "Transformers_n38_AAGAB_E2F7": d["mean_a"], "vLLM_n129_EIF2AK2_ZNF79": d["mean_b"], "Diff_TF_minus_vLLM": d["mean_diff_a_minus_b"], "Test": "MC_Permutation_B5000", "p_value": d["perm_p_two_sided"]})
    df_s3 = pd.DataFrame(s3_rows)
    df_s3.to_csv(tbl_dir / "Table_S3_WithinStratum_Observational_EngineComparison.tsv", sep="\t", index=False)

    # Table S4: C1SMOKE Matched Dev Parity (n=10)
    df_s4 = pd.DataFrame(nb32["matched_dev_C1SMOKE_B000_n10_with_dev_gt"]["rows"])
    df_s4.insert(0, "Analysis_Tier", "PreExecution_Dev_Matched_Parity")
    df_s4.to_csv(tbl_dir / "Table_S4_C1SMOKE_Matched_Dev_Parity_n10.tsv", sep="\t", index=False)

    # Table S5 (A5): Direct-Target Exclusion & STRICTLY SEPARATED Total-Expression vs Residual On-Target Recovery
    s5_rows = []
    for k, v in nb34["cohorts"].items():
        sp = v["SP50_comparison"]
        pr = v["Pearson_r_comparison"]
        pie_ex = v.get("PIE_target_excluded_sensitivity", {})
        a5_c = a5["cohorts"][k]
        tot_pb = a5_c["total_expression_knockdown_pb_scale"]
        res_pb = a5_c["residual_level_ontarget_pb_scale"]
        tot_mc = a5_c.get("total_expression_knockdown_mpc_scale_shared_PIE_genes", {})
        s5_rows.append({
            "Cohort": k, "Analysis_Tier": "PostConfirmatory_Sensitivity", "n_cond": v["n_conditions"],
            "n_targets_in_pb_universe": a5_c["n_targets_in_pb_universe"],
            "CG_R5_SP50_Full": sp["CellGemma_R5_full"], "CG_R5_SP50_ExclTarget": sp["CellGemma_R5_target_excluded"],
            "Ridge_SP50_Full": sp["B05_Ridge_R5_full"], "Ridge_SP50_ExclTarget": sp["B05_Ridge_R5_target_excluded"],
            "ExclTarget_CG_minus_Ridge": sp["paired_CG_minus_Ridge_target_excluded"]["mean_diff"],
            "ExclTarget_CI95_low": sp["paired_CG_minus_Ridge_target_excluded"]["ci95_low"],
            "ExclTarget_CI95_high": sp["paired_CG_minus_Ridge_target_excluded"]["ci95_high"],
            "ExclTarget_MC_Perm_p_B5000": sp["paired_CG_minus_Ridge_target_excluded"]["mc_perm_p_two_sided"],
            "CG_r_Full": pr["CellGemma_R5_official_full"], "CG_r_ExclTarget": pr["CellGemma_R5_official_target_excluded"],
            # Apples-to-apples TOTAL-EXPRESSION on-target knockdown (pb scale)
            "TotalExpr_pb_Obs_NegFrac": tot_pb["observed_neg_frac"],
            "TotalExpr_pb_B03_R5_NegFrac": tot_pb["B03_R5_neg_frac"],
            "TotalExpr_pb_B05_Ridge_NegFrac": tot_pb["B05_Ridge_R5_neg_frac"],
            "TotalExpr_pb_CG_R5_OfficialRecon_NegFrac": tot_pb["CellGemma_R5_official_reconstructed_neg_frac"],
            "TotalExpr_pb_CG_R5_DevCalTrackB_NegFrac": tot_pb["CellGemma_R5_dev_calibrated_TrackB_neg_frac"],
            # Apples-to-apples TOTAL-EXPRESSION on-target knockdown (mpc scale)
            "TotalExpr_mpc_Obs_NegFrac": tot_mc.get("observed_mpc_neg_frac"),
            "TotalExpr_mpc_B03_R5_NegFrac": tot_mc.get("B03_R5_mpc_neg_frac"),
            "TotalExpr_mpc_B05_Ridge_NegFrac": tot_mc.get("B05_Ridge_R5_mpc_neg_frac"),
            "TotalExpr_mpc_PIE_Clipped_NegFrac": tot_mc.get("PIE_delta_p_clipped_mpc_neg_frac"),
            # SEPARATELY REPORTED RESIDUAL-LEVEL on-target signs
            "Residual_pb_Obs_NegFrac": res_pb["observed_residual_neg_frac"],
            "Residual_pb_B05_Ridge_NegFrac": res_pb["B05_Ridge_residual_neg_frac"],
            "Residual_CG_R5_EmittedAnySignFrac": res_pb["CellGemma_R5_emitted_any_sign_frac"],
            "Residual_CG_R5_EmittedNegFrac": res_pb["CellGemma_R5_emitted_neg_frac"],
            "Residual_CG_R5_CondNegGivenEmitted": res_pb["CellGemma_R5_conditional_neg_given_emitted"],
            "Residual_CG_R5_NotEmittedFrac": res_pb["CellGemma_R5_not_emitted_frac"],
            "Residual_CG_R5_MedianRankWhenEmitted": res_pb["CellGemma_R5_median_emitted_rank_when_present"],
            # PIE downstream target-excluded sensitivity
            "PIE_CondDE_Rho_Full": pie_ex.get("PIE_cond_DE_spearman_full"),
            "PIE_CondDE_Rho_ExclTarget": pie_ex.get("PIE_cond_DE_spearman_target_excluded"),
            "PIE_abs_delta_p_AUPRC_ExclTarget": pie_ex.get("PIE_abs_delta_p_auprc_target_excluded"),
        })
    df_s5 = pd.DataFrame(s5_rows)
    df_s5.to_csv(tbl_dir / "Table_S5_DirectTarget_Exclusion_and_Separated_OnTarget.tsv", sep="\t", index=False)

    # Table S6 & S7
    df_s6 = pd.DataFrame(nb35["disaggregated_stress_curve_R0_to_R5"])
    df_s6.insert(0, "Analysis_Tier", "Secondary_Exploratory_StressCurve")
    df_s6.to_csv(tbl_dir / "Table_S6_Disaggregated_StressCurve_R0_R5.tsv", sep="\t", index=False)

    s7_rows = []
    for k, v in nb35["core_cohort_robustness_sensitivities"].items():
        cl = v["clipping_sensitivity"]
        for pol, pv in v["conflict_and_550floor_sensitivity"].items():
            s7_rows.append({"Analysis_Tier": "PostConfirmatory_Sensitivity", "Cohort": k, "Conflict_Policy": pol, **cl, **pv})
    pd.DataFrame(s7_rows).to_csv(tbl_dir / "Table_S7_Clipping_550Floor_Conflict_Sensitivity.tsv", sep="\t", index=False)

    # Table S8 (A6/A9): PIE Expression-Decile Audit + Operational Target Strata
    s8_dec = []
    for k, v in nb36["pie_deep_audit"].items():
        for row in v["expression_decile_audit"]:
            s8_dec.append({"Analysis_Tier": "PostConfirmatory_Exploratory", "Section": "Expression_Decile", "Cohort": k, "Stratum_Label": row["decile"], **row})
    for sk, sv in a6["strata"].items():
        s8_dec.append({
            "Analysis_Tier": "PostConfirmatory_Exploratory",
            "Section": "Operational_Target_Stratum",
            "Cohort": sv["cohort"],
            "Stratum_Label": sk,
            "n_genes": sv["n_pairs"],
            "ctrl_lin_min": None, "ctrl_lin_max": None,
            "frac_abs_lfc_gt5": None, "de_prevalence": None,
            "mean_PIE_delta_p_r": sv["PIE_mpc_r_mean"],
            "mean_p_de": None,
            "PIE_p_de_auprc": sv["PIE_p_de_auprc"],
            "PIE_abs_delta_p_auprc": sv["PIE_abs_delta_p_auprc"],
            "PIE_cond_DE_spearman": sv["PIE_cond_DE_spearman"],
            "Operational_Definition": sv["operational_definition"],
        })
    pd.DataFrame(s8_dec).to_csv(tbl_dir / "Table_S8_PIE_ExpressionDecile_and_OperationalStrata.tsv", sep="\t", index=False)

    # Table S9: STATE Per-Gene Audit
    st_src = stage_d_dir / "nb36_state_supported_per_gene_table.tsv"
    if st_src.exists():
        df_s9 = pd.read_csv(st_src, sep="\t")
        if "Analysis_Tier" not in df_s9.columns:
            df_s9.insert(0, "Analysis_Tier", "Secondary_FamilyB_TaskEligible")
        df_s9.to_csv(tbl_dir / "Table_S9_STATE_Supported_PerGene_Audit.tsv", sep="\t", index=False)

    # Table S10: Operational Failure-Mode Atlas (1,592 generations)
    df_s10 = pd.DataFrame(nb37["failure_mode_atlas_1592"])
    df_s10.insert(0, "Analysis_Tier", "PostConfirmatory_Methodological_Audit")
    df_s10.to_csv(tbl_dir / "Table_S10_FailureMode_Atlas_1592.tsv", sep="\t", index=False)

    # Table S11 (A3/A4): Target-Cluster-Aware MSigDB Hallmark Pathway Inference (Exploratory)
    df_s11 = pd.read_csv(v16_corr_dir / "nb41_a3_cluster_aware_pathway_summary.tsv", sep="\t")
    df_s11.to_csv(tbl_dir / "Table_S11_ClusterAware_Hallmark_Pathways_Exploratory.tsv", sep="\t", index=False)

    # =========================================================================
    # MAIN FIGURE 1: Primary Layer 2 SP@50 (with Effect-Size 95% Cluster CIs),
    # Target-Exclusion Sensitivity & 4-Donor LODO Generalization
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2), constrained_layout=True)

    # Panel A: Confirmatory Primary SP@50 + Exact Cluster-Bootstrap 95% CIs on Δ(CG - Ridge)
    ax = axes[0]
    labels_a = [
        "D03 Beta Line\nCRISPRi (C=22)\n[TF]",
        "D01 CD4+ T Cell\nCRISPRi (C=60)\n[vLLM]",
        "D02 Mac Ctrl\nKO Arm (C=167)\n[vLLM]",
        "D02 Mac LPS\nKO Arm (C=167)\n[vLLM]",
    ]
    skeys_a = ["D03", "D01", "D02_Ctrl", "D02_LPS"]
    x = np.arange(len(labels_a))
    w = 0.24
    y_r, y_c, y_n, ci_lbls = [], [], [], []
    sd_1a = []
    for k in skeys_a:
        row_s1 = df_s1[df_s1["Cohort"].str.startswith(k.replace("_", "_GSE327644_") if "D02" in k else k)].iloc[0]
        vr, vc, vn = float(row_s1["B05_Ridge_R5_SP50"]), float(row_s1["CellGemma_R5_SP50"]), float(row_s1["PureNull1000_SP50"])
        y_r.append(vr); y_c.append(vc); y_n.append(vn)
        diff, lo, hi = float(row_s1["Diff_CG_minus_Ridge"]), float(row_s1["CI95_low_ClusterBoot"]), float(row_s1["CI95_high_ClusterBoot"])
        ci_lbls.append(f"Δ={diff:.3f}\n[{lo:.3f},{hi:.3f}]")
        sd_1a.append({
            "Cohort": row_s1["Cohort"], "Cell_System": row_s1["Cell_System"], "Modality_Arm": row_s1["Modality_Arm"],
            "n_clusters_C": int(row_s1["n_clusters_C"]), "B05_Ridge_SP50": vr, "CellGemma_R5_SP50": vc,
            "PureNull1000_SP50": vn, "Diff_CG_minus_Ridge": diff, "CI95_low_ClusterBoot": lo, "CI95_high_ClusterBoot": hi,
            "Global_BH_FDR_q": float(row_s1["Global_BH_FDR_q_CG_vs_Ridge"]),
        })
    ax.bar(x - w, y_r, width=w, color="#1d4ed8", label="B05 Ridge (Context-Trained, d=6–7)")
    ax.bar(x, y_c, width=w, color="#dc2626", label="CellGemma-E4B (R5)")
    ax.bar(x + w, y_n, width=w, color="#94a3b8", label="Pure 1,000-Draw Rank Null")
    ax.axvline(1.5, color="#475569", ls=":", lw=1.2)
    ax.text(0.5, 0.156, "Primary In-Modality\nCRISPRi", ha="center", va="top", fontsize=7.5, color="#0f172a", fontweight="bold")
    ax.text(2.5, 0.156, "Cross-Modality\nCRISPR KO Arm", ha="center", va="top", fontsize=7.5, color="#475569", fontweight="bold")
    for xi, (vr, vc, clbl) in enumerate(zip(y_r, y_c, ci_lbls)):
        ax.text(xi - w, vr + 0.002, f"{vr:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#1e3a8a")
        ax.text(xi, vc + 0.002, f"{vc:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#991b1b")
        ax.text(xi, max(vr, vc) + 0.011, clbl, ha="center", va="bottom", fontsize=6.2, color="#334155", bbox=dict(boxstyle="round,pad=0.16", fc="#f8fafc", ec="#cbd5e1", lw=0.6))
    ax.set_ylim(0, 0.162)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=7.3)
    ax.set_ylabel("Signed Precision@50 (Fixed /50 Denom.)")
    ax.set_title("A. Confirmatory Primary SP@50 & Δ(CG−Ridge) 95% CI")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.87), fontsize=6.8, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)
    pd.DataFrame(sd_1a).to_csv(src_dir / "Fig1A_primary_SP50_and_CIs.tsv", sep="\t", index=False)

    # Panel B: Post-Confirmatory Sensitivity: Direct-Target Exclusion (NB34)
    ax = axes[1]
    k_b = ["D03", "D01", "D02_Pooled"]
    lb_b = ["D03 Beta Line\n(C=22)", "D01 CD4+ T Cell\n(C=60, n=240)", "D02 Mac Pooled\n(C=167, n=334)"]
    xb = np.arange(len(k_b))
    w4 = 0.19
    rf = [nb34["cohorts"][k]["SP50_comparison"]["B05_Ridge_R5_full"] for k in k_b]
    re = [nb34["cohorts"][k]["SP50_comparison"]["B05_Ridge_R5_target_excluded"] for k in k_b]
    cf = [nb34["cohorts"][k]["SP50_comparison"]["CellGemma_R5_full"] for k in k_b]
    ce = [nb34["cohorts"][k]["SP50_comparison"]["CellGemma_R5_target_excluded"] for k in k_b]
    ax.bar(xb - 1.5*w4, rf, width=w4, color="#1d4ed8", label="B05 Ridge (Full)")
    ax.bar(xb - 0.5*w4, re, width=w4, color="#60a5fa", label="B05 Ridge (Excl. Target)")
    ax.bar(xb + 0.5*w4, cf, width=w4, color="#dc2626", label="CellGemma (Full)")
    ax.bar(xb + 1.5*w4, ce, width=w4, color="#fca5a5", label="CellGemma (Excl. Target)")
    for xi, (vrf, vre, vcf, vce) in enumerate(zip(rf, re, cf, ce)):
        ex_inf = nb34["cohorts"][k_b[xi]]["SP50_comparison"]["paired_CG_minus_Ridge_target_excluded"]
        ax.text(xi, max(vrf, vre) + 0.005, f"Excl. Δ={ex_inf['mean_diff']:.3f}\n[{ex_inf['ci95_low']:.3f},{ex_inf['ci95_high']:.3f}]", ha="center", va="bottom", fontsize=6.4, color="#334155", bbox=dict(boxstyle="round,pad=0.15", fc="#f8fafc", ec="#cbd5e1", lw=0.6))
    ax.set_ylim(0, 0.132)
    ax.set_xticks(xb)
    ax.set_xticklabels(lb_b, fontsize=7.8)
    ax.set_ylabel("Signed Precision@50")
    ax.set_title("B. Sensitivity: Direct-Target Exclusion (NB34)")
    ax.legend(fontsize=6.9, frameon=True, loc="upper right")
    ax.grid(axis="y", ls="--", alpha=0.35)
    pd.DataFrame([
        {
            "Cohort": k, "B05_Ridge_Full": rf[i], "B05_Ridge_ExclTarget": re[i],
            "CellGemma_Full": cf[i], "CellGemma_ExclTarget": ce[i],
            "Excl_Diff_CG_minus_Ridge": nb34["cohorts"][k]["SP50_comparison"]["paired_CG_minus_Ridge_target_excluded"]["mean_diff"],
            "Excl_CI95_low": nb34["cohorts"][k]["SP50_comparison"]["paired_CG_minus_Ridge_target_excluded"]["ci95_low"],
            "Excl_CI95_high": nb34["cohorts"][k]["SP50_comparison"]["paired_CG_minus_Ridge_target_excluded"]["ci95_high"],
        }
        for i, k in enumerate(k_b)
    ]).to_csv(src_dir / "Fig1B_target_exclusion_sensitivity.tsv", sep="\t", index=False)

    # Panel C: 4-Donor LODO Replication (Confirmatory Primary, D01 Track S4b)
    ax = axes[2]
    ds_d = sc["cohorts"]["D01_GSE314342_TrackS4b"]["per_donor_breakdown_TrackS4b"]
    donors = ["D1", "D2", "D3", "D4"]
    xd = np.arange(len(donors))
    sd_1c = []
    ax.bar(xd - 0.18, [ds_d[d]["B05_Ridge_R5_SP50"] for d in donors], width=0.35, color="#1d4ed8", label="B05 Ridge (3-Donor R5)")
    ax.bar(xd + 0.18, [ds_d[d]["CellGemma_R5_SP50"] for d in donors], width=0.35, color="#dc2626", label="CellGemma (3-Donor R5)")
    for xi, d in enumerate(donors):
        vr, vc = ds_d[d]["B05_Ridge_R5_SP50"], ds_d[d]["CellGemma_R5_SP50"]
        ax.text(xi - 0.18, vr + 0.002, f"{vr:.3f}", ha="center", fontsize=6.9, fontweight="bold", color="#1e3a8a")
        ax.text(xi + 0.18, vc + 0.002, f"{vc:.3f}", ha="center", fontsize=6.9, fontweight="bold", color="#991b1b")
        sd_1c.append({"Holdout_Donor": d, "n_blind_targets": 60, "B05_Ridge_R5_SP50": vr, "CellGemma_R5_SP50": vc})
    ax.set_ylim(0, 0.095)
    ax.set_xticks(xd)
    ax.set_xticklabels([f"Holdout {d}\n(n=60)" for d in donors], fontsize=7.8)
    ax.set_ylabel("Signed Precision@50 (Unseen Pert. & Donor)")
    ax.set_title("C. Confirmatory Primary: 4-Donor LODO (D01 S4b)")
    ax.legend(fontsize=7.0, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)
    pd.DataFrame(sd_1c).to_csv(src_dir / "Fig1C_4donor_lodo_replication.tsv", sep="\t", index=False)

    fig.suptitle("Figure 1. Confirmatory Primary Residual Ranking (SP@50), Direct-Target Exclusion & 4-Donor LODO", fontsize=11.0, fontweight="bold")
    _save_fig(fig, fig_dir, "Fig1_Primary_Layer2_SP50_and_TargetExclusion", artifact_dir)

    # =========================================================================
    # MAIN FIGURE 2: Within-Stratum Observational Engine Comparison & Failure Atlas
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0), constrained_layout=True)

    # Panel A (UPDATED per A1/A2): Within-Stratum Observational Engine Comparison (nonrandom AAGAB-E2F7 vs EIF2AK2-ZNF79)
    ax = axes[0]
    metrics_nc = [
        f"EOS Rate\n(Fisher p={nc['eos_rate']['fisher_exact_p']:.2f})",
        f"Contradiction %\n(Fisher p={nc['contradiction_presence_rate']['fisher_exact_p']:.2f})",
        f"SP@50 x 100\n(Perm p={nc['SP50_primary']['perm_p_two_sided']:.2f})",
    ]
    v_tf = [100 * nc["eos_rate"]["transformers_rate"], 100 * nc["contradiction_presence_rate"]["transformers_rate"], 100 * nc["SP50_primary"]["mean_a"]]
    v_vl = [100 * nc["eos_rate"]["vllm_rate"], 100 * nc["contradiction_presence_rate"]["vllm_rate"], 100 * nc["SP50_primary"]["mean_b"]]
    xnc = np.arange(len(metrics_nc))
    ax.bar(xnc - 0.18, v_tf, width=0.35, color="#0ea5e9", label="Transformers BF16 (AAGAB–E2F7, n=38)")
    ax.bar(xnc + 0.18, v_vl, width=0.35, color="#8b5cf6", label="vLLM BF16 (EIF2AK2–ZNF79, n=129)")
    for xi, (a, b) in enumerate(zip(v_tf, v_vl)):
        ax.text(xi - 0.18, a + 1.3, f"{a:.1f}%", ha="center", fontsize=7.1, fontweight="bold")
        ax.text(xi + 0.18, b + 1.3, f"{b:.1f}%", ha="center", fontsize=7.1, fontweight="bold")
    ax.set_ylim(0, 86)
    ax.set_xticks(xnc)
    ax.set_xticklabels(metrics_nc, fontsize=7.5)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("A. Within-Stratum Observational Comparison (D02 Ctrl R0)")
    ax.legend(fontsize=6.7, frameon=True, loc="upper right")
    ax.grid(axis="y", ls="--", alpha=0.35)
    df_s3.to_csv(src_dir / "Fig2A_within_stratum_observational_engine.tsv", sep="\t", index=False)

    # Panel B: Failure-Mode Atlas Stratified by Engine x Cohort (NB37)
    ax = axes[1]
    df_at = pd.DataFrame(nb37["failure_mode_atlas_1592"])
    sel_atlas = [
        ("D03 R5\n[TF, n=22]", df_at[(df_at["dataset_id"] == "D03_GSE273677") & (df_at["reference_level"] == "R5")].iloc[0]),
        ("D02 R0\n[TF, n=38]", df_at[(df_at["dataset_id"] == "D02_GSE327644") & (df_at["inference_engine"] == "transformers_bf16") & (df_at["reference_level"] == "R0")].iloc[0]),
        ("D02 R5\n[vLLM, n=334]", df_at[(df_at["dataset_id"] == "D02_GSE327644") & (df_at["reference_level"] == "R5")].iloc[0]),
        ("D01 R5\n[vLLM, n=240]", df_at[(df_at["dataset_id"] == "D01_GSE314342") & (df_at["reference_level"] == "R5")].iloc[0]),
    ]
    xa = np.arange(len(sel_atlas))
    w3 = 0.25
    ax.bar(xa - w3, [100 * r[1]["eos_rate"] for r in sel_atlas], width=w3, color="#10b981", label="EOS Terminated (%)")
    ax.bar(xa, [100 * r[1]["frac_contradictions"] for r in sel_atlas], width=w3, color="#f59e0b", label="Contradictions (%)")
    ax.bar(xa + w3, [100 * r[1]["frac_severe_dup_loop_gt30pct"] for r in sel_atlas], width=w3, color="#ef4444", label="Dup Loop >30% (%)")
    ax.set_ylim(0, 114)
    ax.set_xticks(xa)
    ax.set_xticklabels([r[0] for r in sel_atlas], fontsize=7.5)
    ax.set_ylabel("Percentage of Generations (%)")
    ax.set_title("B. Post-Confirmatory Failure Atlas by Engine & Cohort")
    ax.legend(fontsize=7.0, frameon=True, loc="upper right")
    ax.grid(axis="y", ls="--", alpha=0.35)
    pd.DataFrame([dict(Stratum=r[0].replace("\n", " "), **r[1].to_dict()) for r in sel_atlas]).to_csv(src_dir / "Fig2B_failure_mode_atlas.tsv", sep="\t", index=False)

    # Panel C: Pre-Execution Matched Dev Parity (C1SMOKE_B000, n=10)
    ax = axes[2]
    sm = nb32["matched_dev_C1SMOKE_B000_n10_with_dev_gt"]
    xm = np.arange(2)
    ax.bar(xm - 0.18, [sm["tf_mean_dev_SP50"], sm["tf_mean_dev_pearson"]], width=0.34, color="#0ea5e9", label="Transformers BF16 (n=10)")
    ax.bar(xm + 0.18, [sm["vllm_mean_dev_SP50"], sm["vllm_mean_dev_pearson"]], width=0.34, color="#8b5cf6", label="vLLM BF16 (n=10)")
    ax.axhline(sm["ref_R5_mean_dev_pearson"], color="#475569", ls="--", lw=1.2, label=f"Matched R5 Ref r ({sm['ref_R5_mean_dev_pearson']:.3f})")
    ax.set_xticks(xm)
    ax.set_xticklabels(["Dev SP@50\n(10 Matched Prompts)", "Dev Official Pearson r\n(10 Matched Prompts)"], fontsize=7.8)
    ax.set_ylabel("Mean Score")
    ax.set_title(f"C. Matched Dev Parity (EOS: TF {sm['tf_eos']}/10 vs vLLM {sm['vllm_eos']}/10)")
    ax.legend(fontsize=7.0, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)
    df_s4.to_csv(src_dir / "Fig2C_matched_dev_parity_n10.tsv", sep="\t", index=False)

    fig.suptitle("Figure 2. Post-Confirmatory Inference-Engine Audit (Nonrandom Split Disclosure) & Failure-Mode Atlas", fontsize=10.8, fontweight="bold")
    _save_fig(fig, fig_dir, "Fig2_Engine_Confounding_and_Failure_Atlas", artifact_dir)

    # =========================================================================
    # MAIN FIGURE 3: Disaggregated Stress Curves & Robustness (Panel-Complete Source Data)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0), constrained_layout=True)
    df_sc = pd.DataFrame(nb35["disaggregated_stress_curve_R0_to_R5"])
    lvls = ["R0", "R1", "R2", "R3", "R4", "R5"]

    ax = axes[0]
    styles = [
        ("D03_GSE273677", "D03 Beta Line [TF, n=22]", "#1d4ed8"),
        ("D02_GSE327644", "D02 Mac [vLLM, n=50]", "#0f766e"),
        ("D01_GSE314342", "D01 T Cell [vLLM, n=28]", "#7c3aed"),
    ]
    for ds_k, lbl, col in styles:
        sub = df_sc[df_sc["cohort_scope"] == ds_k].set_index("reference_level").loc[lvls]
        ax.plot(lvls, sub["ref_only_clipped_r"], "o-", lw=2.0, color=col, label=f"{lbl} Ref")
        ax.plot(lvls, sub["cellgemma_official_floorON_r"], "s--", lw=1.6, alpha=0.78, color=col, label=f"{lbl} CG")
    ax.axhline(0, color="#64748b", lw=0.7)
    ax.set_ylabel("Mean Pearson r vs Observed Δ")
    ax.set_title("A. Secondary Stress Curves: Disaggregated (R0 → R5)")
    ax.legend(fontsize=6.4, ncol=2, frameon=True, loc="upper left")
    ax.grid(True, ls="--", alpha=0.35)
    df_sc.to_csv(src_dir / "Fig3A_disaggregated_gpu_stress_curves.tsv", sep="\t", index=False)

    ax = axes[1]
    nest = sc["cpu_nested_reference_curves_20repeats"]
    lvls_n = ["R1", "R2", "R3", "R4", "R5"]
    sd_3b = []
    for nk, lbl, col in [
        ("D03_GSE273677", "D03 EndoC-βH1", "#1d4ed8"),
        ("D02_GSE327644_Ctrl", "D02 Mac Ctrl", "#0f766e"),
        ("D02_GSE327644_LPS", "D02 Mac LPS", "#14b8a6"),
        ("D01_GSE314342_D3", "D01 T-Cell D3", "#7c3aed"),
        ("D01_GSE314342_D4", "D01 T-Cell D4", "#a855f7"),
    ]:
        rows_n = {r["reference_level"]: r for r in nest[nk]}
        mu = np.array([rows_n[l]["pearson_mean_across_repeats"] for l in lvls_n])
        sd = np.array([rows_n[l]["pearson_sd_across_repeats"] for l in lvls_n])
        ax.plot(lvls_n, mu, "o-", lw=2.0, color=col, label=lbl)
        ax.fill_between(lvls_n, mu - sd, mu + sd, color=col, alpha=0.14)
        for l in lvls_n:
            sd_3b.append({"Cohort": nk, **rows_n[l]})
    ax.set_ylabel("Reference-Only Pearson r (Mean ± SD, 20 Draws)")
    ax.set_title("B. Strictly Nested 20-Repeat CPU Reference Curves")
    ax.legend(fontsize=7.1, frameon=True)
    ax.grid(True, ls="--", alpha=0.35)
    pd.DataFrame(sd_3b).to_csv(src_dir / "Fig3B_nested_cpu_reference_curves.tsv", sep="\t", index=False)

    ax = axes[2]
    rob = nb35["core_cohort_robustness_sensitivities"]
    cohs_r = ["D03", "D01", "D02_Pooled"]
    xr = np.arange(len(cohs_r))
    w3 = 0.24
    ax.bar(xr - w3, [rob[k]["conflict_and_550floor_sensitivity"]["first_emitted"]["SP50"] for k in cohs_r], width=w3, color="#dc2626", label="First-Emitted (Primary)")
    ax.bar(xr, [rob[k]["conflict_and_550floor_sensitivity"]["drop_contradictions"]["SP50"] for k in cohs_r], width=w3, color="#f97316", label="Drop Contradictions")
    ax.bar(xr + w3, [rob[k]["conflict_and_550floor_sensitivity"]["last_emitted"]["SP50"] for k in cohs_r], width=w3, color="#fbbf24", label="Last-Emitted")
    ax.set_xticks(xr)
    ax.set_xticklabels(["D03 Beta Line", "D01 CD4+ T Cell", "D02 Mac Pooled"], fontsize=7.8)
    ax.set_ylabel("CellGemma R5 Signed Precision@50")
    ax.set_title("C. Sensitivity: Contradiction Resolution (NB35)")
    ax.legend(fontsize=7.1, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)
    pd.DataFrame(s7_rows).to_csv(src_dir / "Fig3C_contradiction_and_floor_sensitivity.tsv", sep="\t", index=False)

    fig.suptitle("Figure 3. Secondary Reference-Budget Dependence Stress Curves & Parser/Decoder Sensitivity Audits", fontsize=10.8, fontweight="bold")
    _save_fig(fig, fig_dir, "Fig3_Reference_Dependence_and_Robustness", artifact_dir)

    # =========================================================================
    # MAIN FIGURE 4: PIE Native-Scale Dissociation & STATE Audit (Neutral A9 Labels)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0), constrained_layout=True)

    ax = axes[0]
    p_cohs = [
        ("D03 Beta Line\n(prev 0.91%)", sc["cohorts"]["D03_GSE273677"]["pie_native_scale_audit"]["de_identification_auprc_vs_prevalence_and_baselines"]),
        ("D01 CD4+ T Cell\n(prev 1.49%)", sc["cohorts"]["D01_GSE314342_TrackS4b"]["pie_native_scale_audit"]["de_identification_auprc_vs_prevalence_and_baselines"]),
        ("D02 Mac Pooled\n(prev 0.27%)", sc["cohorts"]["D02_GSE327644_CrossModality_KO"]["Pooled_TargetClustered"]["pie_native_scale_audit"]["de_identification_auprc_vs_prevalence_and_baselines"]),
    ]
    xp = np.arange(len(p_cohs))
    w4 = 0.19
    ax.bar(xp - 1.5*w4, [c[1]["PIE_p_de_auprc_fold_over_prevalence"] for c in p_cohs], width=w4, color="#f59e0b", label="PIE p_de head")
    ax.bar(xp - 0.5*w4, [c[1]["PIE_abs_delta_p_auprc_fold_over_prevalence"] for c in p_cohs], width=w4, color="#10b981", label="PIE |delta_p| head")
    ax.bar(xp + 0.5*w4, [c[1]["B02_native_mpc_abs_delta_auprc_fold_over_prevalence"] for c in p_cohs], width=w4, color="#94a3b8", label="B02 Native-mpc R0")
    ax.bar(xp + 1.5*w4, [c[1]["B05_Ridge_mpc_abs_delta_auprc_fold_over_prevalence"] for c in p_cohs], width=w4, color="#1d4ed8", label="B05 Ridge R5 (mpc)")
    ax.axhline(1.0, color="#334155", ls=":", lw=1.0, label="Chance (1.0x prev.)")
    ax.set_xticks(xp)
    ax.set_xticklabels([c[0] for c in p_cohs], fontsize=7.6)
    ax.set_ylabel("DE Identification AUPRC / Prevalence (Fold)")
    ax.set_title("A. Secondary Family B: PIE |delta_p| vs p_de DE AUPRC")
    ax.legend(fontsize=6.8, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)
    pd.DataFrame([{"Cohort": c[0].replace("\n", " "), **c[1]} for c in p_cohs]).to_csv(src_dir / "Fig4A_pie_de_auprc_fold_enrichment.tsv", sep="\t", index=False)

    ax = axes[1]
    sd_4b = []
    for ck, lbl, col in [("D03", "D03 Beta Line", "#1d4ed8"), ("D01", "D01 CD4+ T Cell", "#7c3aed"), ("D02_Pooled", "D02 Mac Pooled", "#0f766e")]:
        dec_df = pd.DataFrame(nb36["pie_deep_audit"][ck]["expression_decile_audit"])
        ax.plot(dec_df["decile"], 100 * dec_df["frac_abs_lfc_gt5"], "o-", lw=2.0, color=col, label=lbl)
        dec_df.insert(0, "Cohort", ck)
        sd_4b.append(dec_df)
    ax.set_ylabel("Genes with |lfc_pred| > 5 (%)")
    ax.set_xlabel("Baseline Expression Decile (Lowest D1 → Highest D10)")
    ax.set_title("B. Exploratory: PIE Extreme LFC in Low-Expr Deciles")
    ax.legend(fontsize=7.2, frameon=True)
    ax.grid(True, ls="--", alpha=0.35)
    pd.concat(sd_4b, ignore_index=True).to_csv(src_dir / "Fig4B_pie_expression_decile_audit.tsv", sep="\t", index=False)

    ax = axes[2]
    st_cohs = [
        ("D03 Beta Line\n(3/22 sup.)", sc["cohorts"]["D03_GSE273677"]["state_task_eligible_audit"]),
        ("D02 Mac Pooled\n(24/167 sup.)", sc["cohorts"]["D02_GSE327644_CrossModality_KO"]["Pooled_TargetClustered"]["state_task_eligible_audit"]),
        ("D01 CD4+ T Cell\n(1/60 sup.)", sc["cohorts"]["D01_GSE314342_TrackS4b"]["state_task_eligible_audit"]),
    ]
    xs = np.arange(len(st_cohs))
    ax.bar(xs - 1.5*w4, [c[1]["STATE_ST_SE"]["pearson_mean"] for c in st_cohs], width=w4, color="#7c3aed", label="STATE ST-SE")
    ax.bar(xs - 0.5*w4, [c[1]["STATE_ST_HVG"]["pearson_mean"] for c in st_cohs], width=w4, color="#c4b5fd", label="STATE ST-HVG")
    ax.bar(xs + 0.5*w4, [c[1]["STATE_ST_SE"]["b02_r0_on_same_hvgs_mean"] for c in st_cohs], width=w4, color="#94a3b8", label="B02 Ext R0 (Same HVGs)")
    ax.bar(xs + 1.5*w4, [c[1]["STATE_ST_SE"]["b03_r5_on_same_hvgs_mean"] for c in st_cohs], width=w4, color="#1d4ed8", label="B03 Context R5 (Same HVGs)")
    ax.set_xticks(xs)
    ax.set_xticklabels([c[0] for c in st_cohs], fontsize=7.6)
    ax.set_ylabel("Mean Pearson r (Shared ~1,835–1,904 HVGs)")
    ax.set_title("C. Secondary Family B: STATE Supported Subset (28/249)")
    ax.legend(fontsize=6.8, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)
    pd.DataFrame([
        {
            "Cohort": c[0].replace("\n", " "),
            "STATE_ST_SE_r": c[1]["STATE_ST_SE"]["pearson_mean"],
            "STATE_ST_HVG_r": c[1]["STATE_ST_HVG"]["pearson_mean"],
            "B02_R0_same_hvgs_r": c[1]["STATE_ST_SE"]["b02_r0_on_same_hvgs_mean"],
            "B03_R5_same_hvgs_r": c[1]["STATE_ST_SE"]["b03_r5_on_same_hvgs_mean"],
        }
        for c in st_cohs
    ]).to_csv(src_dir / "Fig4C_state_closed_vocab_audit.tsv", sep="\t", index=False)

    fig.suptitle("Figure 4. Secondary Cross-Architecture Comparator Audit — PIE Native-Scale Dissociation & STATE Coverage", fontsize=10.8, fontweight="bold")
    _save_fig(fig, fig_dir, "Fig4_PIE_NativeScale_and_STATE_Audit", artifact_dir)

    # =========================================================================
    # MAIN FIGURE 5 (UPDATED per A3, A4, A6): Cluster-Aware Exploratory Pathways,
    # Shuffled Controls & Operational Target-Group Stratification
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.1), constrained_layout=True)

    # Panel A (UPDATED per A3/A4): Target-Cluster-Aware MSigDB Hallmark v2024.1 (Exploratory)
    ax = axes[0]
    pw_c = a3["cohorts"]
    cohs_p = [("D03", "D03 Beta Line\n(C=22)"), ("D01", "D01 T Cell\n(C=60×4)"), ("D02_Pooled", "D02 Mac Pooled\n(C=167×2)")]
    xh = np.arange(len(cohs_p))
    w4 = 0.19
    b5_h = [pw_c[k]["B05_Ridge_R5_pb"]["mean_hallmark_r"] or 0.0 for k, _ in cohs_p]
    b5_r = [pw_c[k]["B05_Ridge_R5_pb"]["mean_matched_random_r"] or 0.0 for k, _ in cohs_p]
    cg_h = [pw_c[k]["CellGemma_R5_official_pb"]["mean_hallmark_r"] or 0.0 for k, _ in cohs_p]
    pi_h = [pw_c[k]["PIE_delta_p_clipped_mpc"]["mean_hallmark_r"] or 0.0 for k, _ in cohs_p]
    pi_sig = [pw_c[k]["PIE_delta_p_clipped_mpc"]["n_fdr05_positive"] for k, _ in cohs_p]
    pi_and_rand = [pw_c[k]["PIE_delta_p_clipped_mpc"]["n_fdr05_positive_and_exceed_rand_p95"] for k, _ in cohs_p]
    ax.bar(xh - 1.5*w4, b5_h, width=w4, color="#1d4ed8", label="B05 Ridge (pb, Hallmark)")
    ax.bar(xh - 0.5*w4, b5_r, width=w4, color="#93c5fd", label="B05 Ridge (Matched Rand.)")
    ax.bar(xh + 0.5*w4, cg_h, width=w4, color="#dc2626", label="CellGemma R5 (pb, Hallmark)")
    ax.bar(xh + 1.5*w4, pi_h, width=w4, color="#10b981", label="PIE delta_p (mpc, Hallmark)")
    # Annotate cluster-aware BH-FDR count on D02 PIE bar
    ax.text(2 + 1.5*w4, pi_h[2] + 0.008, f"cl-FDR<0.05:\n{pi_sig[2]}/50 ({pi_and_rand[2]}>r95)", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#065f46")
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_ylim(-0.105, 0.255)
    ax.set_xticks(xh)
    ax.set_xticklabels([lbl for _, lbl in cohs_p], fontsize=7.6)
    ax.set_ylabel("Mean Cross-Condition Pathway Correlation r")
    ax.set_title("A. Exploratory: Cluster-Aware Hallmark v2024.1 (NB41)")
    ax.legend(fontsize=6.6, frameon=True, loc="upper right")
    ax.grid(axis="y", ls="--", alpha=0.35)
    df_s11.to_csv(src_dir / "Fig5A_cluster_aware_hallmark_pathways.tsv", sep="\t", index=False)

    # Panel B: Secondary Layer 4 Dev-Calibrated CellGemma vs Magnitude-Calibrated Shuffled Control
    ax = axes[1]
    l4_cohs = [
        ("D03 Beta Line\n(perm p=0.23)", sc["cohorts"]["D03_GSE273677"]["layer4_secondary_continuous"]),
        ("D01 CD4+ T Cell\n(perm p=0.11)", sc["cohorts"]["D01_GSE314342_TrackS4b"]["layer4_secondary_continuous"]),
        ("D02 Mac Pooled\n(perm p=0.94)", sc["cohorts"]["D02_GSE327644_CrossModality_KO"]["Pooled_TargetClustered"]["layer4_secondary_continuous"]),
    ]
    xl = np.arange(len(l4_cohs))
    ax.bar(xl - 0.18, [c[1]["CellGemma_R5_dev_calibrated_TrackB"]["pearson_all_mean"] for c in l4_cohs], width=0.34, color="#dc2626", label="CellGemma R5 (Dev-Cal.)")
    ax.bar(xl + 0.18, [c[1]["Control_Calibrated_Shuffled_Layer4_Only"]["pearson_all_mean"] for c in l4_cohs], width=0.34, color="#94a3b8", label="Calibrated Shuffled Control")
    ax.set_xticks(xl)
    ax.set_xticklabels([c[0] for c in l4_cohs], fontsize=7.6)
    ax.set_ylabel("Mean Full-Transcriptome Pearson r")
    ax.set_title("B. Secondary Layer 4: Dev-Cal. CG vs Shuffled Control")
    ax.legend(fontsize=7.1, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)
    pd.DataFrame([
        {
            "Cohort": c[0].replace("\n", " "),
            "CellGemma_R5_DevCal_r": c[1]["CellGemma_R5_dev_calibrated_TrackB"]["pearson_all_mean"],
            "Calibrated_Shuffled_Control_r": c[1]["Control_Calibrated_Shuffled_Layer4_Only"]["pearson_all_mean"],
        }
        for c in l4_cohs
    ]).to_csv(src_dir / "Fig5B_dev_calibrated_vs_shuffled_control.tsv", sep="\t", index=False)

    # Panel C (UPDATED per A6): Strictly Operational Target-Group Stratification (NO "Conserved/Lineage" labels!)
    ax = axes[2]
    st_a6 = a6["strata"]
    op_keys = [
        ("D03_RQC_library_targets", "D03 RQC\nLibrary (n=9)"),
        ("D03_GWAS_library_targets", "D03 GWAS\nLibrary (n=13)"),
        ("D02_STATE_supported_targets", "D02 STATE-\nSup. (n=48)"),
        ("D02_STATE_unsupported_targets", "D02 STATE-\nUnsup. (n=286)"),
    ]
    h4_vals = [float(st_a6[k]["PIE_abs_delta_p_auprc"]) for k, _ in op_keys]
    ax.bar(np.arange(4), h4_vals, width=0.52, color=["#059669", "#6ee7b7", "#0f766e", "#99f6e4"])
    for xi, v in enumerate(h4_vals):
        ax.text(xi, v + 0.004, f"{v:.3f}", ha="center", fontsize=7.4, fontweight="bold")
    ax.set_ylim(0, 0.225)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels([lbl for _, lbl in op_keys], fontsize=7.3)
    ax.set_ylabel("PIE |delta_p| Prospective DE AUPRC")
    ax.set_title("C. Exploratory: Operational Target Strata (NB41)")
    ax.grid(axis="y", ls="--", alpha=0.35)
    pd.DataFrame([
        {
            "Operational_Stratum": k,
            "Cohort": st_a6[k]["cohort"],
            "n_pairs": st_a6[k]["n_pairs"],
            "PIE_abs_delta_p_auprc": st_a6[k]["PIE_abs_delta_p_auprc"],
            "PIE_p_de_auprc": st_a6[k]["PIE_p_de_auprc"],
            "PIE_cond_DE_spearman": st_a6[k]["PIE_cond_DE_spearman"],
            "Operational_Definition": st_a6[k]["operational_definition"],
        }
        for k, _ in op_keys
    ]).to_csv(src_dir / "Fig5C_operational_target_strata.tsv", sep="\t", index=False)

    fig.suptitle("Figure 5. Exploratory Cluster-Aware Pathway Fidelity, Shuffled Controls & Operational Target Stratification", fontsize=10.8, fontweight="bold")
    _save_fig(fig, fig_dir, "Fig5_Biological_Pathways_and_H4_Stratification", artifact_dir)

    # Record complete v1.5 -> v1.6 Change Log (Section B)
    changelog = """# Publication Assets Change Log: v1.5 -> v1.6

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
"""
    (pub_dir / "CHANGE_LOG_v1_5_to_v1_6.md").write_text(changelog, encoding="utf-8")

    manifest = {
        "version": "1.6",
        "v1_5_archive_preserved": (pub_dir / "v1_5_archive" / "figures").exists(),
        "figures_png": sorted(p.name for p in fig_dir.glob("*.png")),
        "figures_pdf": sorted(p.name for p in fig_dir.glob("*.pdf")),
        "supplementary_tables": sorted(p.name for p in tbl_dir.glob("*.tsv")),
        "source_data": sorted(p.name for p in src_dir.glob("*.tsv")),
    }
    (pub_dir / "nb39_publication_assets_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[NB39 v1.6] GENERATED {len(manifest['figures_png'])} Main Figures (PNG+PDF), "
        f"{len(manifest['supplementary_tables'])} Supplementary Tables (S1-S11), "
        f"{len(manifest['source_data'])} Panel Source Data TSVs (Fig1A-Fig5C) -> {pub_dir}"
    )
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-c-json", type=Path, default=Path("CellPerturb-Audit/09_analysis/stage_c_confirmatory_results/stage_c_confirmatory_results_v1_4.json"))
    ap.add_argument("--stage-d-dir", type=Path, default=Path("CellPerturb-Audit/09_analysis/stage_d_audit"))
    ap.add_argument("--v16-corr-dir", type=Path, default=Path("CellPerturb-Audit/09_analysis/stage_d_v1_6_corrections"))
    ap.add_argument("--pub-dir", type=Path, default=Path("CellPerturb-Audit/09_analysis/stage_d_publication"))
    ap.add_argument("--artifact-dir", type=Path, default=None)
    args = ap.parse_args()
    generate_publication_assets_v16(args.stage_c_json, args.stage_d_dir, args.v16_corr_dir, args.pub_dir, args.artifact_dir)


if __name__ == "__main__":
    main()
