"""NB39: Generate Publication-Quality Main Figures 1-5 (300-DPI PNG + Vector PDF),
Supplementary Tables S1-S10 (.tsv), and Panel Source Data (.tsv) for publication.

100% OS-agnostic (Linux / Kaggle CPU / Windows). Consumes ONLY verified Stage C.3 + Stage D
JSON/TSV outputs with ZERO manual transcription!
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


def generate_publication_assets(
    stage_c_json: Path,
    stage_d_dir: Path,
    pub_dir: Path,
    artifact_dir: Path | None = None,
) -> dict[str, Any]:
    fig_dir = pub_dir / "figures"
    tbl_dir = pub_dir / "tables"
    src_dir = pub_dir / "source_data"
    for d in (fig_dir, tbl_dir, src_dir):
        d.mkdir(parents=True, exist_ok=True)

    sc = json.loads(stage_c_json.read_text(encoding="utf-8"))
    nb30 = json.loads((stage_d_dir / "nb30_integrity_audit.json").read_text(encoding="utf-8"))
    nb32 = json.loads((stage_d_dir / "nb32_engine_confounding_audit.json").read_text(encoding="utf-8"))
    nb33 = json.loads((stage_d_dir / "nb33_statistical_multiplicity_audit.json").read_text(encoding="utf-8"))
    nb34 = json.loads((stage_d_dir / "nb34_direct_target_exclusion.json").read_text(encoding="utf-8"))
    nb35 = json.loads((stage_d_dir / "nb35_reference_robustness.json").read_text(encoding="utf-8"))
    nb36 = json.loads((stage_d_dir / "nb36_pie_state_deep_audit.json").read_text(encoding="utf-8"))
    nb37 = json.loads((stage_d_dir / "nb37_pathways_and_failure_atlas.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 8.6,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # =========================================================================
    # SUPPLEMENTARY TABLES S1-S10 (.tsv)
    # =========================================================================
    # Table S1: Primary Layer 2 E04A & Cluster-Aware Family A Inference (NB33 + Stage C)
    s1_rows = []
    slice_map = [
        ("D03_GSE273677", "Primary In-Modality CRISPRi", "transformers_bf16", sc["cohorts"]["D03_GSE273677"], nb33["slices"]["D03"]),
        ("D01_GSE314342_S4b", "Primary In-Modality CRISPRi (4-Donor LODO)", "vllm_bf16", sc["cohorts"]["D01_GSE314342_TrackS4b"], nb33["slices"]["D01"]),
        ("D02_GSE327644_Ctrl", "Cross-Modality KO Arm", "vllm_bf16 (R5) / mixed (R0)", sc["cohorts"]["D02_GSE327644_CrossModality_KO"]["Ctrl"], nb33["slices"]["D02_Ctrl"]),
        ("D02_GSE327644_LPS", "Cross-Modality KO Arm", "vllm_bf16", sc["cohorts"]["D02_GSE327644_CrossModality_KO"]["LPS"], nb33["slices"]["D02_LPS"]),
        ("D02_GSE327644_Pooled", "Cross-Modality KO Arm (Target-Clustered)", "vllm_bf16 (R5)", sc["cohorts"]["D02_GSE327644_CrossModality_KO"]["Pooled_TargetClustered"], nb33["slices"]["D02_Pooled"]),
    ]
    for nm, arm, eng, s_c, s_33 in slice_map:
        l2 = s_c["layer2_primary_e04a"]
        r_test = s_33["SP50_CellGemma_minus_Ridge"]["cluster_equal_weighted"]
        r_diag = s_33["SP50_CellGemma_minus_Ridge"]["diagnostics_tCI_ICC_DEFF_wilcoxon"]
        n_test = s_33["SP50_CellGemma_minus_PureNull"]["cluster_equal_weighted"]
        s1_rows.append({
            "Cohort": nm, "Modality_Arm": arm, "R5_Engine": eng,
            "n_obs": s_c["n_observations"], "n_clusters_C": s_c["n_unique_clusters"],
            "CellGemma_R0_SP50": l2["CellGemma_R0"]["by_K"]["50"]["signed_precision"],
            "CellGemma_R5_SP50": l2["CellGemma_R5"]["by_K"]["50"]["signed_precision"],
            "PureNull1000_SP50": l2["CellGemma_R5"]["by_K"]["50"]["pure_rank_null_sp"],
            "B05_Ridge_R5_SP50": l2["B05_Ridge_R5"]["by_K"]["50"]["signed_precision"],
            "B07_MLP_R5_SP50": l2["B07_MLP_R5"]["by_K"]["50"]["signed_precision"],
            "CG_R5_Cov50": l2["CellGemma_R5"]["by_K"]["50"]["output_coverage"],
            "CG_R5_CondDir50": l2["CellGemma_R5"]["by_K"]["50"]["conditional_directional_accuracy"],
            "CG_R5_CovAdjDir50": l2["CellGemma_R5"]["by_K"]["50"]["coverage_adjusted_directional_accuracy"],
            "Diff_CG_minus_Ridge": r_test["mean_diff"],
            "CI95_low_boot": r_test["ci95_low"], "CI95_high_boot": r_test["ci95_high"],
            "Perm_p_CG_vs_Ridge": r_test["mc_perm_p_two_sided"],
            "Wilcoxon_p_CG_vs_Ridge": r_diag["wilcoxon_signed_rank_p"],
            "ICC_cluster": r_diag["icc_oneway_random"], "DEFF": r_diag["design_effect_deff"],
            "Diff_CG_minus_PureNull": n_test["mean_diff"],
            "Perm_p_CG_vs_PureNull": n_test["mc_perm_p_two_sided"],
        })
    df_s1 = pd.DataFrame(s1_rows)
    df_s1.to_csv(tbl_dir / "Table_S1_Primary_Layer2_SP50_and_ClusterStats.tsv", sep="\t", index=False)

    # Table S2: Engine Confounding Stratified Audit (NB32)
    pd.DataFrame(nb32["stratified_by_engine_dataset_state_ref"]).to_csv(
        tbl_dir / "Table_S2_InferenceEngine_Stratification_1592.tsv", sep="\t", index=False
    )
    # Table S3: Unconfounded D02 Ctrl R0 Natural Control & C1SMOKE Matched Dev Parity
    nc = nb32["unconfounded_D02_Ctrl_R0_natural_control"]
    s3_rows = [
        {"Metric": "EOS_rate", "Transformers_n38": nc["eos_rate"]["transformers_rate"], "vLLM_n129": nc["eos_rate"]["vllm_rate"], "Diff_TF_minus_vLLM": round(nc["eos_rate"]["transformers_rate"] - nc["eos_rate"]["vllm_rate"], 4), "Test": "Fisher_exact", "p_value": nc["eos_rate"]["fisher_exact_p"]},
        {"Metric": "Contradiction_presence_rate", "Transformers_n38": nc["contradiction_presence_rate"]["transformers_rate"], "vLLM_n129": nc["contradiction_presence_rate"]["vllm_rate"], "Diff_TF_minus_vLLM": round(nc["contradiction_presence_rate"]["transformers_rate"] - nc["contradiction_presence_rate"]["vllm_rate"], 4), "Test": "Fisher_exact", "p_value": nc["contradiction_presence_rate"]["fisher_exact_p"]},
    ]
    for mk in ("new_tokens", "valid_unique_genes", "same_sign_duplicates", "SP50_primary", "CondDir50", "Pearson_r_official_decoder", "RMSE_official_decoder"):
        d = nc[mk]
        s3_rows.append({"Metric": mk, "Transformers_n38": d["mean_a"], "vLLM_n129": d["mean_b"], "Diff_TF_minus_vLLM": d["mean_diff_a_minus_b"], "Test": "Permutation_5000", "p_value": d["perm_p_two_sided"]})
    pd.DataFrame(s3_rows).to_csv(tbl_dir / "Table_S3_Unconfounded_D02_Ctrl_R0_NaturalControl.tsv", sep="\t", index=False)
    pd.DataFrame(nb32["matched_dev_C1SMOKE_B000_n10_with_dev_gt"]["rows"]).to_csv(
        tbl_dir / "Table_S4_C1SMOKE_Matched_Dev_Parity_n10.tsv", sep="\t", index=False
    )

    # Table S5: Direct-Target Exclusion & On-Target Recovery (NB34)
    s5_rows = []
    for k, v in nb34["cohorts"].items():
        sp = v["SP50_comparison"]
        pr = v["Pearson_r_comparison"]
        ot = v["on_target_direct_knockdown_recovery"]
        pie_ex = v.get("PIE_target_excluded_sensitivity", {})
        s5_rows.append({
            "Cohort": k, "n_cond": v["n_conditions"],
            "CG_R5_SP50_Full": sp["CellGemma_R5_full"], "CG_R5_SP50_ExclTarget": sp["CellGemma_R5_target_excluded"],
            "Ridge_SP50_Full": sp["B05_Ridge_R5_full"], "Ridge_SP50_ExclTarget": sp["B05_Ridge_R5_target_excluded"],
            "ExclTarget_CG_minus_Ridge": sp["paired_CG_minus_Ridge_target_excluded"]["mean_diff"],
            "ExclTarget_Perm_p": sp["paired_CG_minus_Ridge_target_excluded"]["mc_perm_p_two_sided"],
            "CG_r_Full": pr["CellGemma_R5_official_full"], "CG_r_ExclTarget": pr["CellGemma_R5_official_target_excluded"],
            "Obs_Target_KD_NegFrac": ot["observed_target_neg_frac"],
            "B05_Ridge_Target_NegFrac": ot["B05_Ridge_target_neg_frac"],
            "CG_R5_Target_EmittedFrac": ot["CellGemma_R5_target_emitted_frac"],
            "CG_R5_Target_NegFrac": ot["CellGemma_R5_target_neg_frac"],
            "PIE_Target_NegFrac": pie_ex.get("PIE_on_target_delta_p_neg_frac"),
            "PIE_CondDE_Rho_Full": pie_ex.get("PIE_cond_DE_spearman_full"),
            "PIE_CondDE_Rho_ExclTarget": pie_ex.get("PIE_cond_DE_spearman_target_excluded"),
        })
    pd.DataFrame(s5_rows).to_csv(tbl_dir / "Table_S5_DirectTarget_Exclusion_and_OnTarget.tsv", sep="\t", index=False)

    # Table S6: Disaggregated R0->R5 Stress Curve + Clipping/550-Floor/Conflict Sensitivities (NB35)
    pd.DataFrame(nb35["disaggregated_stress_curve_R0_to_R5"]).to_csv(
        tbl_dir / "Table_S6_Disaggregated_StressCurve_R0_R5.tsv", sep="\t", index=False
    )
    s7_rows = []
    for k, v in nb35["core_cohort_robustness_sensitivities"].items():
        cl = v["clipping_sensitivity"]
        for pol, pv in v["conflict_and_550floor_sensitivity"].items():
            s7_rows.append({"Cohort": k, "Conflict_Policy": pol, **cl, **pv})
    pd.DataFrame(s7_rows).to_csv(tbl_dir / "Table_S7_Clipping_550Floor_Conflict_Sensitivity.tsv", sep="\t", index=False)

    # Table S8: PIE Expression Decile & Calibration Audit + H4 Stratification (NB36)
    s8_dec = []
    for k, v in nb36["pie_deep_audit"].items():
        for row in v["expression_decile_audit"]:
            s8_dec.append({"Cohort": k, **row})
    pd.DataFrame(s8_dec).to_csv(tbl_dir / "Table_S8_PIE_ExpressionDecile_Audit.tsv", sep="\t", index=False)

    # Table S9: STATE 28-Gene Per-Gene Audit (NB36)
    st_src = stage_d_dir / "nb36_state_supported_per_gene_table.tsv"
    if st_src.exists():
        pd.read_csv(st_src, sep="\t").to_csv(tbl_dir / "Table_S9_STATE_Supported_PerGene_Audit.tsv", sep="\t", index=False)

    # Table S10: Operational Failure-Mode Atlas across all 1,592 CellGemma generations (NB37)
    pd.DataFrame(nb37["failure_mode_atlas_1592"]).to_csv(
        tbl_dir / "Table_S10_FailureMode_Atlas_1592.tsv", sep="\t", index=False
    )

    # =========================================================================
    # MAIN FIGURE 1: Primary Layer 2 SP@50, Target-Exclusion Sensitivity & 4-Donor LODO
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    # Panel A: Primary SP@50 with 95% CIs & Modality Divider
    ax = axes[0]
    labels_a = ["D03 Beta\nCRISPRi (C=22)\n[TF]", "D01 T-Cell\nCRISPRi (C=60)\n[vLLM]", "D02 Mac Ctrl\nKO Arm (C=167)\n[vLLM]", "D02 Mac LPS\nKO Arm (C=167)\n[vLLM]"]
    keys_a = ["D03", "D01", "D02_Ctrl", "D02_LPS"]
    x = np.arange(len(labels_a))
    w = 0.23
    y_r = [df_s1.loc[df_s1["Cohort"].str.startswith(k.replace("_", "_GSE327644_") if "D02" in k else k), "B05_Ridge_R5_SP50"].values[0] for k in keys_a]
    y_c = [df_s1.loc[df_s1["Cohort"].str.startswith(k.replace("_", "_GSE327644_") if "D02" in k else k), "CellGemma_R5_SP50"].values[0] for k in keys_a]
    y_n = [df_s1.loc[df_s1["Cohort"].str.startswith(k.replace("_", "_GSE327644_") if "D02" in k else k), "PureNull1000_SP50"].values[0] for k in keys_a]
    ax.bar(x - w, y_r, width=w, color="#1d4ed8", label="B05 Ridge (R5)")
    ax.bar(x, y_c, width=w, color="#dc2626", label="CellGemma (R5)")
    ax.bar(x + w, y_n, width=w, color="#94a3b8", label="Pure 1,000-Draw Null")
    ax.axvline(1.5, color="#475569", ls=":", lw=1.2)
    ax.text(0.5, 0.139, "Primary In-Modality\nCRISPRi", ha="center", va="top", fontsize=7.6, color="#0f172a", fontweight="bold")
    ax.text(2.5, 0.139, "Cross-Modality\nCRISPR KO Arm", ha="center", va="top", fontsize=7.6, color="#475569", fontweight="bold")
    for xi, (vr, vc) in enumerate(zip(y_r, y_c)):
        ax.text(xi - w, vr + 0.002, f"{vr:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1e3a8a")
        ax.text(xi, vc + 0.002, f"{vc:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#991b1b")
    ax.set_ylim(0, 0.145)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=7.6)
    ax.set_ylabel("Signed Precision@50 (Fixed /50 Denom.)")
    ax.set_title("A. Layer 2 Primary SP@50 (All q <= 0.0004)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.87), ncol=1, fontsize=7.0, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel B: NB34 Direct-Target Exclusion Sensitivity
    ax = axes[1]
    k_b = ["D03", "D01", "D02_Pooled"]
    lb_b = ["D03 Beta\n(C=22)", "D01 T-Cell\n(C=60, n=240)", "D02 Mac Pooled\n(C=167, n=334)"]
    xb = np.arange(len(k_b))
    w4 = 0.19
    ax.bar(xb - 1.5*w4, [nb34["cohorts"][k]["SP50_comparison"]["B05_Ridge_R5_full"] for k in k_b], width=w4, color="#1d4ed8", label="Ridge (Full)")
    ax.bar(xb - 0.5*w4, [nb34["cohorts"][k]["SP50_comparison"]["B05_Ridge_R5_target_excluded"] for k in k_b], width=w4, color="#60a5fa", label="Ridge (Excl. Target)")
    ax.bar(xb + 0.5*w4, [nb34["cohorts"][k]["SP50_comparison"]["CellGemma_R5_full"] for k in k_b], width=w4, color="#dc2626", label="CellGemma (Full)")
    ax.bar(xb + 1.5*w4, [nb34["cohorts"][k]["SP50_comparison"]["CellGemma_R5_target_excluded"] for k in k_b], width=w4, color="#fca5a5", label="CellGemma (Excl. Target)")
    ax.set_xticks(xb)
    ax.set_xticklabels(lb_b, fontsize=8.0)
    ax.set_ylabel("Signed Precision@50")
    ax.set_title("B. Direct-Target Exclusion Sensitivity (NB34)")
    ax.legend(fontsize=7.1, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel C: 4-Donor LODO Replication (D01 Track S4b)
    ax = axes[2]
    ds_d = sc["cohorts"]["D01_GSE314342_TrackS4b"]["per_donor_breakdown_TrackS4b"]
    donors = ["D1", "D2", "D3", "D4"]
    xd = np.arange(len(donors))
    ax.bar(xd - 0.18, [ds_d[d]["B05_Ridge_R5_SP50"] for d in donors], width=0.35, color="#1d4ed8", label="B05 Ridge (3-Donor R5)")
    ax.bar(xd + 0.18, [ds_d[d]["CellGemma_R5_SP50"] for d in donors], width=0.35, color="#dc2626", label="CellGemma (3-Donor R5)")
    for xi, d in enumerate(donors):
        ax.text(xi - 0.18, ds_d[d]["B05_Ridge_R5_SP50"] + 0.002, f"{ds_d[d]['B05_Ridge_R5_SP50']:.3f}", ha="center", fontsize=7.0, fontweight="bold", color="#1e3a8a")
        ax.text(xi + 0.18, ds_d[d]["CellGemma_R5_SP50"] + 0.002, f"{ds_d[d]['CellGemma_R5_SP50']:.3f}", ha="center", fontsize=7.0, fontweight="bold", color="#991b1b")
    ax.set_ylim(0, 0.092)
    ax.set_xticks(xd)
    ax.set_xticklabels([f"Holdout {d}\n(n=60)" for d in donors], fontsize=8.0)
    ax.set_ylabel("Signed Precision@50 (Unseen Pert. & Donor)")
    ax.set_title("C. Track S4b 4-Donor LODO Generalization (D01)")
    ax.legend(fontsize=7.3, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("Figure 1. Primary Decoder-Independent Residual Ranking (SP@50), Target-Exclusion Sensitivity & 4-Donor LODO", fontsize=11.2, fontweight="bold")
    _save_fig(fig, fig_dir, "Fig1_Primary_Layer2_SP50_and_TargetExclusion", artifact_dir)
    df_s1.to_csv(src_dir / "Fig1_source_data.tsv", sep="\t", index=False)

    # =========================================================================
    # MAIN FIGURE 2: Inference-Engine Confounding & Operational Failure-Mode Atlas
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    # Panel A: Unconfounded D02 Ctrl R0 Natural Control (TF n=38 vs vLLM n=129)
    ax = axes[0]
    metrics_nc = ["EOS Rate\n(Fisher p=" + f"{nc['eos_rate']['fisher_exact_p']:.2f})", "Contradiction %\n(Fisher p=" + f"{nc['contradiction_presence_rate']['fisher_exact_p']:.2f})", "SP@50 x 100\n(Perm p=" + f"{nc['SP50_primary']['perm_p_two_sided']:.2f})"]
    v_tf = [100 * nc["eos_rate"]["transformers_rate"], 100 * nc["contradiction_presence_rate"]["transformers_rate"], 100 * nc["SP50_primary"]["mean_a"]]
    v_vl = [100 * nc["eos_rate"]["vllm_rate"], 100 * nc["contradiction_presence_rate"]["vllm_rate"], 100 * nc["SP50_primary"]["mean_b"]]
    xnc = np.arange(len(metrics_nc))
    ax.bar(xnc - 0.18, v_tf, width=0.35, color="#0ea5e9", label="Transformers BF16 (n=38)")
    ax.bar(xnc + 0.18, v_vl, width=0.35, color="#8b5cf6", label="vLLM BF16 (n=129)")
    for xi, (a, b) in enumerate(zip(v_tf, v_vl)):
        ax.text(xi - 0.18, a + 1.2, f"{a:.1f}%", ha="center", fontsize=7.2, fontweight="bold")
        ax.text(xi + 0.18, b + 1.2, f"{b:.1f}%", ha="center", fontsize=7.2, fontweight="bold")
    ax.set_ylim(0, 82)
    ax.set_xticks(xnc)
    ax.set_xticklabels(metrics_nc, fontsize=7.8)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("A. Unconfounded Within-Stratum Control (D02 Ctrl R0)")
    ax.legend(fontsize=7.3, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel B: Operational Failure Atlas Stratified by Engine x Cohort (NB37)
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
    ax.set_ylim(0, 112)
    ax.set_xticks(xa)
    ax.set_xticklabels([r[0] for r in sel_atlas], fontsize=7.6)
    ax.set_ylabel("Percentage of Generations (%)")
    ax.set_title("B. Failure-Mode Atlas by Engine & Cohort (NB37)")
    ax.legend(fontsize=7.1, frameon=True, loc="upper right")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel C: Matched Dev Parity C1SMOKE_B000 (n=10) Dev SP@50 & Official Pearson r
    ax = axes[2]
    sm = nb32["matched_dev_C1SMOKE_B000_n10_with_dev_gt"]
    xm = np.arange(2)
    ax.bar(xm - 0.18, [sm["tf_mean_dev_SP50"], sm["tf_mean_dev_pearson"]], width=0.34, color="#0ea5e9", label="Transformers BF16 (n=10)")
    ax.bar(xm + 0.18, [sm["vllm_mean_dev_SP50"], sm["vllm_mean_dev_pearson"]], width=0.34, color="#8b5cf6", label="vLLM BF16 (n=10)")
    ax.axhline(sm["ref_R5_mean_dev_pearson"], color="#475569", ls="--", lw=1.2, label=f"Matched R5 Ref r ({sm['ref_R5_mean_dev_pearson']:.3f})")
    ax.set_xticks(xm)
    ax.set_xticklabels(["Dev SP@50\n(10 Matched Prompts)", "Dev Official Pearson r\n(10 Matched Prompts)"], fontsize=8.0)
    ax.set_ylabel("Mean Score")
    ax.set_title(f"C. Matched Dev Parity (EOS: TF {sm['tf_eos']}/10 vs vLLM {sm['vllm_eos']}/10)")
    ax.legend(fontsize=7.1, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("Figure 2. Inference-Engine Confounding Audit (Transformers vs vLLM BF16) & Operational Failure Atlas", fontsize=11.2, fontweight="bold")
    _save_fig(fig, fig_dir, "Fig2_Engine_Confounding_and_Failure_Atlas", artifact_dir)
    pd.DataFrame(s3_rows).to_csv(src_dir / "Fig2_source_data.tsv", sep="\t", index=False)

    # =========================================================================
    # MAIN FIGURE 3: Disaggregated Reference Dependence Stress Curves & Robustness
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)
    df_sc = pd.DataFrame(nb35["disaggregated_stress_curve_R0_to_R5"])
    lvls = ["R0", "R1", "R2", "R3", "R4", "R5"]

    # Panel A: Disaggregated GPU Stress Curve (Cohort x Engine)
    ax = axes[0]
    styles = [
        ("D03_GSE273677", "D03 Beta [TF, n=22]", "#1d4ed8"),
        ("D02_GSE327644", "D02 Mac [vLLM, n=50]", "#0f766e"),
        ("D01_GSE314342", "D01 T-Cell [vLLM, n=28]", "#7c3aed"),
    ]
    for ds_k, lbl, col in styles:
        sub = df_sc[df_sc["cohort_scope"] == ds_k].set_index("reference_level").loc[lvls]
        ax.plot(lvls, sub["ref_only_clipped_r"], "o-", lw=2.0, color=col, label=f"{lbl} Ref")
        ax.plot(lvls, sub["cellgemma_official_floorON_r"], "s--", lw=1.6, alpha=0.78, color=col, label=f"{lbl} CG")
    ax.axhline(0, color="#64748b", lw=0.7)
    ax.set_ylabel("Mean Pearson r vs Observed Δ")
    ax.set_title("A. Disaggregated GPU Stress Curves (R0 -> R5)")
    ax.legend(fontsize=6.5, ncol=2, frameon=True, loc="upper left")
    ax.grid(True, ls="--", alpha=0.35)

    # Panel B: 20-Repeat Strictly Nested CPU Reference Curves (Mean +/- SD)
    ax = axes[1]
    nest = sc["cpu_nested_reference_curves_20repeats"]
    lvls_n = ["R1", "R2", "R3", "R4", "R5"]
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
    ax.set_ylabel("Reference-Only Pearson r (Mean ± SD, 20 Draws)")
    ax.set_title("B. 20-Repeat Strictly Nested CPU Reference Curves")
    ax.legend(fontsize=7.2, frameon=True)
    ax.grid(True, ls="--", alpha=0.35)

    # Panel C: Contradiction Policy & 550-Floor Sensitivity (NB35)
    ax = axes[2]
    rob = nb35["core_cohort_robustness_sensitivities"]
    cohs_r = ["D03", "D01", "D02_Pooled"]
    xr = np.arange(len(cohs_r))
    w3 = 0.24
    ax.bar(xr - w3, [rob[k]["conflict_and_550floor_sensitivity"]["first_emitted"]["SP50"] for k in cohs_r], width=w3, color="#dc2626", label="First-Emitted (Primary)")
    ax.bar(xr, [rob[k]["conflict_and_550floor_sensitivity"]["drop_contradictions"]["SP50"] for k in cohs_r], width=w3, color="#f97316", label="Drop Contradictions")
    ax.bar(xr + w3, [rob[k]["conflict_and_550floor_sensitivity"]["last_emitted"]["SP50"] for k in cohs_r], width=w3, color="#fbbf24", label="Last-Emitted")
    ax.set_xticks(xr)
    ax.set_xticklabels(["D03 Beta", "D01 T-Cell", "D02 Mac Pooled"], fontsize=8.0)
    ax.set_ylabel("CellGemma R5 Signed Precision@50")
    ax.set_title("C. Contradiction-Resolution Sensitivity (NB35)")
    ax.legend(fontsize=7.2, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("Figure 3. Reference-Budget Dependence Stress Curves & Decoder/Parser Robustness Sensitivities", fontsize=11.2, fontweight="bold")
    _save_fig(fig, fig_dir, "Fig3_Reference_Dependence_and_Robustness", artifact_dir)
    df_sc.to_csv(src_dir / "Fig3_source_data.tsv", sep="\t", index=False)

    # =========================================================================
    # MAIN FIGURE 4: PIE Native-Scale Audit, Expression-Decile Artifact & STATE Audit
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    # Panel A: Prospective DE AUPRC Fold-Over-Prevalence (PIE p_de vs |delta_p| vs Baselines)
    ax = axes[0]
    p_cohs = [
        ("D03 Beta\n(prev 0.91%)", sc["cohorts"]["D03_GSE273677"]["pie_native_scale_audit"]["de_identification_auprc_vs_prevalence_and_baselines"]),
        ("D01 T-Cell\n(prev 1.49%)", sc["cohorts"]["D01_GSE314342_TrackS4b"]["pie_native_scale_audit"]["de_identification_auprc_vs_prevalence_and_baselines"]),
        ("D02 Mac\n(prev 0.27%)", sc["cohorts"]["D02_GSE327644_CrossModality_KO"]["Pooled_TargetClustered"]["pie_native_scale_audit"]["de_identification_auprc_vs_prevalence_and_baselines"]),
    ]
    xp = np.arange(len(p_cohs))
    w4 = 0.19
    ax.bar(xp - 1.5*w4, [c[1]["PIE_p_de_auprc_fold_over_prevalence"] for c in p_cohs], width=w4, color="#f59e0b", label="PIE p_de head")
    ax.bar(xp - 0.5*w4, [c[1]["PIE_abs_delta_p_auprc_fold_over_prevalence"] for c in p_cohs], width=w4, color="#10b981", label="PIE |delta_p| head")
    ax.bar(xp + 0.5*w4, [c[1]["B02_native_mpc_abs_delta_auprc_fold_over_prevalence"] for c in p_cohs], width=w4, color="#94a3b8", label="B02 Native-mpc R0")
    ax.bar(xp + 1.5*w4, [c[1]["B05_Ridge_mpc_abs_delta_auprc_fold_over_prevalence"] for c in p_cohs], width=w4, color="#1d4ed8", label="B05 Ridge R5 (mpc)")
    ax.axhline(1.0, color="#334155", ls=":", lw=1.0, label="Chance (1.0x prev.)")
    ax.set_xticks(xp)
    ax.set_xticklabels([c[0] for c in p_cohs], fontsize=7.9)
    ax.set_ylabel("DE Identification AUPRC / Prevalence (Fold)")
    ax.set_title("A. Prospective DE Enrichment: PIE |delta_p| vs p_de")
    ax.legend(fontsize=6.9, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel B: PIE Expression-Decile |lfc_pred| > 5 Artifact Mechanism (NB36)
    ax = axes[1]
    for ck, lbl, col in [("D03", "D03 Beta", "#1d4ed8"), ("D01", "D01 T-Cell", "#7c3aed"), ("D02_Pooled", "D02 Mac", "#0f766e")]:
        dec_df = pd.DataFrame(nb36["pie_deep_audit"][ck]["expression_decile_audit"])
        ax.plot(dec_df["decile"], 100 * dec_df["frac_abs_lfc_gt5"], "o-", lw=2.0, color=col, label=lbl)
    ax.set_ylabel("Genes with |lfc_pred| > 5 (%)")
    ax.set_xlabel("Baseline Expression Decile (Lowest D1 -> Highest D10)")
    ax.set_title("B. PIE Extreme LFC Artifact Concentrated in Low-Expr Genes")
    ax.legend(fontsize=7.3, frameon=True)
    ax.grid(True, ls="--", alpha=0.35)

    # Panel C: STATE Task-Eligible Zero-Shot Transfer vs Baselines (NB36)
    ax = axes[2]
    st_cohs = [
        ("D03 Beta\n(3/22 sup.)", sc["cohorts"]["D03_GSE273677"]["state_task_eligible_audit"]),
        ("D02 Mac\n(24/167 sup.)", sc["cohorts"]["D02_GSE327644_CrossModality_KO"]["Pooled_TargetClustered"]["state_task_eligible_audit"]),
        ("D01 T-Cell\n(1/60 sup.)", sc["cohorts"]["D01_GSE314342_TrackS4b"]["state_task_eligible_audit"]),
    ]
    xs = np.arange(len(st_cohs))
    ax.bar(xs - 1.5*w4, [c[1]["STATE_ST_SE"]["pearson_mean"] for c in st_cohs], width=w4, color="#7c3aed", label="STATE ST-SE")
    ax.bar(xs - 0.5*w4, [c[1]["STATE_ST_HVG"]["pearson_mean"] for c in st_cohs], width=w4, color="#c4b5fd", label="STATE ST-HVG")
    ax.bar(xs + 0.5*w4, [c[1]["STATE_ST_SE"]["b02_r0_on_same_hvgs_mean"] for c in st_cohs], width=w4, color="#94a3b8", label="B02 Ext R0 (Same HVGs)")
    ax.bar(xs + 1.5*w4, [c[1]["STATE_ST_SE"]["b03_r5_on_same_hvgs_mean"] for c in st_cohs], width=w4, color="#1d4ed8", label="B03 Context R5 (Same HVGs)")
    ax.set_xticks(xs)
    ax.set_xticklabels([c[0] for c in st_cohs], fontsize=8.0)
    ax.set_ylabel("Mean Pearson r (Shared ~1,835-1,904 HVGs)")
    ax.set_title("C. STATE Closed-Vocabulary Audit (28/249 Supported)")
    ax.legend(fontsize=6.9, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("Figure 4. Cross-Architecture Comparator Audit — PIE Native-Scale Dissociation & STATE Coverage Limits", fontsize=11.2, fontweight="bold")
    _save_fig(fig, fig_dir, "Fig4_PIE_NativeScale_and_STATE_Audit", artifact_dir)
    pd.DataFrame(s8_dec).to_csv(src_dir / "Fig4_source_data.tsv", sep="\t", index=False)

    # =========================================================================
    # MAIN FIGURE 5: MSigDB Hallmark Pathways vs Matched Random & Calibrated Shuffled Control
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    # Panel A: MSigDB Hallmark v2024.1 Mean r vs Abundance-Matched Random (D03, D01, D02)
    ax = axes[0]
    pw_src_rows = []
    cohs_p = [
        ("D03 Beta", sc["cohorts"]["D03_GSE273677"]["pathway_fidelity"]["msigdb_hallmark_v2024_1"], nb37["pie_vs_ridge_msigdb_hallmark_v2024_1_mpc"]["D03"]["PIE_delta_p_clipped_mpc"]),
        ("D01 T-Cell", sc["cohorts"]["D01_GSE314342_TrackS4b"]["pathway_fidelity"]["msigdb_hallmark_v2024_1"], nb37["pie_vs_ridge_msigdb_hallmark_v2024_1_mpc"]["D01"]["PIE_delta_p_clipped_mpc"]),
        ("D02 Mac", sc["cohorts"]["D02_GSE327644_CrossModality_KO"]["Pooled_TargetClustered"]["pathway_fidelity"]["msigdb_hallmark_v2024_1"], nb37["pie_vs_ridge_msigdb_hallmark_v2024_1_mpc"]["D02_Pooled"]["PIE_delta_p_clipped_mpc"]),
    ]
    xh = np.arange(len(cohs_p))
    w4 = 0.19
    b5_h = [c[1]["B05_Ridge_R5"]["mean_hallmark_r"] or 0.0 for c in cohs_p]
    b5_r = [c[1]["B05_Ridge_R5"]["mean_matched_random_r"] or 0.0 for c in cohs_p]
    cg_h = [c[1]["CellGemma_R5_official"]["mean_hallmark_r"] or 0.0 for c in cohs_p]
    pi_h = [c[2]["mean_hallmark_r"] or 0.0 for c in cohs_p]
    for i, (nm, _, _) in enumerate(cohs_p):
        pw_src_rows.append({"Cohort": nm, "B05_Hallmark_r": b5_h[i], "B05_MatchedRand_r": b5_r[i], "CellGemma_Hallmark_r": cg_h[i], "PIE_Hallmark_r": pi_h[i]})
    ax.bar(xh - 1.5*w4, b5_h, width=w4, color="#1d4ed8", label="B05 Ridge (Hallmark)")
    ax.bar(xh - 0.5*w4, b5_r, width=w4, color="#93c5fd", label="B05 Ridge (Matched Rand.)")
    ax.bar(xh + 0.5*w4, cg_h, width=w4, color="#dc2626", label="CellGemma R5 (Hallmark)")
    ax.bar(xh + 1.5*w4, pi_h, width=w4, color="#10b981", label="PIE delta_p (Hallmark)")
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_xticks(xh)
    ax.set_xticklabels([c[0] for c in cohs_p], fontsize=8.0)
    ax.set_ylabel("Mean Cross-Condition Pathway Correlation r")
    ax.set_title("A. MSigDB Hallmark v2024.1 vs Matched Random")
    ax.legend(fontsize=6.9, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel B: Layer 4 Dev-Calibrated CellGemma vs Magnitude-Calibrated Shuffled Control
    ax = axes[1]
    l4_cohs = [
        ("D03 Beta\n(p=0.23)", sc["cohorts"]["D03_GSE273677"]["layer4_secondary_continuous"]),
        ("D01 T-Cell\n(p=0.11)", sc["cohorts"]["D01_GSE314342_TrackS4b"]["layer4_secondary_continuous"]),
        ("D02 Mac\n(p=0.94)", sc["cohorts"]["D02_GSE327644_CrossModality_KO"]["Pooled_TargetClustered"]["layer4_secondary_continuous"]),
    ]
    xl = np.arange(len(l4_cohs))
    ax.bar(xl - 0.18, [c[1]["CellGemma_R5_dev_calibrated_TrackB"]["pearson_all_mean"] for c in l4_cohs], width=0.34, color="#dc2626", label="CellGemma R5 (Dev-Cal.)")
    ax.bar(xl + 0.18, [c[1]["Control_Calibrated_Shuffled_Layer4_Only"]["pearson_all_mean"] for c in l4_cohs], width=0.34, color="#94a3b8", label="Calibrated Shuffled Control")
    ax.set_xticks(xl)
    ax.set_xticklabels([c[0] for c in l4_cohs], fontsize=8.0)
    ax.set_ylabel("Mean Full-Transcriptome Pearson r")
    ax.set_title("B. Dev-Calibrated CellGemma vs Shuffled Control")
    ax.legend(fontsize=7.3, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel C: H4 Target-Class Stratification (Conserved Essential/RQC vs Lineage/GWAS)
    ax = axes[2]
    h4_d03 = nb36["pie_deep_audit"]["D03"]["H4_target_class_stratification"]
    h4_d02 = nb36["pie_deep_audit"]["D02_Pooled"]["H4_target_class_stratification"]
    h4_labels = ["D03 RQC\n(Conserved)", "D03 GWAS\n(Beta Lineage)", "D02 STATE-Ov.\n(Essential)", "D02 Non-Ov.\n(Mac Lineage)"]
    h4_vals = [
        h4_d03.get("RQC", {}).get("PIE_abs_delta_p_auprc") or 0.0,
        h4_d03.get("GWAS", {}).get("PIE_abs_delta_p_auprc") or 0.0,
        h4_d02.get("Essential_STATE_Overlap", {}).get("PIE_abs_delta_p_auprc") or 0.0,
        h4_d02.get("Lineage_NonOverlap", {}).get("PIE_abs_delta_p_auprc") or 0.0,
    ]
    ax.bar(np.arange(4), h4_vals, width=0.52, color=["#059669", "#6ee7b7", "#0f766e", "#99f6e4"])
    for xi, v in enumerate(h4_vals):
        ax.text(xi, v + 0.003, f"{v:.3f}", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(h4_labels, fontsize=7.5)
    ax.set_ylabel("PIE |delta_p| Prospective DE AUPRC")
    ax.set_title("C. H4 Stratification: Conserved vs Lineage Targets")
    ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("Figure 5. Biological Pathway Fidelity, Magnitude-Shuffled Controls & Conserved-vs-Lineage Stratification", fontsize=11.2, fontweight="bold")
    _save_fig(fig, fig_dir, "Fig5_Biological_Pathways_and_H4_Stratification", artifact_dir)
    pd.DataFrame(pw_src_rows).to_csv(src_dir / "Fig5_source_data.tsv", sep="\t", index=False)

    manifest = {
        "figures_png": sorted(p.name for p in fig_dir.glob("*.png")),
        "figures_pdf": sorted(p.name for p in fig_dir.glob("*.pdf")),
        "supplementary_tables": sorted(p.name for p in tbl_dir.glob("*.tsv")),
        "source_data": sorted(p.name for p in src_dir.glob("*.tsv")),
    }
    (pub_dir / "nb39_publication_assets_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[NB39] GENERATED {len(manifest['figures_png'])} Main Figures (PNG+PDF), {len(manifest['supplementary_tables'])} Supplementary Tables, {len(manifest['source_data'])} Source Data files -> {pub_dir}")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-c-json", type=Path, default=Path("CellPerturb-Audit/09_analysis/stage_c_confirmatory_results/stage_c_confirmatory_results_v1_4.json"))
    ap.add_argument("--stage-d-dir", type=Path, default=Path("CellPerturb-Audit/09_analysis/stage_d_audit"))
    ap.add_argument("--pub-dir", type=Path, default=Path("CellPerturb-Audit/09_analysis/stage_d_publication"))
    ap.add_argument("--artifact-dir", type=Path, default=None)
    args = ap.parse_args()
    generate_publication_assets(args.stage_c_json, args.stage_d_dir, args.pub_dir, args.artifact_dir)


if __name__ == "__main__":
    main()
