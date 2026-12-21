"""Stage D v1.6 Final Publication Release Verification Tests (Authorization Sections A, B, C, D)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CORR_DIR = ROOT / "09_analysis" / "stage_d_v1_6_corrections"
PUB_DIR = ROOT / "09_analysis" / "stage_d_publication"


def test_v16_a1_a2_within_stratum_observational_engine_disclosure():
    d = json.loads((CORR_DIR / "nb41_a1_within_stratum_engine_comparison.json").read_text(encoding="utf-8"))
    assert d["n_transformers"] == 38 and d["n_vllm"] == 129
    assert d["transformers_targets_range"] == ["AAGAB", "E2F7"]
    assert d["vllm_targets_range"] == ["EIF2AK2", "ZNF79"]
    assert "NONRANDOM" in d["allocation_mechanism"]
    assert any("equivalence" in m.lower() for m in d["methodological_limitations"])


def test_v16_a3_a4_cluster_aware_pathway_inference():
    d = json.loads((CORR_DIR / "nb41_a3_cluster_aware_pathway_inference.json").read_text(encoding="utf-8"))
    assert d["analysis_tier"] == "secondary_post_confirmatory_exploratory"
    assert d["cohorts"]["D02_Pooled"]["PIE_delta_p_clipped_mpc"]["n_target_clusters_C"] == 167
    assert d["cohorts"]["D02_Pooled"]["PIE_delta_p_clipped_mpc"]["n_blocks_M"] == 2
    assert d["cohorts"]["D01"]["PIE_delta_p_clipped_mpc"]["n_target_clusters_C"] == 60
    assert d["cohorts"]["D01"]["PIE_delta_p_clipped_mpc"]["n_blocks_M"] == 4
    assert "D02_Ctrl" in d["cohorts"] and "D02_LPS" in d["cohorts"]


def test_v16_a5_separated_total_vs_residual_ontarget():
    d = json.loads((CORR_DIR / "nb41_a5_ontarget_separated_total_vs_residual.json").read_text(encoding="utf-8"))
    for k in ("D03", "D01", "D02_Pooled"):
        c = d["cohorts"][k]
        assert "total_expression_knockdown_pb_scale" in c
        assert "residual_level_ontarget_pb_scale" in c
        assert "total_expression_knockdown_mpc_scale_shared_PIE_genes" in c
        assert "CellGemma_R5_official_reconstructed_neg_frac" in c["total_expression_knockdown_pb_scale"]


def test_v16_a6_a7_a10_operational_strata_ridge_spec_and_no_zero_pvalues():
    a6 = json.loads((CORR_DIR / "nb41_a6_operational_target_stratification.json").read_text(encoding="utf-8"))
    assert set(a6["strata"].keys()) >= {
        "D03_RQC_library_targets",
        "D03_GWAS_library_targets",
        "D02_STATE_supported_targets",
        "D02_STATE_unsupported_targets",
    }
    a7 = json.loads((CORR_DIR / "nb41_a7_ridge_baseline_specification.json").read_text(encoding="utf-8"))
    assert a7["cohorts"]["D03_GSE273677"]["feature_matrix_columns"] == 7
    assert a7["cohorts"]["D03_GSE273677"]["n_dev_training_conditions"] == 42
    assert a7["cohorts"]["D02_GSE327644_Ctrl"]["feature_matrix_columns"] == 6
    assert a7["cohorts"]["D02_GSE327644_Ctrl"]["n_dev_training_conditions"] == 277
    assert a7["cohorts"]["D01_GSE314342_TrackS4b_LODO"]["feature_matrix_columns"] == 6
    assert a7["cohorts"]["D01_GSE314342_TrackS4b_LODO"]["n_dev_training_conditions_per_holdout_donor"] == 935

    s1 = pd.read_csv(PUB_DIR / "tables" / "Table_S1_Primary_Layer2_SP50_and_ClusterStats.tsv", sep="\t")
    col_w = "Wilcoxon_p_CG_vs_Ridge_SciNot" if "Wilcoxon_p_CG_vs_Ridge_SciNot" in s1.columns else "Wilcoxon_p_CG_vs_Ridge_ExactSci"
    for val in s1[col_w].astype(str):
        assert val not in ("0", "0.0", "0.0000", "0.00000"), f"Zero-rounded p-value found in Table S1: {val}"


def test_v16_section_b_preserved_v15_and_panel_complete_source_data():
    if not (PUB_DIR / "v1_5_archive").exists():
        pytest.skip("Archived v1.5/v1.6 fixture omitted in minimal public release")
    assert (PUB_DIR / "v1_5_archive" / "figures" / "Fig1_Primary_Layer2_SP50_and_TargetExclusion.png").exists()
    assert (PUB_DIR / "v1_5_archive" / "figures" / "Fig5_Biological_Pathways_and_H4_Stratification.png").exists()
    assert (PUB_DIR / "CHANGE_LOG_v1_5_to_v1_6.md").exists()
    man = json.loads((PUB_DIR / "nb39_publication_assets_manifest.json").read_text(encoding="utf-8"))
    assert len(man["figures_png"]) == 5 and len(man["figures_pdf"]) == 5
    assert len(man["supplementary_tables"]) == 11
    assert len(man["source_data"]) == 15  # Fig1A..Fig5C panel-complete!


def test_v16_section_c_zenodo_governance_and_readme_cli():
    if not (ROOT / "ZENODO_PACKAGE_README.md").exists():
        pytest.skip("Archived v1.6 fixture omitted in minimal public release")
    for rel in (
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "DATA_DICTIONARY.md",
        "CITATION.cff",
        "ZENODO_PACKAGE_README.md",
        "01_environment/requirements_v1.6_pinned.txt",
        "01_environment/environment_cpu_v1.6.yml",
    ):
        assert (ROOT / rel).exists(), f"Missing Zenodo release governance file: {rel}"
    readme = (ROOT / "ZENODO_PACKAGE_README.md").read_text(encoding="utf-8")
    assert "--reference-v14-json" in readme
    assert "--ref-json" not in readme
    assert "preregistered" not in readme.lower()


def test_v16_section_d_manuscript_present_and_disciplined():
    ms_md = ROOT / "13_manuscript" / "CellPerturb_Audit_Manuscript_BiB_v1.6.md"
    ms_docx = ROOT / "13_manuscript" / "CellPerturb_Audit_Manuscript_BiB_v1.6.docx"
    if not ms_md.exists():
        pytest.skip("Archived v1.6 fixture omitted in minimal public release")
    assert ms_md.exists() and ms_md.stat().st_size > 20_000
    assert ms_docx.exists() and ms_docx.stat().st_size > 20_000
    txt = ms_md.read_text(encoding="utf-8").lower()
    for banned in ("unconfounded natural control", "software bug", "publicly preregistered"):
        assert banned not in txt, f"Disallowed phrasing found in manuscript: {banned}"


def test_v161_c32_ontarget_directional_agreement_vs_trivial_baseline():
    df = pd.read_csv(CORR_DIR / "nb42_c32_ontarget_directional_agreement.tsv", sep="\t")
    assert {"obs_downreg_prevalence", "pred_downreg_freq", "directional_agreement_accuracy", "balanced_directional_accuracy"} <= set(df.columns)
    for cohort in ("D03", "D01", "D02_Pooled"):
        pie = df[(df["Cohort"] == cohort) & (df["Model"] == "PIE_delta_p_clipped_mpc")].iloc[0]
        triv = df[(df["Cohort"] == cohort) & (df["Model"] == "Trivial_Always_Down_mpc")].iloc[0]
        assert abs(triv["directional_agreement_accuracy"] - triv["obs_downreg_prevalence"]) < 1e-6
        assert pie["directional_agreement_accuracy"] < triv["directional_agreement_accuracy"]
    s5 = pd.read_csv(PUB_DIR / "tables" / "Table_S5_DirectTarget_Exclusion_and_Separated_OnTarget.tsv", sep="\t")
    assert "TotalExpr_mpc_PIE_DirAgreeAcc" in s5.columns
    assert "TotalExpr_mpc_TrivialAlwaysDown_DirAgreeAcc" in s5.columns


def test_v161_c33_wilcoxon_method_and_verified_references():
    w = json.loads((CORR_DIR / "nb42_c33_wilcoxon_method_audit.json").read_text(encoding="utf-8"))
    assert w["cohorts"]["D03"]["CG_vs_Ridge"]["scipy_auto_method_used"] == "exact"
    assert w["cohorts"]["D01"]["CG_vs_Ridge"]["scipy_auto_method_used"] == "approx"
    assert w["cohorts"]["D02_Pooled"]["CG_vs_Ridge"]["scipy_auto_method_used"] == "approx"
    s1 = pd.read_csv(PUB_DIR / "tables" / "Table_S1_Primary_Layer2_SP50_and_ClusterStats.tsv", sep="\t")
    assert "Wilcoxon_Method" in s1.columns
    refs_path = ROOT / "13_manuscript" / "verified_references_v1.6.1.md"
    if refs_path.exists():
        refs = refs_path.read_text(encoding="utf-8")
        for req in ("Perturbation is Everything", "10.1038/s41588-025-02169-3", "10.1038/s41592-025-02980-0", "10.1126/sciadv.aed3414", "December 1, 2026"):
            assert req in refs, f"Missing verified reference detail: {req}"


def test_v18_nb43_final_presubmission_corrections():
    nb43 = json.loads((CORR_DIR / "nb43_v18_final_presubmission_verification.json").read_text(encoding="utf-8"))
    st_mac = nb43["state_selection_bias_target_level_audit"]["D02_Pooled"]["target_level_independent"]
    assert st_mac["n_supported_targets"] == 24 and st_mac["n_unsupported_targets"] == 143
    assert abs(st_mac["mannwhitney_p"] - 0.00318411) < 1e-5
    pie_t = nb43["d01_pie_exact_zero_and_obs_pos_detail"]
    assert pie_t["n_obs_neg"] == 212 and pie_t["n_obs_pos"] == 4 and pie_t["n_obs_zero"] == 12
    assert pie_t["n_unique_targets_with_obs_pos"] == 4

    s1 = pd.read_csv(PUB_DIR / "tables" / "Table_S1_Primary_Layer2_SP50_and_ClusterStats.tsv", sep="\t")
    assert "WithinFamily_BH_FDR_q_CG_vs_Ridge" in s1.columns
    assert "WithinFamily_BH_FDR_q_CG_vs_PureNull" in s1.columns
    d03_null_p = str(s1.loc[s1["Cohort"] == "D03_GSE273677", "Wilcoxon_p_CG_vs_PureNull_SciNot"].iloc[0])
    assert d03_null_p.startswith("0.1152"), f"Unexpected D03 pure-null Wilcoxon p: {d03_null_p}"

