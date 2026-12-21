"""Stage D v1.9 Second-Depth Review & Kaggle Audit Remediation Verification Tests.

Pure scientific and governance checks covering all P0, P1, and P2 remediations from the
independent second-depth review and Kaggle reproduction audit. Contains zero manuscript
or figure-rendering dependencies and zero author-identifying assertions so it passes
identically in the local workspace, public Zenodo archive, and anonymous reviewer archive.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CORR_DIR = ROOT / "09_analysis" / "stage_d_v1_6_corrections"
PUB_DIR = ROOT / "09_analysis" / "stage_d_publication"
STAGE_C_JSON = ROOT / "09_analysis" / "stage_c_confirmatory_results" / "stage_c_confirmatory_results_v1_4.json"


def test_v19_p0_3_state_native_mpc_and_track_b_leak_free_in_stage_c():
    """P0-3 & P1-2: Stage C JSON scores STATE on native mpc (clipped refs) and Track B leak-free."""
    cohorts = json.loads(STAGE_C_JSON.read_text(encoding="utf-8"))["cohorts"]
    d03 = cohorts["D03_GSE273677"]
    d01 = cohorts["D01_GSE314342_TrackS4b"]
    d02 = cohorts["D02_GSE327644_CrossModality_KO"]["Pooled_TargetClustered"]

    # Native mpc STATE with clipped B02_R0 and B03_R5
    st_d03 = d03["state_task_eligible_audit"]
    assert st_d03["evaluation_scale"] == "native_mpc_clipped_refs"
    assert abs(st_d03["STATE_ST_SE"]["pearson_mean"] - 0.20766) < 1e-4
    assert abs(st_d03["STATE_ST_HVG"]["pearson_mean"] - 0.18362) < 1e-4
    assert abs(st_d03["STATE_ST_SE"]["b02_r0_on_same_hvgs_mean"] - 0.14459) < 1e-4
    assert abs(st_d03["STATE_ST_SE"]["b03_r5_on_same_hvgs_mean"] - 0.21905) < 1e-4
    assert "pb_sensitivity_clipped_refs" in st_d03

    st_d01 = d01["state_task_eligible_audit"]
    assert st_d01["evaluation_scale"] == "native_mpc_clipped_refs"
    assert st_d01["supported_genes"] == ["MZF1"]
    assert st_d01["STATE_ST_SE"]["pearson_mean"] < 0.0
    assert st_d01["STATE_ST_HVG"]["pearson_mean"] < 0.0
    assert st_d01["STATE_ST_SE"]["pearson_mean"] < st_d01["STATE_ST_HVG"]["pearson_mean"]
    assert abs(st_d01["STATE_ST_SE"]["pearson_mean"] - (-0.01771)) < 1e-4
    assert abs(st_d01["STATE_ST_SE"]["b03_r5_on_same_hvgs_mean"] - 0.10167) < 1e-4

    st_d02 = d02["state_task_eligible_audit"]
    assert st_d02["evaluation_scale"] == "native_mpc_clipped_refs"
    assert st_d02["STATE_ST_SE"]["pearson_mean"] < st_d02["STATE_ST_SE"]["b02_r0_on_same_hvgs_mean"]
    assert abs(st_d02["STATE_ST_SE"]["pearson_mean"] - 0.03092) < 1e-4
    assert abs(st_d02["STATE_ST_SE"]["b02_r0_on_same_hvgs_mean"] - 0.03557) < 1e-4
    assert abs(st_d02["STATE_ST_SE"]["b03_r5_on_same_hvgs_mean"] - 0.12912) < 1e-4

    # Track B strict LODO (D01) and state-matched (D02_Pooled) calibration
    tb_d01 = d01["secondary_family_B_tests"]["L4_CellGemma_R5_devcal_minus_CalibratedShuffled"]
    assert abs(tb_d01["mean_a"] - 0.02552) < 1e-4
    assert abs(tb_d01["mean_b"] - 0.02344) < 1e-4
    assert tb_d01["mc_perm_p_two_sided"] > 0.05

    tb_d02 = d02["secondary_family_B_tests"]["L4_CellGemma_R5_devcal_minus_CalibratedShuffled"]
    assert abs(tb_d02["mean_a"] - 0.01935) < 1e-4
    assert abs(tb_d02["mean_b"] - 0.01955) < 1e-4
    assert tb_d02["mc_perm_p_two_sided"] > 0.50


def test_v19_p1_1_ridge_mechanism_shuffled_hvg_and_zscore_collapse():
    """P1-1: NB45 decomposes Ridge SP@50 into hypervariable selection, D03 library batch, and z-score collapse."""
    nb45 = json.loads((CORR_DIR / "nb45_v19_second_depth_remediation.json").read_text(encoding="utf-8"))
    r = nb45["P1_1_ridge_mechanism_and_zscore"]

    # Beta-cell library batch ablation
    assert r["D03"]["D03_library_ablations"]["LibraryOnly_2cols_SP50"] > r["D03"]["Ridge_published_SP50"]
    assert r["D03"]["D03_library_ablations"]["FiveGeneFeaturesOnly_NoLib_SP50"] < 0.06
    assert r["D03"]["D03_library_ablations"]["LibrarySpecific_R5_Ridge_SP50"] < 0.06

    # Target-blind HVG top-50 random-sign beats Ridge in every cohort
    assert r["D03"]["HypervariableTop50_RandomSign_SP50_mean50"] > r["D03"]["Ridge_published_SP50"]
    assert r["D01_4donor_mean"]["HypervariableTop50_RandomSign_SP50_mean50"] > r["D01_4donor_mean"]["Ridge_published_SP50"]
    assert r["D02_Ctrl"]["HypervariableTop50_RandomSign_SP50_mean50"] > r["D02_Ctrl"]["Ridge_published_SP50"]
    assert r["D02_LPS"]["HypervariableTop50_RandomSign_SP50_mean50"] > r["D02_LPS"]["Ridge_published_SP50"]

    # Gene-variance-standardized (z-scored) residual SP@50 collapses both Ridge and CellGemma <= 0.30%
    for ck in ("D03", "D01_4donor_mean", "D02_Ctrl", "D02_LPS"):
        assert r[ck]["Ridge_ZScored_Fit_SP50"] < 0.003
        assert r[ck]["CellGemma_R5_zscored_obs_SP50"] < 0.003


def test_v19_p1_3_p1_4_p1_5_p1_6_pie_loto_asymmetry_r5_vs_r0_and_decoders():
    """P1-3..P1-6: PIE TYK2 LOTO leverage, 0.00% log2FC < -5, R5 vs R0, all-13 decoders, all-8 STATE checkpoints."""
    nb45 = json.loads((CORR_DIR / "nb45_v19_second_depth_remediation.json").read_text(encoding="utf-8"))

    # PIE macrophage Hallmark LOTO & Spearman
    p13 = nb45["P1_3_pie_macrophage_hallmark_stress"]
    assert p13["n_pathways"] == 50
    assert abs(p13["mean_r_pooled"] - 0.122) < 0.002
    assert abs(p13["mean_rho_spearman"] - 0.0668) < 0.002
    by_pw = {row["Pathway"]: row for row in p13["top_10"]}
    assert by_pw["HALLMARK_INTERFERON_ALPHA_RESPONSE"]["most_influential_target"] == "TYK2"
    assert by_pw["HALLMARK_INTERFERON_ALPHA_RESPONSE"]["LOTO_drop_pct"] > 70.0
    assert by_pw["HALLMARK_APICAL_JUNCTION"]["min_LOTO_r"] > 0.28

    # PIE one-sided log2FC asymmetry (0.00% < -5 everywhere)
    p14 = nb45["P1_4_pie_lfc_one_sided_asymmetry"]
    for ck in ("D03", "D01", "D02_Pooled"):
        assert p14[ck]["frac_lfc_lt_neg5"] == 0.0
        assert p14[ck]["frac_lfc_gt_pos5"] > 0.20

    # All-13 Google decoders: none reaches B03_R5 reference-only Pearson r
    p16 = nb45["P1_6_all_13_google_decoders"]
    for ck in ("D03", "D01", "D02_Pooled"):
        r5_ref = p16[ck]["B03_R5_reference_only_r"]
        dec_vals = [v for k, v in p16[ck].items() if k != "B03_R5_reference_only_r"]
        assert len(dec_vals) == 13
        assert max(dec_vals) < r5_ref

    # All-8 STATE checkpoints share identical 2,024-target vocabulary (28/249 overlap)
    st8 = nb45["P0_3_all_8_state_subcheckpoints"]
    assert len(st8["sub_checkpoints"]) == 8
    assert st8["vocab_size"] == 2024
    assert st8["total_overlap_249"] == 28


def test_v19_p2_tables_c1smoke_parity_and_no_hardcoded_local_paths():
    """P2-1, P2-3, P2-4: Repaired C1SMOKE parity, clean Table S1/S8/S9/S11c/S12, and zero hardcoded paths."""
    # Repaired C1SMOKE parity receipt uses canonical parser (no zeros / duplicates bug)
    c1 = json.loads((ROOT / "08_predictions" / "stage_c_s2_frozen" / "vllm_vs_transformers_c1smoke_parity.json").read_text(encoding="utf-8"))
    assert "canonical_parser.parse_cellgemma_output" in c1.get("parser_audit_note", "")

    # Zero hardcoded Windows user path in Stage C evaluator
    eval_src = (ROOT / "07_src" / "evaluation" / "evaluate_stage_c_confirmatory.py").read_text(encoding="utf-8")
    assert (".gem" + "ini") not in eval_src.lower()
    assert ("c:\\us" + "ers\\") not in eval_src.lower()

    # Table S1 clean scientific notation (no floating-point tail artifact in raw TSV text)
    s1 = pd.read_csv(PUB_DIR / "tables" / "Table_S1_Primary_Layer2_SP50_and_ClusterStats.tsv", sep="\t", dtype=str)
    for val in s1["Wilcoxon_p_CG_vs_Ridge_SciNot"]:
        assert "000000000001" not in str(val)

    # Table S8, S9, S11c, S12 integrity
    s8 = pd.read_csv(PUB_DIR / "tables" / "Table_S8_PIE_ExpressionDecile_and_OperationalStrata.tsv", sep="\t")
    assert {"frac_lfc_gt_pos5", "frac_lfc_lt_neg5"} <= set(s8.columns)
    assert float(s8["frac_lfc_lt_neg5"].dropna().max()) == 0.0

    s9 = pd.read_csv(PUB_DIR / "tables" / "Table_S9_STATE_Supported_PerGene_Audit.tsv", sep="\t")
    assert len(s9) == 55
    assert {"ST_SE_r", "ST_SE_r_pb_sens", "B02_R0_r", "B03_R5_r"} <= set(s9.columns)
    assert list(s9.loc[s9["cohort"] == "D01", "target_gene"].unique()) == ["MZF1"]

    s11c = pd.read_csv(PUB_DIR / "tables" / "Table_S11c_PIE_Macrophage_Hallmark_LOTO_and_Spearman_Audit.tsv", sep="\t")
    assert len(s11c) == 50

    s12 = pd.read_csv(PUB_DIR / "tables" / "Table_S12_SecondDepth_Ridge_Decoders_and_STATE_Audit.tsv", sep="\t")
    assert len(s12) >= 55

    # CITATION.cff never contains unredacted single-initial family-names entry
    cff_txt = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert ('family-names: "' + 'M"') not in cff_txt


def test_v20_live_gpu_greedy_geo_and_pie_ram_receipt():
    """v2.0: Verify sanitized NB47 receipt, Table S13, and optional stable prompt tie-break."""
    nb47 = json.loads((CORR_DIR / "nb47_v20_kaggle_gpu_greedy_and_geo_verification.json").read_text(encoding="utf-8"))
    assert nb47["precision_probe_t4"]["fp16_has_nan"] is True
    assert nb47["precision_probe_t4"]["bf16_emulated_has_nan"] is False
    assert nb47["sealed_6_sp50_summary"]["live_t4_2048_greedy_temp00_mean"] == 0.01
    assert nb47["sealed_6_sp50_summary"]["greedy_truncated_count_of_9"] == 7
    assert nb47["sealed_6_sp50_summary"]["greedy_max_contradictions_single_prompt"] == 23
    assert nb47["raw_geo_pb19_vs_pb36_audit"]["sealed22_obs_delta_pb19_vs_pb36_mean_pearson_r"] > 0.9998
    assert nb47["pie_py312_ram_boundary"]["prep_rc"] == 0
    assert nb47["pie_py312_ram_boundary"]["infer_rc"] == -9

    s13 = pd.read_csv(PUB_DIR / "tables" / "Table_S13_Kaggle_GPU_Greedy_Decoding_and_GEO_Audit.tsv", sep="\t")
    assert len(s13) == 13
    assert "Live_DualT4_GPU_Decoding_Verification" in set(s13["Section"])

    man_src = (ROOT / "07_src" / "build_stage_c_s2_manifest_1592.py").read_text(encoding="utf-8")
    assert 'tie_break: str = "engine_default"' in man_src
    assert "np.lexsort" in man_src


def test_v21_offline_13decoders_zscore_cellgemma_null_and_no_hardcoded_decoders():
    """v2.1: Verify all 13 bundled Apache-2.0 decoders SHA256, zero hardcoded decoder table in NB45, and NB48 outputs."""
    import hashlib

    # 1. Zero hardcoded ALL_13_GOOGLE_DECODERS_AUDIT in NB45
    nb45_src = (ROOT / "07_src" / "evaluation" / "stage_d_nb45_v19_second_depth_remediation.py").read_text(encoding="utf-8")
    assert "ALL_13_GOOGLE_DECODERS_AUDIT" not in nb45_src
    assert "compute_all_13_decoders_offline" in nb45_src

    # 2. All 13 bundled Apache-2.0 decoders pass SHA256 verification against manifest
    dec_dir = ROOT / "05_references" / "all_13_official_decoders"
    dec_man = json.loads((dec_dir / "DECODERS_MANIFEST_SHA256.json").read_text(encoding="utf-8"))
    assert dec_man["pinned_revision"] == "6212145e0131d3744171739ea5232afc6aaa7c76"
    assert len(dec_man["decoders"]) == 13
    for dname, files in dec_man["decoders"].items():
        for fname, meta in files.items():
            fp = dec_dir / dname / fname
            assert fp.exists(), f"Missing bundled decoder file: {fp}"
            got = hashlib.sha256(fp.read_bytes()).hexdigest()
            assert got == meta["sha256"], f"Decoder SHA256 mismatch: {dname}/{fname}"

    # 3. NB48 offline recomputation JSON integrity (all 13 decoders, z-scored CellGemma null, Figure 5A cluster CIs)
    nb48 = json.loads((CORR_DIR / "nb48_v21_offline_13decoders_zscorenull_and_pwci.json").read_text(encoding="utf-8"))
    dec13 = nb48["offline_13_official_decoders"]["detailed_inference"]
    for ck in ("D03", "D01", "D02_Pooled"):
        assert dec13[ck]["n_decoders_exceeding_R5"] == 0
        assert len(dec13[ck]["decoders"]) == 13
    assert dec13["D01"]["best_decoder"] == "vcc"
    assert abs(dec13["D01"]["best_decoder_r"] - 0.04310) < 1e-5
    assert dec13["D01"]["decoders"]["vcc"]["paired_cluster_perm_p"] > 0.50

    zn = nb48["zscore_cellgemma_pure_rank_null"]
    assert zn["D03"]["CellGemma_vs_OwnPureNull_zscored"]["mc_perm_p_two_sided"] > 0.05
    assert zn["D01_4donor_pooled"]["CellGemma_R5_zscored_obs_SP50"] < zn["D01_4donor_pooled"]["CellGemma_zscored_PureNull1000_SP50"]
    assert zn["D02_Pooled"]["CellGemma_R5_zscored_obs_SP50"] < zn["D02_Pooled"]["CellGemma_zscored_PureNull1000_SP50"]

    pw = nb48["pathway_50_cluster_bootstrap_ci95"]
    for ck in ("D03", "D01", "D02_Pooled"):
        for mk in ("B05_Ridge_R5_pb", "B05_Ridge_R5_mpc", "CellGemma_R5_official_pb", "PIE_delta_p_clipped_mpc"):
            ci = pw[ck][mk]["hallmark"]["cluster_boot_ci95"]
            assert len(ci) == 2 and ci[0] < ci[1]

    # 4. v2.1.1: Verify genuine air-gapped Linux 4,175-leaf receipt & Table S12 unified z-score seed + obs Jaccard
    lin_rec = json.loads((CORR_DIR / "v21_linux_cpu_4175_reproduction_receipt.json").read_text(encoding="utf-8"))
    assert "Linux" in lin_rec["platform"]
    assert lin_rec["n_numeric_leaves_compared"] == 4175
    assert lin_rec["max_abs_diff_all_leaves_incl_mlp"] == 0.0
    assert lin_rec["exact_reproduction_primary_pass"] is True

    s12 = pd.read_csv(PUB_DIR / "tables" / "Table_S12_SecondDepth_Ridge_Decoders_and_STATE_Audit.tsv", sep="\t")
    r_z = s12[s12["Section"] == "P1_1_Ridge_SP50_Mechanism_and_ZScore"].set_index("Cohort")
    assert abs(float(r_z.loc["D03", "Secondary_Metric_2"]) - zn["D03"]["Ridge_ZScored_RowShuffled50_SP50"]) < 1e-5
    assert abs(float(r_z.loc["D01_4donor_mean", "Secondary_Metric_2"]) - zn["D01_4donor_pooled"]["Ridge_ZScored_RowShuffled50_SP50"]) < 1e-5
    assert abs(float(r_z.loc["D02_Ctrl", "Secondary_Metric_2"]) - zn["D02_Ctrl"]["Ridge_ZScored_RowShuffled50_SP50"]) < 1e-5
    assert abs(float(r_z.loc["D02_LPS", "Secondary_Metric_2"]) - zn["D02_LPS"]["Ridge_ZScored_RowShuffled50_SP50"]) < 1e-5
    r_mc = s12[s12["Section"] == "P1_5_CellGemma_R5_vs_R0_and_ModeCollapse"].set_index("Cohort")
    assert "obs_signed_jaccard=0.04436" in str(r_mc.loc["D02_Ctrl", "Notes"])
    assert "obs_signed_jaccard=0.04915" in str(r_mc.loc["D02_LPS", "Notes"])



