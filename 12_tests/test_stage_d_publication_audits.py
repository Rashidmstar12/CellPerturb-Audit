"""Stage D (v1.5) Verification Tests for NB30-NB39 Independent Audits, Engine Confounding,
Cluster Stats, Target Exclusion, Robustness, Comparator Audits, and Publication Assets.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "09_analysis" / "stage_d_audit"
PUB_DIR = ROOT / "09_analysis" / "stage_d_publication"
FRZ_DIR = ROOT / "08_predictions" / "stage_c_s2_frozen"


def test_nb30_frozen_prediction_checksums_and_counts():
    """NB30: All 7 frozen prediction files match PREDICTION_FREEZE_SHA256.json and NB30 passes."""
    freeze = json.loads((FRZ_DIR / "PREDICTION_FREEZE_SHA256.json").read_text(encoding="utf-8"))
    files_map = freeze["frozen_prediction_files_sha256"]
    assert len(files_map) == 7
    for rel_path, exp_sha in files_map.items():
        p = ROOT / rel_path
        assert p.exists(), f"Missing frozen prediction file: {rel_path}"
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == exp_sha, f"SHA256 mismatch for {rel_path}"

    nb30 = json.loads((AUDIT_DIR / "nb30_integrity_audit.json").read_text(encoding="utf-8"))
    assert nb30["ALL_INTEGRITY_CHECKS_PASSED"] is True
    assert nb30["cellgemma_records"] == 1592
    assert nb30["unique_prediction_ids"] == 1592
    assert nb30["missing_manifest_ids"] == 0
    assert nb30["pie_total_supported"] == 596
    assert nb30["state_total_supported_targets"] == 28
    assert all(v == 0 for v in nb30["split_disjointness_checks"].values())


def test_nb31_kaggle_linux_reproduction_exact_match():
    """NB31: Independent Kaggle Free Linux CPU reproduction matches Stage C v1.4 primaries <= 1e-5."""
    diff_p = AUDIT_DIR / "nb31_kaggle_linux_out" / "nb31_reproduction_diff_vs_v14.json"
    assert diff_p.exists(), f"Missing Kaggle Linux NB31 reproduction receipt: {diff_p}"
    diff = json.loads(diff_p.read_text(encoding="utf-8"))
    assert diff["exact_reproduction_primary_pass"] is True
    assert diff["max_abs_diff_primary_and_comparators"] == 0.0
    assert diff["max_abs_diff_all_leaves_incl_mlp"] == 0.0
    assert diff["n_numeric_leaves_compared"] >= 4000


def test_nb32_engine_confounding_stratification_and_natural_control():
    """NB32: Engine provenance sums to 170 TF + 1,422 vLLM = 1,592; D02 Ctrl R0 control is 38 vs 129."""
    nb32 = json.loads((AUDIT_DIR / "nb32_engine_confounding_audit.json").read_text(encoding="utf-8"))
    counts = nb32["dataset_by_engine_counts"]
    tf_tot = sum(v["transformers_bf16"] for v in counts.values())
    vl_tot = sum(v["vllm_bf16"] for v in counts.values())
    assert tf_tot == 170 and vl_tot == 1422 and (tf_tot + vl_tot) == 1592
    assert counts["D03_GSE273677"] == {"transformers_bf16": 132, "vllm_bf16": 0}
    assert counts["D01_GSE314342"] == {"transformers_bf16": 0, "vllm_bf16": 592}
    assert counts["D02_GSE327644"] == {"transformers_bf16": 38, "vllm_bf16": 830}

    nc = nb32["unconfounded_D02_Ctrl_R0_natural_control"]
    assert nc["n_transformers"] == 38 and nc["n_vllm"] == 129
    # Verify non-significant unconfounded natural control on EOS and primary SP@50
    assert nc["eos_rate"]["fisher_exact_p"] > 0.05
    assert nc["SP50_primary"]["perm_p_two_sided"] > 0.05
    assert "do NOT establish stochastic equivalence" in nb32["methodological_disclosure"]


def test_nb33_cluster_icc_deff_and_global_multiplicity():
    """NB33: Cluster ICC/DEFF computed and global BH-FDR stays <= 0.005 across all primary contrasts."""
    nb33 = json.loads((AUDIT_DIR / "nb33_statistical_multiplicity_audit.json").read_text(encoding="utf-8"))
    for k, v in nb33["global_bh_fdr_primary_in_modality_CRISPRi"].items():
        assert v["global_bh_fdr_q"] <= 0.005, f"Unexpected primary FDR q for {k}: {v}"
    for k, v in nb33["global_bh_fdr_cross_modality_KO_arm"].items():
        assert v["global_bh_fdr_q"] <= 0.005, f"Unexpected KO FDR q for {k}: {v}"
    d01_diag = nb33["slices"]["D01"]["SP50_CellGemma_minus_Ridge"]["diagnostics_tCI_ICC_DEFF_wilcoxon"]
    assert d01_diag["n_clusters"] == 60
    assert d01_diag["design_effect_deff"] >= 1.0
    meta = nb33["in_modality_CRISPRi_meta_summary_CG_minus_Ridge_SP50"]
    assert meta["random_effects_diff"] < 0.0 and meta["random_effects_ci95"][1] < 0.0


def test_nb34_direct_target_exclusion_preserves_conclusions():
    """NB34: Excluding direct target gene preserves Ridge >> CellGemma across all cohorts."""
    nb34 = json.loads((AUDIT_DIR / "nb34_direct_target_exclusion.json").read_text(encoding="utf-8"))
    for key in ("D03", "D01", "D02_Ctrl", "D02_LPS", "D02_Pooled"):
        sp = nb34["cohorts"][key]["SP50_comparison"]
        assert sp["CellGemma_R5_target_excluded"] <= sp["CellGemma_R5_full"] + 1e-9
        assert sp["paired_CG_minus_Ridge_target_excluded"]["mean_diff"] < -0.05
        assert sp["paired_CG_minus_Ridge_target_excluded"]["mc_perm_p_two_sided"] <= 0.001


def test_nb35_nb36_nb37_audits_complete_and_well_formed():
    """NB35-NB37: Disaggregated stress curve, PIE/STATE deep audits, and 1,592 Failure Atlas present."""
    nb35 = json.loads((AUDIT_DIR / "nb35_reference_robustness.json").read_text(encoding="utf-8"))
    assert nb35["lineage_and_alignment_check"]["n_manifest_rows"] == 1592
    assert len(nb35["disaggregated_stress_curve_R0_to_R5"]) == 24  # 4 scopes x 6 ref levels

    nb36 = json.loads((AUDIT_DIR / "nb36_pie_state_deep_audit.json").read_text(encoding="utf-8"))
    for ck in ("D03", "D01", "D02_Pooled"):
        decs = nb36["pie_deep_audit"][ck]["expression_decile_audit"]
        assert len(decs) >= 9
        assert decs[-1]["frac_abs_lfc_gt5"] < 0.01  # High-expr decile has ~0% extreme LFC artifact
    assert sum(v["n_supported_genes"] for v in nb36["state_deep_audit"].values()) == 28

    nb37 = json.loads((AUDIT_DIR / "nb37_pathways_and_failure_atlas.json").read_text(encoding="utf-8"))
    atlas_n = sum(r["n"] for r in nb37["failure_mode_atlas_1592"])
    assert atlas_n == 1592


def test_nb39_publication_figures_tables_and_source_data():
    """Verify supplementary tables (S1-S11) and panel source-data TSVs exist; verify figures when present (excluded from pure code-and-data Zenodo archive)."""
    tables = sorted((PUB_DIR / "tables").glob("Table_S*.tsv"))
    sources = sorted((PUB_DIR / "source_data").glob("Fig*.tsv"))
    assert len(tables) >= 11, f"Expected >=11 supplementary tables, found {len(tables)}"
    assert len(sources) >= 15, f"Expected >=15 panel source-data TSVs, found {len(sources)}"
    for fp in tables + sources:
        assert fp.stat().st_size > 100, f"Empty table/source file: {fp}"
    if (PUB_DIR / "figures").exists() and (PUB_DIR / "nb39_publication_assets_manifest.json").exists():
        man = json.loads((PUB_DIR / "nb39_publication_assets_manifest.json").read_text(encoding="utf-8"))
        assert len(man["figures_png"]) == 5 and len(man["figures_pdf"]) == 5
        for fn in man["figures_png"] + man["figures_pdf"]:
            assert (PUB_DIR / "figures" / fn).stat().st_size > 10_000
