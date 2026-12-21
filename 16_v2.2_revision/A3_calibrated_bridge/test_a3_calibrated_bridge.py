"""Automated verification tests for Stage A3 Calibrated-Metrics & Systema Bridge (Table S18 revised)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DIR = Path(__file__).resolve().parent


def test_table_s18_integrity_and_invariants():
    tsv = DIR / "Table_S18_A3_Calibrated_Metrics_and_Systema_Bridge.tsv"
    js = DIR / "stage_a3_calibrated_bridge_results.json"
    assert tsv.exists() and js.exists(), "Run run_a3_calibrated_and_systema_bridge.py first"

    df = pd.read_csv(tsv, sep="\t")
    payload = json.loads(js.read_text(encoding="utf-8"))
    assert payload["post_confirmatory"] is True
    assert payload["decoders_metadata"]["n_decoders_verified"] == 13
    assert len(payload["all_13_decoder_rows"]) == 13 * 4

    # Constant null baselines must have exact CA == 0.5 and w_r2_vs_base == 0.0
    zeros = df[df["model"].isin(["R5_eff_ref_only", "R0_mpc_ref_only"])]
    assert len(zeros) == 8
    for _, row in zeros.iterrows():
        assert abs(float(row["ca_l1_raw"]) - 0.5) < 1e-9
        assert abs(float(row["ca_l2_raw"]) - 0.5) < 1e-9
        assert abs(float(row["ca_cosine_raw"]) - 0.5) < 1e-9
        assert abs(float(row["w_r2_vs_base"])) < 1e-9

    # Biological positive control on D01 must have DRF in (0, 1] and recovery == 1.0
    bio = df[(df["cohort"] == "D01") & (df["model"] == "Bio_LODO_3donor_positive_ctrl")]
    assert len(bio) == 1
    b = bio.iloc[0]
    assert 0.0 < float(b["drf_w_cos"]) <= 1.0
    assert abs(float(b["recovery_w_cos"]) - 1.0) < 1e-6

    # All interpolated-duplicate DRFs for wR2 must lie strictly in (0, 1]
    id_rows = df[df["pos_control_type"] == "interpolated_duplicate_alpha"].dropna(subset=["drf_w_r2"])
    assert (id_rows["drf_w_r2"] > 0.0).all()
    assert (id_rows["drf_w_r2"] <= 1.0).all()

    # Verify bracketed 95% CIs contain point estimates (no zero-centered CA - 0.50 offsets)
    for col_val, col_lo, col_hi in (
        ("ca_l2_raw", "ca_l2_raw_ci95_lo", "ca_l2_raw_ci95_hi"),
        ("ca_l2_z", "ca_l2_z_ci95_lo", "ca_l2_z_ci95_hi"),
    ):
        sub_ci = df.dropna(subset=[col_val, col_lo, col_hi])
        assert len(sub_ci) > 0
        assert (sub_ci[col_lo] <= sub_ci[col_val] + 1e-4).all(), f"{col_lo} > {col_val}"
        assert (sub_ci[col_val] <= sub_ci[col_hi] + 1e-4).all(), f"{col_val} > {col_hi}"
        assert (sub_ci[col_lo] >= 0.0).all() and (sub_ci[col_hi] <= 1.0).all()

    # Verify non-positive DRF yields NaN recovery (no P0-2 sign inversion)
    neg_drf = df[df["drf_w_r2"].notna() & (df["drf_w_r2"] <= 0.0)]
    assert len(neg_drf) > 0, "Expected D01 negative wR2 positive-control rows"
    assert neg_drf["recovery_w_r2"].isna().all(), "Expected NaN recovery_w_r2 when drf_w_r2 <= 0"

    # Verify all 52 individual decoder rows (13 decoders x 4 cohorts) appear in Table S18.tsv
    dec_tsv = df[df["model"].str.startswith("CellGemma_dec_")]
    assert len(dec_tsv) == 13 * 4, f"Expected 52 CellGemma_dec_* rows in Table S18.tsv, got {len(dec_tsv)}"

    # Verify STATE ST-SE & ST-HVG rows exist on native mpc scale (exact verified ~11.4x RMS over-dispersion -> finite negative wR2)
    st_mac = df[(df["cohort"].isin(["D02_Ctrl", "D02_LPS"])) & (df["model"] == "STATE_ST_SE_n24")]
    assert len(st_mac) == 2
    assert (st_mac["scale"] == "mpc_2k_HVG_vs_R5").all()
    assert st_mac["w_r2_vs_base"].notna().all() and (st_mac["w_r2_vs_base"] < 0.0).all()
