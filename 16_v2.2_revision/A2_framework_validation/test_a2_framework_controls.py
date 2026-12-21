"""Automated pytest invariants for Stage A2 positive & negative framework validation controls."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

RESULTS_JSON = Path(__file__).resolve().parent / "stage_a2_framework_validation_results.json"


@pytest.fixture(scope="module")
def a2_results() -> dict:
    assert RESULTS_JSON.exists(), f"Run run_a2_framework_validation.py first: {RESULTS_JSON}"
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))


@pytest.mark.parametrize("cohort", ["D03", "D01", "D02_Ctrl", "D02_LPS"])
def test_c1_reference_only_has_zero_residual_sp50(a2_results: dict, cohort: str) -> None:
    c1 = a2_results["cohorts"][cohort]["C1_reference_only"]
    assert c1["layer2_sp50_raw"] == 0.0
    assert c1["layer2_sp50_zscore"] == 0.0
    assert c1["max_abs_res_pred"] == 0.0


@pytest.mark.parametrize("cohort", ["D03", "D01", "D02_Ctrl", "D02_LPS"])
def test_c3_planted_topk_is_strictly_monotonic_and_exact(a2_results: dict, cohort: str) -> None:
    rows = a2_results["cohorts"][cohort]["C3_synthetic_injection"]["planted_topK"]
    raw_vals = [r["sp50_raw"] for r in rows]
    z_vals = [r["sp50_zscore"] for r in rows]
    assert raw_vals == sorted(raw_vals) and raw_vals[0] == 0.0 and raw_vals[-1] == 1.0
    assert z_vals == sorted(z_vals) and z_vals[0] == 0.0 and z_vals[-1] == 1.0
    for r in rows:
        assert abs(r["sp50_raw"] - r["expected_sp50"]) < 1e-6
        assert abs(r["sp50_zscore"] - r["expected_sp50"]) < 1e-6


@pytest.mark.parametrize("cohort", ["D03", "D01", "D02_Ctrl", "D02_LPS"])
def test_c3_continuous_injection_is_monotonic(a2_results: dict, cohort: str) -> None:
    rows = a2_results["cohorts"][cohort]["C3_synthetic_injection"]["continuous_alpha"]
    raw_vals = [r["sp50_raw"] for r in rows]
    z_vals = [r["sp50_zscore"] for r in rows]
    assert raw_vals[-1] == 1.0 and raw_vals[-1] > raw_vals[0]
    assert z_vals[-1] == 1.0 and z_vals[-1] > z_vals[0]
    assert all(b >= a for a, b in zip(z_vals, z_vals[1:]))


@pytest.mark.parametrize("cohort", ["D03", "D01", "D02_Ctrl", "D02_LPS"])
def test_c4_sign_reversal_collapses_oracle_signed_metrics(a2_results: dict, cohort: str) -> None:
    c4 = a2_results["cohorts"][cohort]["C4_sign_reversal"]
    assert c4["oracle_orig"]["sp50"] == 1.0
    assert c4["oracle_sign_reversed"]["sp50"] == 0.0
    assert c4["oracle_sign_reversed"]["cond_dir_acc_top50"] == 0.0
    # Unsigned overlap MUST remain invariant under sign flip (proves why signed SP@50 is required!)
    assert c4["oracle_unsigned_overlap_orig"] == 1.0
    assert c4["oracle_unsigned_overlap_rev"] == 1.0


@pytest.mark.parametrize("cohort", ["D03", "D01", "D02_Ctrl", "D02_LPS"])
def test_c5_truncation_scales_fixed_denominator_sp50_linearly(a2_results: dict, cohort: str) -> None:
    rows = {r["L_cap"]: r for r in a2_results["cohorts"][cohort]["C5_truncation"]}
    assert abs(rows[5]["oracle_sp50"] - 0.10) < 1e-6
    assert abs(rows[10]["oracle_sp50"] - 0.20) < 1e-6
    assert abs(rows[25]["oracle_sp50"] - 0.50) < 1e-6
    assert abs(rows[50]["oracle_sp50"] - 1.00) < 1e-6
    assert rows[10]["oracle_cond_dir_acc"] == 1.0
    assert abs(rows[10]["oracle_coverage_top50"] - 0.20) < 1e-6


@pytest.mark.parametrize("cohort", ["D03", "D01", "D02_Ctrl", "D02_LPS"])
def test_c6_zscore_eliminates_hvg_random_inflation(a2_results: dict, cohort: str) -> None:
    c6 = a2_results["cohorts"][cohort]["C6_variance_matched_random"]
    # Unweighted top-50 HVG random signs massively inflate SP@50 (>=30x uniform chance)
    assert c6["inflation_ratio_top50_hvg_raw_over_unif"] >= 30.0
    # Z-scoring completely removes that hypervariable-gene inflation (<3x uniform chance)
    assert c6["inflation_ratio_top50_hvg_z_over_unif"] < 3.0
