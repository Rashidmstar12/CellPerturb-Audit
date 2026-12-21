"""Compute exact, empirically calibrated Stage C GPU compute budget (v1.2).

Uses ACTUAL measured Modal A100-40GB native BF16 timing at max_new_tokens=8192
(from Stage B.2 W3/Arm 4) and max_new_tokens=4096 (from Stage B.1 G05), plus
measured Modal L4 24GB timings for PIE and STATE, across exact Stage C cohort
x state x reference-level prompt counts with loading overhead and 15% contingency.

Explicitly documents the shift from original free Kaggle-only design to Hybrid
Kaggle CPU (₹0) + Modal Cloud GPU (paid/credit-funded) as a major methodological
and resource departure.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "09_analysis" / "stage_b2_eval" / "stage_c_revised_budget_v12.json"

# Modal published on-demand pricing (USD / GPU-hour, verified 2026)
A100_40GB_USD_PER_HR = 2.10
L4_24GB_USD_PER_HR = 0.80


def main():
    p1_p = ROOT / "08_predictions" / "raw" / "stage_b2_part1_diag.json"
    a4_p = ROOT / "08_predictions" / "raw" / "stage_b2_arm4_5cells_8192.json"
    g05_p = ROOT / "08_predictions" / "raw" / "modal_cellgemma_g05_pilot25_raw.json"
    tcell_p = ROOT / "09_analysis" / "cohort_gse314342_v12" / "nb05e_gse314342_v12_report.json"

    g05 = json.loads(g05_p.read_text(encoding="utf-8")) if g05_p.exists() else {}
    p1 = json.loads(p1_p.read_text(encoding="utf-8")) if p1_p.exists() else {}
    a4 = json.loads(a4_p.read_text(encoding="utf-8")) if a4_p.exists() else {}
    tcell = json.loads(tcell_p.read_text(encoding="utf-8")) if tcell_p.exists() else {}

    # Measured timings (seconds / prediction)
    sec_per_pred_4096_bs10 = float(g05.get("mean_seconds_per_prediction", 32.11))
    pb8192_recs = p1.get("arm3_pseudobulk_8192", [])
    sec_per_pred_8192_bs5_pb = (
        round(sum(float(r["effective_seconds_per_pred"]) for r in pb8192_recs) / len(pb8192_recs), 2)
        if pb8192_recs
        else 138.04
    )
    sec_per_pred_8192_bs5_arm4 = float(a4.get("mean_seconds_per_prediction", sec_per_pred_8192_bs5_pb))
    load_sec_a100 = float(p1.get("load_seconds", a4.get("load_seconds", 12.85)))
    # Conservative effective 8,192 timing: take the slower of W3 and Arm 4 measured bs=5 throughput
    sec_per_pred_8192_conservative = max(sec_per_pred_8192_bs5_pb, sec_per_pred_8192_bs5_arm4)

    # Exact Stage C Confirmatory Prompt Counts (1 representative input/condition; multi-cell sensitivity budgeted separately!)
    # Cohorts:
    # 1. D03_GSE273677 (EndoC-betaH1): 22 sealed_final_test conditions
    #    - Core {R0, R5}: 22 x 2 = 44 prompts
    #    - Intermediate stress curve {R1, R2, R3, R4}: 22 x 4 = 88 prompts
    # 2. D02_GSE327644 (Primary human macrophages, Ctrl & LPS): 167 sealed_final_test perturbations x 2 states = 334 condition-states
    #    - Core {R0, R5}: 334 x 2 = 668 prompts
    #    - Intermediate stress curve {R1, R2, R3, R4} on pre-specified 50-perturbation subset x 2 states: 100 x 4 = 400 prompts (or Ctrl-only 50 x 4 = 200)
    # 3. D01_GSE314342 (Primary human CD4+ T cells, 32-lane outcome-blind v1_2_outcome_blind_test = 1,361 available; 303 with >=50 cells in all 4 donors)
    #    - Pre-specified deterministic outcome-blind confirmatory sample: N = 60 targets (from 303 high-depth 4-donor blind targets) evaluated in 4-donor LODO!
    #      * Held-out donor evaluation across all 4 donors (D1..D4): 60 targets x 4 donors = 240 donor-target conditions x {R0, R5_train3donors} = 480 prompts
    #      * OR Primary 1-held-out donor per target (balanced 15/donor across D1..D4) = 60 x {R0, R5} = 120 prompts (plus full 4-donor LODO for R0/R5 baselines on CPU!)
    # Let's budget BOTH:
    #   - Tier 1 (Core Confirmatory — 1 prompt/condition at 8,192):
    #       GSE273677 (22 x 2 = 44) + GSE327644 (167 x 2 states x 2 = 668) + GSE314342 (60 blind targets x 4 donors x 2 = 480) = 1,192 core prompts
    #       + Stress curve R1-R4 subset (22 GSE273677 + 50 GSE327644 Ctrl + 28 GSE314342 = 100 x 4 = 400 prompts) = 1,592 total prompts
    #   - Tier 1B (Lean Confirmatory — 60 balanced single-held-out-donor targets in GSE314342 = 120 prompts instead of 480, still 4-donor balanced!):
    #       44 + 668 + 120 = 832 core prompts + 200 R1-R4 stress-curve prompts (50 conditions x 4) = 1,032 total prompts
    #   - Tier 2 (Multi-Cell K=5 Sensitivity on GSE273677 sealed_final_test + 20 GSE327644 + 20 GSE314342 = 62 conditions x 5 real NTC cells x 2 refs = 620 extra prompts)

    def calc_scenario(name: str, prompt_breakdown: dict[str, int], sec_per_pred: float, n_container_starts: int = 8) -> dict:
        n_prompts = sum(prompt_breakdown.values())
        gen_sec = n_prompts * sec_per_pred
        load_overhead_sec = n_container_starts * (load_sec_a100 + 30.0)  # container boot + weight load
        subtotal_a100_hr = (gen_sec + load_overhead_sec) / 3600.0
        # PIE & STATE on Modal L4 24GB (measured: PIE ~8.4s/query + 10m cache; STATE ~10m SE-600M/cohort + 25s ST)
        pie_queries = 22 + 334 + 240  # all 3 cohorts including 4 donors
        pie_l4_hr = (pie_queries * 8.5 + 3 * 600.0) / 3600.0
        state_l4_hr = (3 * 700.0 + 6 * 30.0) / 3600.0
        subtotal_l4_hr = pie_l4_hr + state_l4_hr

        # Add 15% contingency
        a100_hr_with_cont = subtotal_a100_hr * 1.15
        l4_hr_with_cont = subtotal_l4_hr * 1.15
        cost_usd = a100_hr_with_cont * A100_40GB_USD_PER_HR + l4_hr_with_cont * L4_24GB_USD_PER_HR
        return {
            "scenario_name": name,
            "sec_per_pred_used": round(sec_per_pred, 2),
            "prompt_breakdown": prompt_breakdown,
            "total_cellgemma_prompts": n_prompts,
            "cellgemma_a100_hours_base": round(subtotal_a100_hr, 2),
            "cellgemma_a100_hours_with_15pct_contingency": round(a100_hr_with_cont, 2),
            "pie_and_state_l4_hours_base": round(subtotal_l4_hr, 2),
            "pie_and_state_l4_hours_with_15pct_contingency": round(l4_hr_with_cont, 2),
            "total_gpu_hours_with_15pct_contingency": round(a100_hr_with_cont + l4_hr_with_cont, 2),
            "estimated_modal_cost_usd_with_15pct_contingency": round(cost_usd, 2),
            "kaggle_cpu_cost_usd": 0.0,
        }

    scenarios = {
        "S1_Lean_Confirmatory_8192_bs5": calc_scenario(
            "Lean Confirmatory at max_new_tokens=8192 (bs=5, 60 balanced 4-donor T-cell holdouts + full GSE273677 & GSE327644 + R1-R4 subset)",
            {
                "GSE273677_sealed22_R0_R5": 44,
                "GSE327644_sealed167_Ctrl_LPS_R0_R5": 668,
                "GSE314342_blind60_balanced4donor_R0_R5": 120,
                "StressCurve_R1_R4_50conds": 200,
            },
            sec_per_pred_8192_conservative,
            n_container_starts=10,
        ),
        "S2_Full_4Donor_LODO_8192_bs5": calc_scenario(
            "Full 4-Donor LODO Confirmatory at max_new_tokens=8192 (bs=5, 60 blind T-cell targets x ALL 4 donors + full GSE273677 & GSE327644 + R1-R4)",
            {
                "GSE273677_sealed22_R0_R5": 44,
                "GSE327644_sealed167_Ctrl_LPS_R0_R5": 668,
                "GSE314342_blind60_x_4donors_R0_R5": 480,
                "StressCurve_R1_R4_100conds": 400,
            },
            sec_per_pred_8192_conservative,
            n_container_starts=16,
        ),
        "S3_Full_Plus_5Cell_Sensitivity_8192_bs5": calc_scenario(
            "Full 4-Donor LODO + K=5 Single-Cell Sensitivity Extension (62 conditions x 5 cells x 2 refs = 620 extra prompts) at 8,192",
            {
                "GSE273677_sealed22_R0_R5": 44,
                "GSE327644_sealed167_Ctrl_LPS_R0_R5": 668,
                "GSE314342_blind60_x_4donors_R0_R5": 480,
                "StressCurve_R1_R4_100conds": 400,
                "MultiCell_K5_Sensitivity_62conds_R0_R5": 620,
            },
            sec_per_pred_8192_conservative,
            n_container_starts=22,
        ),
        "S4_Reference_Comparison_4096_bs10_ONLY_IF_CAPPED": calc_scenario(
            "Reference Comparison ONLY: S2 prompt set if capped at max_new_tokens=4096 (bs=10, 32.1s/pred — NOT recommended unless 4096=8192 proven equivalent)",
            {
                "GSE273677_sealed22_R0_R5": 44,
                "GSE327644_sealed167_Ctrl_LPS_R0_R5": 668,
                "GSE314342_blind60_x_4donors_R0_R5": 480,
                "StressCurve_R1_R4_100conds": 400,
            },
            sec_per_pred_4096_bs10,
            n_container_starts=10,
        ),
    }

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "version": "Stage_B2_v1.2_Measured_8192_Budget",
        "departure_from_original_v1_0_design": (
            "EXPLICIT RESOURCE DEPARTURE: The original v1.0 protocol planned ₹0 execution solely on free Kaggle CPU + dual-T4 GPUs. "
            "Empirical Stage B validation proved Kaggle T4 (Compute Capability 7.5, 6h/wk quota) lacks native hardware BF16, and CellGemma "
            "(Gemma 4 E4B) suffers hard NaN overflow in FP16 and severe decoding degradation in 4-bit NF4. Confirmatory Stage C GPU inference "
            "therefore requires native BF16 A100-40GB + L4 24GB cloud GPUs on Modal (paid/credit-funded), while all dataset streaming, QC, "
            "statistical baselines, and evaluation remain ₹0 on Kaggle CPU."
        ),
        "measured_telemetry_inputs": {
            "a100_40gb_load_seconds": load_sec_a100,
            "a100_40gb_4096_bs10_sec_per_pred": sec_per_pred_4096_bs10,
            "a100_40gb_8192_bs5_pseudobulk_sec_per_pred": sec_per_pred_8192_bs5_pb,
            "a100_40gb_8192_bs5_arm4_singlecell_sec_per_pred": sec_per_pred_8192_bs5_arm4,
            "a100_40gb_8192_conservative_sec_per_pred": sec_per_pred_8192_conservative,
            "modal_a100_40gb_rate_usd_per_hr": A100_40GB_USD_PER_HR,
            "modal_l4_24gb_rate_usd_per_hr": L4_24GB_USD_PER_HR,
            "gse314342_v12_blind_test_available": tcell.get("split_counts", {}).get("v1_2_outcome_blind_test", 1361),
        },
        "v1_1_budget_audit_correction": (
            "Stage B v1.1 underestimated Stage C cost (~7.3 GPU-hr, ~$14-$17) because it extrapolated from max_new_tokens=4096 at bs=10 "
            "(32.1s/pred) across ~650 prompts. At Google's recommended max_new_tokens=8192 (bs=5 on A100-40GB to avoid KV-cache OOM, "
            f"measured {sec_per_pred_8192_conservative:.1f}s/pred — 4.3x slower per prompt) and with full state/donor coverage (1,032–1,592 prompts), "
            "the honest Stage C budget is substantially larger and must be approved explicitly before Stage C launch."
        ),
        "scenarios": scenarios,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    for k, s in scenarios.items():
        print(
            f"  {k:48s}: prompts={s['total_cellgemma_prompts']:4d} | "
            f"A100={s['cellgemma_a100_hours_with_15pct_contingency']:5.1f}h | "
            f"L4={s['pie_and_state_l4_hours_with_15pct_contingency']:4.1f}h | "
            f"USD=${s['estimated_modal_cost_usd_with_15pct_contingency']:6.2f}"
        )


if __name__ == "__main__":
    main()
