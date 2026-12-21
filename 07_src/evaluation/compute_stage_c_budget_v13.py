"""Compute empirically calibrated Stage C GPU compute budget & job manifest (v1.3).

Uses ACTUAL measured Modal A100-40GB native BF16 timings at max_new_tokens=8192 for BOTH:
  - bs=5  (Stage B.2 Arm 3 / Arm 4: 138.04s/pred, 18.2 GB peak VRAM)
  - bs=10 (Stage B.3 F3 single-batch benchmark: 70.06s/pred, 22.349 GB peak VRAM — 1.97x speedup!)
plus measured Modal L4 24GB timings for PIE and STATE.

Explicitly distinguishes:
  - Scenario S1: 1-donor-per-target balanced subset (NOT full four-donor LODO!)
  - Scenario S2 (PREFERRED): Full 4-donor LODO on 60 frozen outcome-blind T-cell targets (240 donor-target pairs)
  - Scenario S3: S2 + K=5 multi-cell sensitivity extension (620 extra prompts)
  - Scenario S4: 4,096-token reference comparison ONLY (not recommended)
and separates CPU-only 20-repeat nested baseline draws ($0) from 1-draw GPU intermediate stress curve (R1-R4).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "09_analysis" / "stage_b3_eval" / "stage_c_job_manifest_and_budget_v13.json"

# Modal published on-demand pricing (USD / GPU-hour, verified 2026)
A100_40GB_USD_PER_HR = 2.10
A100_80GB_USD_PER_HR = 2.50
L4_24GB_USD_PER_HR = 0.80


def main():
    p1 = json.loads((ROOT / "08_predictions" / "raw" / "stage_b2_part1_diag.json").read_text(encoding="utf-8"))
    a4 = json.loads((ROOT / "08_predictions" / "raw" / "stage_b2_arm4_5cells_8192.json").read_text(encoding="utf-8"))
    g05 = json.loads((ROOT / "08_predictions" / "raw" / "modal_cellgemma_g05_pilot25_raw.json").read_text(encoding="utf-8"))
    bs10 = json.loads((ROOT / "08_predictions" / "raw" / "stage_b3_bs10_8192_bench.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "04_splits" / "stage_c_frozen_confirmatory_manifest_v13.json").read_text(encoding="utf-8"))

    sec_4096_bs10 = float(g05["mean_seconds_per_prediction"])
    pb8192_recs = p1["arm3_pseudobulk_8192"]
    sec_8192_bs5_pb = round(sum(float(r["effective_seconds_per_pred"]) for r in pb8192_recs) / len(pb8192_recs), 2)
    sec_8192_bs5_a4 = float(a4["mean_seconds_per_prediction"])
    sec_8192_bs5_cons = max(sec_8192_bs5_pb, sec_8192_bs5_a4)
    sec_8192_bs10 = float(bs10["effective_seconds_per_pred"])
    vram_8192_bs10 = float(bs10["peak_vram_gb"])
    load_sec_a100 = float(bs10.get("load_seconds", 13.81))

    assert bs10["status"] == "COMPLETE", f"bs=10 benchmark not COMPLETE: {bs10['status']}"
    assert vram_8192_bs10 < 38.0, f"bs=10 peak VRAM {vram_8192_bs10} GB exceeds A100-40GB safety ceiling!"

    def calc_scenario(
        scenario_id: str,
        label: str,
        batch_size: int,
        sec_per_pred: float,
        prompt_breakdown: dict[str, int],
        n_containers: int,
        is_full_4donor_lodo: bool,
        recommended: bool = False,
    ) -> dict:
        n_prompts = sum(prompt_breakdown.values())
        gen_sec = n_prompts * sec_per_pred
        overhead_sec = n_containers * (load_sec_a100 + 30.0)
        a100_hr_base = (gen_sec + overhead_sec) / 3600.0

        # PIE & STATE on Modal L4 24GB (all 3 cohorts including 4 donors on GSE314342)
        pie_queries = 22 + 334 + (240 if is_full_4donor_lodo else 60)
        pie_l4_hr = (pie_queries * 8.5 + 3 * 600.0) / 3600.0
        state_l4_hr = (3 * 700.0 + 6 * 30.0) / 3600.0
        l4_hr_base = pie_l4_hr + state_l4_hr

        a100_hr_cont = a100_hr_base * 1.15
        l4_hr_cont = l4_hr_base * 1.15
        cost_40gb = a100_hr_cont * A100_40GB_USD_PER_HR + l4_hr_cont * L4_24GB_USD_PER_HR
        cost_80gb = a100_hr_cont * A100_80GB_USD_PER_HR + l4_hr_cont * L4_24GB_USD_PER_HR

        return {
            "scenario_id": scenario_id,
            "label": label,
            "recommended": recommended,
            "is_full_4donor_lodo": is_full_4donor_lodo,
            "batch_size": batch_size,
            "sec_per_pred_measured": round(sec_per_pred, 2),
            "prompt_breakdown": prompt_breakdown,
            "total_cellgemma_prompts": n_prompts,
            "cellgemma_a100_hr_base": round(a100_hr_base, 2),
            "cellgemma_a100_hr_with_15pct_contingency": round(a100_hr_cont, 2),
            "pie_and_state_l4_hr_base": round(l4_hr_base, 2),
            "pie_and_state_l4_hr_with_15pct_contingency": round(l4_hr_cont, 2),
            "total_gpu_hr_with_15pct_contingency": round(a100_hr_cont + l4_hr_cont, 2),
            "est_usd_a100_40gb_with_15pct_contingency": round(cost_40gb, 2),
            "est_usd_a100_80gb_upper_bound_with_15pct_contingency": round(cost_80gb, 2),
            "kaggle_cpu_cost_usd": 0.0,
        }

    s1_prompts = {
        "D03_GSE273677_sealed22_R0_R5": 44,
        "D02_GSE327644_sealed167_Ctrl_LPS_R0_R5": 668,
        "D01_GSE314342_frozen60_1donor_per_target_R0_R5": 120,
        "StressCurve_1draw_GPU_R1_R4_50conds": 200,
    }
    s2_prompts = {
        "D03_GSE273677_sealed22_R0_R5": 44,
        "D02_GSE327644_sealed167_Ctrl_LPS_R0_R5": 668,
        "D01_GSE314342_frozen60_x_4donors_LODO_R0_R5": 480,
        "StressCurve_1draw_GPU_R1_R4_100conds": 400,
    }
    s3_prompts = {
        **s2_prompts,
        "MultiCell_K5_Sensitivity_62conds_R0_R5": 620,
    }

    scenarios = {
        "S2_PREFERRED_Full_4Donor_LODO_8192_bs10_measured": calc_scenario(
            "S2_bs10",
            "PREFERRED: Full 4-Donor LODO Confirmatory at 8,192 tokens using empirically measured bs=10 (70.06s/pred, 22.35 GB peak VRAM on A100-40GB)",
            10, sec_8192_bs10, s2_prompts, n_containers=10, is_full_4donor_lodo=True, recommended=True,
        ),
        "S2_Conservative_Full_4Donor_LODO_8192_bs5_measured": calc_scenario(
            "S2_bs5",
            "Full 4-Donor LODO Confirmatory at 8,192 tokens at conservative bs=5 (138.04s/pred fallback)",
            5, sec_8192_bs5_cons, s2_prompts, n_containers=16, is_full_4donor_lodo=True, recommended=False,
        ),
        "S1_Lean_1DonorPerTarget_8192_bs10_measured": calc_scenario(
            "S1_bs10",
            "Lean 1-donor-per-target balanced subset (NOT full four-donor LODO) at 8,192 tokens, measured bs=10",
            10, sec_8192_bs10, s1_prompts, n_containers=8, is_full_4donor_lodo=False, recommended=False,
        ),
        "S1_Lean_1DonorPerTarget_8192_bs5_measured": calc_scenario(
            "S1_bs5",
            "Lean 1-donor-per-target balanced subset (NOT full four-donor LODO) at 8,192 tokens, measured bs=5",
            5, sec_8192_bs5_cons, s1_prompts, n_containers=10, is_full_4donor_lodo=False, recommended=False,
        ),
        "S3_Full_4Donor_LODO_Plus_K5_SingleCell_8192_bs10_measured": calc_scenario(
            "S3_bs10",
            "Full 4-Donor LODO + K=5 Single-Cell Sensitivity Extension (620 extra prompts) at 8,192 tokens, measured bs=10",
            10, sec_8192_bs10, s3_prompts, n_containers=14, is_full_4donor_lodo=True, recommended=False,
        ),
        "S3_Full_4Donor_LODO_Plus_K5_SingleCell_8192_bs5_measured": calc_scenario(
            "S3_bs5",
            "Full 4-Donor LODO + K=5 Single-Cell Sensitivity Extension at 8,192 tokens, measured bs=5",
            5, sec_8192_bs5_cons, s3_prompts, n_containers=22, is_full_4donor_lodo=True, recommended=False,
        ),
        "S4_Reference_4096_Only_NotRecommended": calc_scenario(
            "S4_4096_ref",
            "Reference Comparison ONLY: S2 prompt set capped at max_new_tokens=4096 (32.11s/pred — NOT recommended)",
            10, sec_4096_bs10, s2_prompts, n_containers=8, is_full_4donor_lodo=True, recommended=False,
        ),
    }

    # Exact Stage C Job Manifest for Preferred Scenario S2 (bs=10, max_new_tokens=8192)
    job_manifest_s2 = [
        {
            "job_id": "J01_CPU_Baselines_Nested_Refs",
            "platform": "Kaggle CPU (free, ₹0)",
            "scope": "All 3 cohorts: B01-B08 baselines (including Track S4a B04 vs Track S4b non-B04), 20-repeat genuinely nested R1-R5 CPU reference curves, dual-scale pb19/mpc36/gpudge ground-truth assembly",
            "gpu_hours": 0.0,
            "est_usd": 0.0,
        },
        {
            "job_id": "J02_Modal_A100_CellGemma_D03_GSE273677",
            "platform": "Modal A100-40GB BF16 (bs=10, max_new_tokens=8192)",
            "cohort": "D03_GSE273677 (EndoC-betaH1, 22 sealed_final_test conditions)",
            "prompts": 44 + 88,
            "breakdown": "44 core {R0, R5} + 88 single-draw {R1..R4} stress curve",
            "est_a100_hr_base": round((132 * sec_8192_bs10 + 45) / 3600.0, 2),
        },
        {
            "job_id": "J03_Modal_A100_CellGemma_D02_GSE327644",
            "platform": "Modal A100-40GB BF16 (bs=10, max_new_tokens=8192, chunked 2 jobs)",
            "cohort": "D02_GSE327644 (Primary Macrophages, 167 sealed_final_test targets x {Ctrl, LPS})",
            "prompts": 668 + 200,
            "breakdown": "668 core {R0, R5} across Ctrl & LPS + 200 single-draw {R1..R4} on 50 pre-specified Ctrl targets",
            "est_a100_hr_base": round((868 * sec_8192_bs10 + 180) / 3600.0, 2),
        },
        {
            "job_id": "J04_Modal_A100_CellGemma_D01_GSE314342",
            "platform": "Modal A100-40GB BF16 (bs=10, max_new_tokens=8192, 4 donor-fold chunks)",
            "cohort": "D01_GSE314342 (Primary CD4+ T cells, 60 frozen outcome-blind targets x ALL 4 donors LODO)",
            "prompts": 480 + 112,
            "breakdown": "480 core {R0, R5_train3donors} full 4-donor LODO + 112 single-draw {R1..R4} on 28 balanced donor-target pairs",
            "est_a100_hr_base": round((592 * sec_8192_bs10 + 180) / 3600.0, 2),
        },
        {
            "job_id": "J05_Modal_L4_PIE_All_3_Cohorts",
            "platform": "Modal L4 24GB (arc-pie==1.0.1, native mpc36 & dual-scale evaluation)",
            "cohort": "D03 (22) + D02 (334 Ctrl/LPS) + D01 (240 donor-target LODO)",
            "queries": 596,
            "est_l4_hr_base": round((596 * 8.5 + 3 * 600.0) / 3600.0, 2),
        },
        {
            "job_id": "J06_Modal_L4_STATE_Eligible_Subsets",
            "platform": "Modal L4 24GB (arc-state, strictly task-eligible subsets only)",
            "cohort": "Track S2/S4a eligible known-perturbation transfer subsets only (strictly audited zero-overlap vs pretraining)",
            "est_l4_hr_base": round((3 * 700.0 + 6 * 30.0) / 3600.0, 2),
        },
    ]

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "version": "Stage_B3_v1.3_Measured_BS10_and_BS5_Budget",
        "stage_c_execution_status": "HELD_PENDING_V13_REVIEW_AND_EXPLICIT_USER_APPROVAL",
        "departure_from_original_v1_0_design": (
            "EXPLICIT RESOURCE DEPARTURE: The original v1.0 protocol planned ₹0 execution solely on free Kaggle CPU + dual-T4 GPUs. "
            "Empirical Stage B validation established that Kaggle T4 lacks native hardware BF16 (CellGemma suffers hard NaN overflow in FP16 "
            "and severe degradation in 4-bit NF4). Confirmatory Stage C GPU inference therefore runs on Modal native BF16 A100-40GB + L4 24GB "
            "(paid/credit-funded), while all dataset streaming, QC, statistical baselines, 20-repeat nested reference curves, and evaluation remain ₹0 on Kaggle CPU."
        ),
        "reference_curve_scope_clarification": {
            "cpu_statistical_baselines": "20 strictly nested permutation draws across R1-R5 on Kaggle CPU (₹0).",
            "gpu_foundation_model_stress_curve": "1 pre-specified nested draw across R1-R4 on a 100-condition subset (400 prompts in S2; 200 in S1) to keep GPU spend bounded.",
        },
        "measured_telemetry": {
            "bs10_8192_status": bs10["status"],
            "bs10_8192_gpu_assigned": bs10["hardware"]["gpu_name"],
            "bs10_8192_peak_vram_gb": vram_8192_bs10,
            "bs10_8192_fits_a100_40gb_with_headroom_gb": round(40.0 - vram_8192_bs10, 2),
            "bs10_8192_batch_runtime_sec": bs10["batch_runtime_seconds"],
            "bs10_8192_sec_per_pred": sec_8192_bs10,
            "bs5_8192_pb_sec_per_pred": sec_8192_bs5_pb,
            "bs5_8192_arm4_sec_per_pred": sec_8192_bs5_a4,
            "bs10_vs_bs5_measured_speedup": round(sec_8192_bs5_cons / sec_8192_bs10, 2),
            "bs10_4096_sec_per_pred_reference": sec_4096_bs10,
            "a100_40gb_load_sec": load_sec_a100,
            "modal_rates_usd_per_hr": {
                "A100_40GB": A100_40GB_USD_PER_HR,
                "A100_80GB": A100_80GB_USD_PER_HR,
                "L4_24GB": L4_24GB_USD_PER_HR,
            },
        },
        "frozen_confirmatory_cohort_summary": {
            "total_unique_test_targets": manifest["cross_dataset_target_overlap_audit"]["unique_gene_symbols_across_3_cohorts"],
            "cross_dataset_overlaps": (
                len(manifest["cross_dataset_target_overlap_audit"]["overlap_GSE273677_vs_GSE327644"])
                + len(manifest["cross_dataset_target_overlap_audit"]["overlap_GSE273677_vs_GSE314342_60"])
                + len(manifest["cross_dataset_target_overlap_audit"]["overlap_GSE327644_vs_GSE314342_60"])
            ),
            "tcell_frozen_targets_count": manifest["confirmatory_cohorts"]["D01_GSE314342"]["n_frozen_blind_test_targets"],
            "tcell_s4a_vs_s4b_tracks": manifest["donor_generalization_track_separation"],
        },
        "scenarios": scenarios,
        "preferred_s2_job_manifest": job_manifest_s2,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(f"Measured bs=10 at 8,192: {sec_8192_bs10:.2f}s/pred ({report['measured_telemetry']['bs10_vs_bs5_measured_speedup']}x vs bs=5 {sec_8192_bs5_cons:.2f}s/pred), peak VRAM={vram_8192_bs10:.3f} GB")
    for k, s in scenarios.items():
        tag = " [PREFERRED]" if s["recommended"] else ""
        print(
            f"  {k:56s}: prompts={s['total_cellgemma_prompts']:4d} | "
            f"A100={s['cellgemma_a100_hr_with_15pct_contingency']:5.1f}h | "
            f"L4={s['pie_and_state_l4_hr_with_15pct_contingency']:4.1f}h | "
            f"USD(40GB)=${s['est_usd_a100_40gb_with_15pct_contingency']:6.2f} "
            f"(80GB=${s['est_usd_a100_80gb_upper_bound_with_15pct_contingency']:6.2f}){tag}"
        )


if __name__ == "__main__":
    main()
