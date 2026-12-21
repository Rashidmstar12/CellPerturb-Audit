"""Run Stage C.0 CPU-only amendments on GSE273677 pilot (C17 pure rank null + C20 PIE native R0 + C22 cluster SE)."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "07_src"))

from evaluation.canonical_parser import continuous_residual_to_ranked_signed, parse_cellgemma_output
from evaluation.evaluate_stage_b3 import evaluate_continuous_v13
from evaluation.stage_c_stats import (
    effective_clipped_reference,
    evaluate_e04a_pure_rank_null,
    evaluate_pie_de_auprc_with_baselines,
    paired_cluster_inference_v14,
)


def main():
    out_dir = ROOT / "09_analysis" / "stage_c0_amendments"
    out_dir.mkdir(parents=True, exist_ok=True)

    gt = np.load(ROOT / "09_analysis" / "pilot_gse273677" / "pilot_ground_truth_SEPARATE_gse273677.npz", allow_pickle=True)
    refs = np.load(ROOT / "05_references" / "pilot_references_gse273677.npz", allow_pickle=True)
    dual = np.load(ROOT / "09_analysis" / "nb07c_dual_scale" / "gse273677_dual_scale_gt_dev_val_pilot.npz", allow_pickle=True)
    pie_r0 = np.load(ROOT / "05_references" / "pie_native_r0_replogle_nadig_mpc.npz", allow_pickle=True)
    pc = np.load(ROOT / "08_predictions" / "raw" / "pie_nb17a_gse273677_pilot25_compact.npz", allow_pickle=True)
    cg_raw = json.loads((ROOT / "08_predictions" / "raw" / "modal_cellgemma_g05_pilot25_raw.json").read_text(encoding="utf-8"))

    genes = [str(g) for g in gt["genes"].tolist()]
    g2i = {g: i for i, g in enumerate(genes)}
    pilot_cids = [str(c) for c in gt["pilot_cids"].tolist()]
    dev_cids = [str(c) for c in gt["dev_cids"].tolist()]
    pilot_libs = [c.split("::")[1] for c in pilot_cids]
    pilot_genes = [c.split("::")[2].upper() for c in pilot_cids]
    obs_delta = gt["obs_delta"].astype(np.float64)
    dev_delta = gt["dev_delta"].astype(np.float64)
    ref_r0 = refs["ref_R0_external_crispri_mean"].astype(np.float64)
    ref_r5 = refs["ref_R5_target_dev_mean"].astype(np.float64)
    ctrl_gwas = refs["ctrl_GWAS"].astype(np.float64)
    ctrl_rqc = refs["ctrl_RQC"].astype(np.float64)
    pilot_ctrl = np.vstack([ctrl_gwas if lb == "GWAS" else ctrl_rqc for lb in pilot_libs])
    pilot_r0_eff, _ = effective_clipped_reference(pilot_ctrl, ref_r0)
    pilot_r5_eff, _ = effective_clipped_reference(pilot_ctrl, ref_r5)
    obs_res_r0 = obs_delta - pilot_r0_eff
    obs_res_r5 = obs_delta - pilot_r5_eff

    # C17: Pure decoder-independent 1,000-draw without-replacement ranking null!
    by_ref = {"R0_external_crispri_mean": {}, "R5_target_dev_mean": {}}
    for rec in cg_raw["predictions"]:
        by_ref[rec["reference_type"]][rec["condition_id"]] = rec
    p_r0 = [parse_cellgemma_output(by_ref["R0_external_crispri_mean"][c]["raw_text"], genes) for c in pilot_cids]
    p_r5 = [parse_cellgemma_output(by_ref["R5_target_dev_mean"][c]["raw_text"], genes) for c in pilot_cids]

    e04a_cg_r0 = evaluate_e04a_pure_rank_null(obs_res_r0, genes, [p.ordered_signed for p in p_r0], n_null_draws=1000, seed=20261203)
    e04a_cg_r5 = evaluate_e04a_pure_rank_null(obs_res_r5, genes, [p.ordered_signed for p in p_r5], n_null_draws=1000, seed=20261203)

    c17_cg_r5_vs_pure_null = paired_cluster_inference_v14(
        e04a_cg_r5["by_K"]["50"]["per_cond_sp"],
        e04a_cg_r5["by_K"]["50"]["per_cond_pure_null_sp"],
        estimand="cluster_equal_weighted",
        n_resamples=5000,
        seed=20261203,
    )
    c17_cg_r0_vs_pure_null = paired_cluster_inference_v14(
        e04a_cg_r0["by_K"]["50"]["per_cond_sp"],
        e04a_cg_r0["by_K"]["50"]["per_cond_pure_null_sp"],
        estimand="cluster_equal_weighted",
        n_resamples=5000,
        seed=20261203,
    )

    # C20: Exact PIE native mpc36 external R0 comparison (full 18,172g AND 6,300g Replogle-measured subset!)
    shared_pg = [str(g) for g in pc["genes"].tolist()]
    idx_o = np.array([g2i[g] for g in shared_pg], dtype=int)
    rmap_p = [list(pc["pilot_cids"]).index(c) for c in pilot_cids]
    rmap_d = [list(dual["pilot_cids"]).index(c) for c in pilot_cids]
    rmap_dev = [list(dual["dev_cids"]).index(c) for c in dev_cids]

    pie_dp = pc["delta_p_pred"].astype(np.float64)[rmap_p]
    pie_pde = pc["p_de"].astype(np.float64)[rmap_p]
    obs_mpc36 = dual["pilot_delta_mpc36"].astype(np.float64)[rmap_d][:, idx_o]
    dev_mpc36 = dual["dev_delta_mpc36"].astype(np.float64)[rmap_dev][:, idx_o]
    mpc_ctrl = np.vstack([
        dual["ctrl_mpc36_GWAS"].astype(np.float64) if lb == "GWAS" else dual["ctrl_mpc36_RQC"].astype(np.float64)
        for lb in pilot_libs
    ])[:, idx_o]

    pie_dp_clip = np.maximum(0.0, mpc_ctrl + pie_dp) - mpc_ctrl
    r0_pie_map = {str(g).upper(): float(v) for g, v in zip(pie_r0["genes"].tolist(), pie_r0["ref_R0_pie_native_mpc"].tolist())}
    r0_native_vec = np.array([r0_pie_map.get(g, 0.0) for g in shared_pg], dtype=np.float64)
    r0_measured_mask = np.array([g in r0_pie_map for g in shared_pg], dtype=bool)
    b02_native_mpc, _ = effective_clipped_reference(mpc_ctrl, r0_native_vec)
    b03_r5_mpc, _ = effective_clipped_reference(mpc_ctrl, dev_mpc36.mean(axis=0))

    ev_pie_all = evaluate_continuous_v13(obs_mpc36, pie_dp_clip, shared_pg, pilot_genes)
    ev_b02_nat_all = evaluate_continuous_v13(obs_mpc36, b02_native_mpc, shared_pg, pilot_genes)
    ev_b03_all = evaluate_continuous_v13(obs_mpc36, b03_r5_mpc, shared_pg, pilot_genes)

    # Strictly on Replogle/Nadig-measured subset (~6,300 genes — zero-padding completely absent!)
    sub_genes = [g for g, m in zip(shared_pg, r0_measured_mask) if m]
    ev_pie_sub = evaluate_continuous_v13(obs_mpc36[:, r0_measured_mask], pie_dp_clip[:, r0_measured_mask], sub_genes, pilot_genes)
    ev_b02_nat_sub = evaluate_continuous_v13(obs_mpc36[:, r0_measured_mask], b02_native_mpc[:, r0_measured_mask], sub_genes, pilot_genes)
    ev_b03_sub = evaluate_continuous_v13(obs_mpc36[:, r0_measured_mask], b03_r5_mpc[:, r0_measured_mask], sub_genes, pilot_genes)

    paired_pie_vs_b02_all = paired_cluster_inference_v14(ev_pie_all["per_cond_pearson"], ev_b02_nat_all["per_cond_pearson"])
    paired_pie_vs_b02_sub = paired_cluster_inference_v14(ev_pie_sub["per_cond_pearson"], ev_b02_nat_sub["per_cond_pearson"])

    # DE AUPRC vs actual DE prevalence & baseline |delta| scores (Sec 6!)
    de_fdr = dual["pilot_de_fdr"].astype(np.float64)[rmap_d][:, idx_o]
    de_tested = dual["pilot_de_tested"].astype(bool)[rmap_d][:, idx_o]
    de_true = (de_fdr < 0.05) & de_tested
    de_auprc_audit = evaluate_pie_de_auprc_with_baselines(
        de_true,
        de_tested,
        {
            "PIE_p_de": pie_pde,
            "PIE_abs_delta_p": np.abs(pie_dp_clip),
            "B02_native_mpc_abs_delta": np.abs(b02_native_mpc),
            "B03_R5_mpc36_abs_delta": np.abs(b03_r5_mpc),
        },
    )

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "c17_pure_decoder_independent_rank_null_1000draws": {
            "CellGemma_R5_K50": {k: v for k, v in e04a_cg_r5["by_K"]["50"].items() if not k.startswith("per_cond")},
            "CellGemma_R0_K50": {k: v for k, v in e04a_cg_r0["by_K"]["50"].items() if not k.startswith("per_cond")},
            "paired_CellGemma_R5_minus_PureNull_SP50": c17_cg_r5_vs_pure_null,
            "paired_CellGemma_R0_minus_PureNull_SP50": c17_cg_r0_vs_pure_null,
        },
        "c20_pie_native_mpc_r0_audit": {
            "n_genes_all": len(shared_pg),
            "n_genes_replogle_measured_subset": int(r0_measured_mask.sum()),
            "all_18172g": {
                "PIE_delta_p_clipped": ev_pie_all["pearson_all_mean"],
                "B02_R0_pie_native_mpc_clipped": ev_b02_nat_all["pearson_all_mean"],
                "B03_R5_mpc36_clipped": ev_b03_all["pearson_all_mean"],
                "paired_PIE_minus_B02_native_mpc": paired_pie_vs_b02_all,
            },
            "replogle_measured_subset": {
                "PIE_delta_p_clipped": ev_pie_sub["pearson_all_mean"],
                "B02_R0_pie_native_mpc_clipped": ev_b02_nat_sub["pearson_all_mean"],
                "B03_R5_mpc36_clipped": ev_b03_sub["pearson_all_mean"],
                "paired_PIE_minus_B02_native_mpc": paired_pie_vs_b02_sub,
            },
            "de_identification_auprc_vs_prevalence_and_baselines": de_auprc_audit,
        },
    }
    out_p = out_dir / "stage_c0_pilot_amendments.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== STAGE C.0 CPU AMENDMENTS COMPLETE ===")
    print("C17 Pure 1,000-draw Without-Replacement Null (CellGemma R5 SP@50):")
    print(" ", json.dumps(c17_cg_r5_vs_pure_null))
    print("C17 Pure 1,000-draw Without-Replacement Null (CellGemma R0 SP@50):")
    print(" ", json.dumps(c17_cg_r0_vs_pure_null))
    print("C20 PIE vs Exact Native-mpc R0 (all 18,172g):", out["c20_pie_native_mpc_r0_audit"]["all_18172g"]["PIE_delta_p_clipped"], "vs B02_native=", out["c20_pie_native_mpc_r0_audit"]["all_18172g"]["B02_R0_pie_native_mpc_clipped"], "p=", paired_pie_vs_b02_all["mc_perm_p_two_sided"])
    print(f"C20 PIE vs Exact Native-mpc R0 (measured {int(r0_measured_mask.sum())}g):", out["c20_pie_native_mpc_r0_audit"]["replogle_measured_subset"]["PIE_delta_p_clipped"], "vs B02_native=", out["c20_pie_native_mpc_r0_audit"]["replogle_measured_subset"]["B02_R0_pie_native_mpc_clipped"], "p=", paired_pie_vs_b02_sub["mc_perm_p_two_sided"])
    print("Sec 6 DE AUPRC vs prevalence & baselines:", json.dumps(de_auprc_audit))


if __name__ == "__main__":
    main()
