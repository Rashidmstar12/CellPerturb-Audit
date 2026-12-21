"""Pre-Registered & Locked Stage C.3 Confirmatory Evaluation Pipeline (Protocol v1.4 / SAP v1.4).

STRICT GOVERNANCE GUARD:
  - Refuses to unblind CUSTODIAN_ONLY_* ground truth unless
    08_predictions/stage_c_s2_frozen/PREDICTION_FREEZE_SHA256.json exists AND every frozen
    prediction file passes live SHA256 verification.
  - Strictly separates:
      * Primary In-Modality CRISPRi Cohorts: D03_GSE273677 (C=22) & D01_GSE314342 Track S4b (C=60, 240 LODO pairs)
      * Cross-Modality CRISPR KO Stress Arm: D02_GSE327644 (C=167 Ctrl, C=167 LPS; 334 pooled target-clustered)
      * Track S4a Known-Perturbation Unseen-Donor (D01 validation/dev folds; B04 eligible)
  - Strictly separates Primary Family A (Layer 2 decoder-independent SP@50 with C17 1,000-draw pure rank null)
    from Secondary Family B (Layer 4 continuous reconstruction, C20 PIE native-mpc R0, DE AUPRC vs prevalence,
    STATE strictly task-eligible subsets, MSigDB Hallmark v2024.1 + abundance/detection-matched random controls).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "07_src"))

from evaluation.canonical_parser import (
    continuous_residual_to_ranked_signed,
    parse_cellgemma_output,
)
from evaluation.evaluate_stage_b3 import (
    DOMAIN_PATHWAY_MODULES,
    compute_genuinely_nested_reference_draws,
    evaluate_continuous_v13,
    evaluate_pathways_abundance_matched,
    reconstruct_dev_calibrated_canonical,
    reconstruct_k562_official_exact,
    summarize_decoding_defects_v13,
)
from evaluation.stage_c_stats import (
    bh_fdr,
    effective_clipped_reference,
    evaluate_e04a_pure_rank_null,
    evaluate_pie_de_auprc_with_baselines,
    paired_cluster_inference_v14,
    pearson_nan,
    spearman_nan,
)

ARTIFACT_DIR = ROOT / "09_analysis" / "stage_c_confirmatory_results"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_prediction_freeze(frozen_dir: Path) -> dict[str, Any]:
    freeze_file = frozen_dir / "PREDICTION_FREEZE_SHA256.json"
    if not freeze_file.exists():
        raise RuntimeError(
            f"GOVERNANCE STOP: {freeze_file} does not exist! "
            "Freeze & checksum ALL Stage C.2 predictions before unblinding CUSTODIAN_ONLY ground truth."
        )
    freeze = json.loads(freeze_file.read_text(encoding="utf-8"))
    for rel, expected_sha in freeze["frozen_prediction_files_sha256"].items():
        fp = ROOT / rel
        assert fp.exists(), f"Missing frozen prediction file: {fp}"
        got = sha256_file(fp)
        assert got == expected_sha, f"FREEZE CHECKSUM MISMATCH for {rel}: expected {expected_sha}, got {got}"
    return freeze


def build_7_features_generic(
    target_genes: list[str],
    ctx_labels: list[str],
    unique_ctxs: list[str],
    ctrl_mat: np.ndarray,
    ext_vecs: list[np.ndarray],
    g2i: dict[str, int],
) -> np.ndarray:
    """Information-matched pre-perturbation features: target baseline expr + 4 external CRISPRi responses + context one-hot."""
    n_ctx = len(unique_ctxs)
    X = np.zeros((len(target_genes), 5 + n_ctx), dtype=np.float64)
    c_map = {c: j for j, c in enumerate(unique_ctxs)}
    for i, (tg, ctx) in enumerate(zip(target_genes, ctx_labels)):
        idx = g2i.get(tg.upper(), -1)
        X[i, 0] = ctrl_mat[i, idx] if idx >= 0 else 0.0
        for j, ev in enumerate(ext_vecs):
            X[i, 1 + j] = ev[idx] if idx >= 0 else 0.0
        if ctx in c_map:
            X[i, 5 + c_map[ctx]] = 1.0
    return X


def eval_pie_cohort_complete(
    pie_npz_path: Path,
    cids: list[str],
    target_genes: list[str],
    cluster_ids: list[str],
    genes_cohort: list[str],
    obs_pb: np.ndarray,
    obs_mpc: np.ndarray,
    pert_lin: np.ndarray,
    ctrl_mpc: np.ndarray,
    ctrl_lin: np.ndarray,
    de_fdr: np.ndarray,
    de_tested: np.ndarray,
    ref_r0_pie_native_mpc: np.ndarray,
    ref_r0_pie_measured_mask: np.ndarray,
    ref_r5_mpc_mat: np.ndarray,
    pred_b05_mpc_mat: np.ndarray,
) -> dict[str, Any]:
    """C20 + Sec 6 complete PIE native-scale & DE-masked audit."""
    if not pie_npz_path.exists():
        return {"status": "MISSING_PIE_NPZ"}
    pc = np.load(pie_npz_path, allow_pickle=True)
    pie_genes = [str(g).upper() for g in pc["genes"].tolist()]
    pie_cids = [str(c) for c in pc["condition_ids"].tolist()]
    assert pie_cids == cids, f"PIE condition_id order mismatch in {pie_npz_path.name}!"
    sup_mask = pc["supported_mask"].astype(bool)

    g2i_c = {g: i for i, g in enumerate(genes_cohort)}
    g2i_p = {g: i for i, g in enumerate(pie_genes)}
    shared_g = [g for g in genes_cohort if g in g2i_p]
    idx_c = np.array([g2i_c[g] for g in shared_g], dtype=int)
    idx_p = np.array([g2i_p[g] for g in shared_g], dtype=int)

    valid_rows = np.where(sup_mask)[0]
    if len(valid_rows) == 0:
        return {"status": "ZERO_SUPPORTED", "n_queries": len(cids), "n_supported": 0}

    pie_dp = pc["delta_p_pred"].astype(np.float64)[valid_rows][:, idx_p]
    pie_lfc = pc["lfc_pred"].astype(np.float64)[valid_rows][:, idx_p]
    pie_pde = pc["p_de"].astype(np.float64)[valid_rows][:, idx_p]

    o_pb = obs_pb[valid_rows][:, idx_c]
    o_mpc = obs_mpc[valid_rows][:, idx_c]
    p_lin = pert_lin[valid_rows][:, idx_c]
    c_mpc = ctrl_mpc[valid_rows][:, idx_c]
    c_lin = ctrl_lin[valid_rows][:, idx_c]
    fdr_s = de_fdr[valid_rows][:, idx_c]
    tst_s = de_tested[valid_rows][:, idx_c]
    de_true = (fdr_s < 0.05) & tst_s
    tgs_v = [target_genes[i] for i in valid_rows]
    cls_v = [cluster_ids[i] for i in valid_rows]

    pie_dp_clip = np.maximum(0.0, c_mpc + pie_dp) - c_mpc
    r0_nat_sub = ref_r0_pie_native_mpc[idx_c]
    r0_meas_sub = ref_r0_pie_measured_mask[idx_c]
    b02_nat_eff, _ = effective_clipped_reference(c_mpc, r0_nat_sub)
    b03_r5_eff, _ = effective_clipped_reference(c_mpc, ref_r5_mpc_mat[valid_rows][:, idx_c])
    b05_sub = pred_b05_mpc_mat[valid_rows][:, idx_c]

    ev_pb = evaluate_continuous_v13(o_pb, pie_dp, shared_g, tgs_v)
    ev_mpc = evaluate_continuous_v13(o_mpc, pie_dp_clip, shared_g, tgs_v)
    ev_b02 = evaluate_continuous_v13(o_mpc, b02_nat_eff, shared_g, tgs_v)
    ev_b03 = evaluate_continuous_v13(o_mpc, b03_r5_eff, shared_g, tgs_v)
    ev_b05 = evaluate_continuous_v13(o_mpc, b05_sub, shared_g, tgs_v)

    # Strictly Replogle/Nadig measured subset (zero padding completely absent!)
    meas_g = [g for g, m in zip(shared_g, r0_meas_sub) if m]
    ev_mpc_m = evaluate_continuous_v13(o_mpc[:, r0_meas_sub], pie_dp_clip[:, r0_meas_sub], meas_g, tgs_v)
    ev_b02_m = evaluate_continuous_v13(o_mpc[:, r0_meas_sub], b02_nat_eff[:, r0_meas_sub], meas_g, tgs_v)

    paired_all_cl = paired_cluster_inference_v14(ev_mpc["per_cond_pearson"], ev_b02["per_cond_pearson"], cluster_ids=cls_v, estimand="cluster_equal_weighted")
    paired_meas_cl = paired_cluster_inference_v14(ev_mpc_m["per_cond_pearson"], ev_b02_m["per_cond_pearson"], cluster_ids=cls_v, estimand="cluster_equal_weighted")

    # Conditional post-selection DE metrics (explicitly model-compatible PIE evaluation, NOT prospective identification!)
    obs_lfc = np.log2((p_lin + 1e-4) / (c_lin + 1e-4))
    de_rhos, de_dirs, de_cnts = [], [], []
    for i in range(len(valid_rows)):
        dm = de_true[i]
        n_d = int(dm.sum())
        de_cnts.append(n_d)
        if n_d >= 2:
            r_sp = spearman_nan(obs_lfc[i, dm], pie_lfc[i, dm])
            if np.isfinite(r_sp):
                de_rhos.append(r_sp)
        if n_d >= 1:
            de_dirs.append(float(np.mean(np.sign(obs_lfc[i, dm]) == np.sign(pie_lfc[i, dm]))))

    auprc_audit = evaluate_pie_de_auprc_with_baselines(
        de_true, tst_s,
        {
            "PIE_p_de": pie_pde,
            "PIE_abs_delta_p": np.abs(pie_dp_clip),
            "B02_native_mpc_abs_delta": np.abs(b02_nat_eff),
            "B03_R5_mpc_abs_delta": np.abs(b03_r5_eff),
            "B05_Ridge_mpc_abs_delta": np.abs(b05_sub),
        },
    )

    ext_mask = pie_lfc > 5.0
    return {
        "status": "COMPLETE",
        "n_queries": len(cids),
        "n_supported": int(sup_mask.sum()),
        "n_unsupported": int((~sup_mask).sum()),
        "n_shared_genes": len(shared_g),
        "n_replogle_measured_genes": len(meas_g),
        "on_pb_scale_pearson": ev_pb["pearson_all_mean"],
        "on_exact_mpc_scale_all_genes": {
            "PIE_delta_p_clipped": ev_mpc["pearson_all_mean"],
            "B02_R0_pie_native_mpc": ev_b02["pearson_all_mean"],
            "B03_R5_mpc": ev_b03["pearson_all_mean"],
            "B05_Ridge_mpc": ev_b05["pearson_all_mean"],
            "paired_PIE_minus_B02_native_mpc": paired_all_cl,
        },
        "on_exact_mpc_scale_replogle_measured_subset": {
            "PIE_delta_p_clipped": ev_mpc_m["pearson_all_mean"],
            "B02_R0_pie_native_mpc": ev_b02_m["pearson_all_mean"],
            "paired_PIE_minus_B02_native_mpc": paired_meas_cl,
        },
        "de_identification_auprc_vs_prevalence_and_baselines": auprc_audit,
        "conditional_post_selection_de_metrics_model_compatible_ONLY": {
            "note": "Evaluates lfc_pred strictly on experimentally observed cell-level Wilcoxon DE genes (FDR<0.05), reproducing PIE's native pie/metrics.py procedure; NOT prospective gene identification or biological replicate-level DE.",
            "mean_de_genes_per_cond": round(float(np.mean(de_cnts)), 1),
            "median_de_genes_per_cond": round(float(np.median(de_cnts)), 1),
            "n_conds_ge2_de": len(de_rhos),
            "spearman_lfc_on_true_de_mean": round(float(np.mean(de_rhos)), 5) if de_rhos else None,
            "direction_match_lfc_on_true_de_mean": round(float(np.mean(de_dirs)), 5) if de_dirs else None,
        },
        "extreme_lfc_gt5_audit": {
            "overall_frac_gt5": round(float(ext_mask.mean()), 5),
            "frac_gt5_nonDE": round(float(ext_mask[~de_true].mean()), 5),
            "frac_gt5_low_ctrl_lt01": round(float(ext_mask[c_lin < 0.1].mean()), 5) if (c_lin < 0.1).any() else None,
            "frac_gt5_expressed_ge01": round(float(ext_mask[c_lin >= 0.1].mean()), 5) if (c_lin >= 0.1).any() else None,
        },
        "pie_dp_clip_for_pathways": pie_dp_clip,
        "shared_genes_for_pathways": shared_g,
        "idx_c_for_pathways": idx_c,
        "valid_rows_for_pathways": valid_rows,
    }


def eval_state_cohort_complete(
    state_json_path: Path,
    genes_cohort: list[str],
    obs_by_ctx_gene: dict[tuple[str, str], np.ndarray],
    r0_vec: np.ndarray,
    r5_by_ctx: dict[str, np.ndarray],
    ctx_map: dict[str, str],  # state_ctx_label -> cohort_ctx_key
    ctrl_by_ctx: dict[str, np.ndarray] | None = None,
    evaluation_scale: str = "native_mpc_clipped_refs",
    obs_pb_by_ctx_gene: dict[tuple[str, str], np.ndarray] | None = None,
    ctrl_pb_by_ctx: dict[str, np.ndarray] | None = None,
    r0_pb_vec: np.ndarray | None = None,
    r5_pb_by_ctx: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    if not state_json_path.exists():
        return {"status": "MISSING_STATE_JSON"}
    st = json.loads(state_json_path.read_text(encoding="utf-8"))
    if st.get("n_supported", 0) == 0:
        return {"status": "COMPLETE_ZERO_SUPPORTED", "n_total_genes": st.get("n_total_genes", 0), "n_supported": 0}
    g2i = {g: i for i, g in enumerate(genes_cohort)}

    out: dict[str, Any] = {
        "status": "COMPLETE",
        "evaluation_scale": evaluation_scale,
        "sub_checkpoint": "zeroshot/k562",
        "n_total_genes": st["n_total_genes"],
        "n_supported": st["n_supported"],
        "n_unsupported": st["n_unsupported"],
        "supported_genes": st["supported_genes"],
    }

    def _score_scale(
        obs_map: dict[tuple[str, str], np.ndarray],
        c_map: dict[str, np.ndarray] | None,
        r0_v: np.ndarray,
        r5_map: dict[str, np.ndarray],
    ) -> dict[str, Any]:
        sc_out: dict[str, Any] = {}
        for key_d, key_g, lbl in [("st_se_deltas", "st_se_genes", "STATE_ST_SE"), ("st_hvg_deltas", "st_hvg_genes", "STATE_ST_HVG")]:
            s_genes = [str(g).upper() for g in st.get(key_g, [])]
            shared = [(j, g2i[g]) for j, g in enumerate(s_genes) if g in g2i]
            idx_s = np.array([p[0] for p in shared], dtype=int)
            idx_c = np.array([p[1] for p in shared], dtype=int)
            rs_m, rs_r0, rs_r5 = [], [], []
            for ck, d_list in st.get(key_d, {}).items():
                ctx_lbl, tg = ck.split("::", 1)
                c_key = ctx_map.get(ctx_lbl, ctx_lbl)
                if (c_key, tg) not in obs_map:
                    continue
                obs_v = obs_map[(c_key, tg)][idx_c]
                pred_v = np.asarray(d_list, dtype=np.float64)[idx_s]
                if c_map is not None and c_key in c_map:
                    cv = c_map[c_key][None, :]
                    r0_eff = effective_clipped_reference(cv, r0_v)[0][0]
                    r5_eff = effective_clipped_reference(cv, r5_map[c_key])[0][0]
                else:
                    r0_eff = r0_v
                    r5_eff = r5_map[c_key]
                rs_m.append(pearson_nan(obs_v, pred_v))
                rs_r0.append(pearson_nan(obs_v, r0_eff[idx_c]))
                rs_r5.append(pearson_nan(obs_v, r5_eff[idx_c]))
            valid_m = [x for x in rs_m if np.isfinite(x)]
            sc_out[lbl] = {
                "n_evaluated_pairs": len(valid_m),
                "n_shared_hvg_genes": len(shared),
                "pearson_mean": round(float(np.mean(valid_m)), 5) if valid_m else None,
                "b02_r0_on_same_hvgs_mean": round(float(np.nanmean(rs_r0)), 5) if rs_r0 else None,
                "b03_r5_on_same_hvgs_mean": round(float(np.nanmean(rs_r5)), 5) if rs_r5 else None,
            }
        return sc_out

    out.update(_score_scale(obs_by_ctx_gene, ctrl_by_ctx, r0_vec, r5_by_ctx))
    if obs_pb_by_ctx_gene is not None and r0_pb_vec is not None and r5_pb_by_ctx is not None:
        out["pb_sensitivity_clipped_refs"] = _score_scale(obs_pb_by_ctx_gene, ctrl_pb_by_ctx, r0_pb_vec, r5_pb_by_ctx)
    return out


def evaluate_cohort_slice(
    cohort_label: str,
    modality_arm: str,
    genes: list[str],
    model_vocab: set[str],
    cids: list[str],
    target_genes: list[str],
    cluster_ids: list[str],
    obs_pb: np.ndarray,
    ctrl_pb: np.ndarray,
    ref_r0_pb: np.ndarray,
    ref_r5_pb_mat: np.ndarray,
    dev_res_r5_pb: np.ndarray,
    pred_b05_pb: np.ndarray,
    pred_b05_res_pb: np.ndarray,
    pred_b07_pb: np.ndarray,
    pred_b07_res_pb: np.ndarray,
    cg_r0_recs: list[dict[str, Any]],
    cg_r5_recs: list[dict[str, Any]],
    hallmark_sets: dict[str, list[str]],
    ctrl_mean_avg: np.ndarray,
    det_freq_avg: np.ndarray,
    dev_res_r5_pb_blocks: list[tuple[slice, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Run complete 4-layer evaluation on one cohort or biological state slice."""
    r0_eff, clip_r0 = effective_clipped_reference(ctrl_pb, ref_r0_pb)
    r5_eff, clip_r5 = effective_clipped_reference(ctrl_pb, ref_r5_pb_mat)
    obs_res_r0 = obs_pb - r0_eff
    obs_res_r5 = obs_pb - r5_eff

    # Layer 3: Operational Output Integrity (B5 split into valid KG missing vs true vocab violations)
    p_r0, tr_r0, def_r0 = summarize_decoding_defects_v13(cg_r0_recs, genes, model_vocab)
    p_r5, tr_r5, def_r5 = summarize_decoding_defects_v13(cg_r5_recs, genes, model_vocab)

    # Layer 2 PRIMARY: Pure decoder-independent E04A with C17 1,000-draw without-replacement null!
    e04a_b05 = evaluate_e04a_pure_rank_null(obs_res_r5, genes, continuous_residual_to_ranked_signed(pred_b05_res_pb, genes), n_null_draws=1000, seed=20261203)
    e04a_b07 = evaluate_e04a_pure_rank_null(obs_res_r5, genes, continuous_residual_to_ranked_signed(pred_b07_res_pb, genes), n_null_draws=1000, seed=20261203)
    e04a_cg_r0 = evaluate_e04a_pure_rank_null(obs_res_r0, genes, [p.ordered_signed for p in p_r0], n_null_draws=1000, seed=20261203)
    e04a_cg_r5 = evaluate_e04a_pure_rank_null(obs_res_r5, genes, [p.ordered_signed for p in p_r5], n_null_draws=1000, seed=20261203)

    # Primary Family A paired contrasts (both cluster_equal_weighted & observation_weighted!)
    prim_cg_vs_ridge_cl = paired_cluster_inference_v14(e04a_cg_r5["by_K"]["50"]["per_cond_sp"], e04a_b05["by_K"]["50"]["per_cond_sp"], cluster_ids=cluster_ids, estimand="cluster_equal_weighted")
    prim_cg_vs_null_cl = paired_cluster_inference_v14(e04a_cg_r5["by_K"]["50"]["per_cond_sp"], e04a_cg_r5["by_K"]["50"]["per_cond_pure_null_sp"], cluster_ids=cluster_ids, estimand="cluster_equal_weighted")
    prim_cg_vs_ridge_obs = paired_cluster_inference_v14(e04a_cg_r5["by_K"]["50"]["per_cond_sp"], e04a_b05["by_K"]["50"]["per_cond_sp"], cluster_ids=cluster_ids, estimand="observation_weighted")
    prim_cg_vs_null_obs = paired_cluster_inference_v14(e04a_cg_r5["by_K"]["50"]["per_cond_sp"], e04a_cg_r5["by_K"]["50"]["per_cond_pure_null_sp"], cluster_ids=cluster_ids, estimand="observation_weighted")

    prim_qs = bh_fdr([prim_cg_vs_ridge_cl["mc_perm_p_two_sided"], prim_cg_vs_null_cl["mc_perm_p_two_sided"]])
    prim_cg_vs_ridge_cl["bh_fdr_q_primary_family"] = prim_qs[0]
    prim_cg_vs_null_cl["bh_fdr_q_primary_family"] = prim_qs[1]

    # Layer 4 SECONDARY: Official truncation-aware k562 decoder + Track B dev calibration + calibrated shuffled control
    # Note: handle per-row ref_r5_pb_mat (for 4-donor LODO where each donor has its own LODO R5!)
    d_r0_off, _, fa_r0 = reconstruct_k562_official_exact(p_r0, tr_r0, genes, ctrl_pb, ref_r0_pb, apply_truncation_floor=True)
    # Per-row exact official decoder for R5
    d_r5_off_rows = []
    n_floor_r5 = 0
    for i in range(len(cids)):
        dr_i, _, fa_i = reconstruct_k562_official_exact([p_r5[i]], [tr_r5[i]], genes, ctrl_pb[i : i + 1], ref_r5_pb_mat[i], apply_truncation_floor=True)
        d_r5_off_rows.append(dr_i[0])
        n_floor_r5 += fa_i["n_affected_by_550_floor"]
    d_r5_off = np.vstack(d_r5_off_rows)
    fa_r5 = {"n_predictions": len(cids), "n_truncated": int(sum(tr_r5)), "n_affected_by_550_floor": n_floor_r5, "apply_truncation_floor": True}

    if dev_res_r5_pb_blocks is not None:
        parts_cal, parts_shuf = [], []
        for bi, (sl, dev_blk) in enumerate(dev_res_r5_pb_blocks):
            dc_b, _ = reconstruct_dev_calibrated_canonical(p_r5[sl], genes, r5_eff[sl], dev_blk)
            ds_b, _ = reconstruct_dev_calibrated_canonical(p_r5[sl], genes, r5_eff[sl], dev_blk, shuffle_seed=100 + bi)
            parts_cal.append(dc_b)
            parts_shuf.append(ds_b)
        d_r5_cal = np.vstack(parts_cal)
        d_r5_shuf = np.vstack(parts_shuf)
    else:
        d_r5_cal, _ = reconstruct_dev_calibrated_canonical(p_r5, genes, r5_eff, dev_res_r5_pb)
        d_r5_shuf, _ = reconstruct_dev_calibrated_canonical(p_r5, genes, r5_eff, dev_res_r5_pb, shuffle_seed=100)

    cont = {
        "B01_zero_shift": evaluate_continuous_v13(obs_pb, np.zeros_like(obs_pb), genes, target_genes),
        "B02_R0_external_clipped": evaluate_continuous_v13(obs_pb, r0_eff, genes, target_genes),
        "B03_R5_context_clipped": evaluate_continuous_v13(obs_pb, r5_eff, genes, target_genes),
        "B05_Ridge_R5": evaluate_continuous_v13(obs_pb, pred_b05_pb, genes, target_genes),
        "B07_MLP_R5": evaluate_continuous_v13(obs_pb, pred_b07_pb, genes, target_genes),
        "CellGemma_R0_k562_official": evaluate_continuous_v13(obs_pb, d_r0_off, genes, target_genes),
        "CellGemma_R5_k562_official": evaluate_continuous_v13(obs_pb, d_r5_off, genes, target_genes),
        "CellGemma_R5_dev_calibrated_TrackB": evaluate_continuous_v13(obs_pb, d_r5_cal, genes, target_genes),
        "Control_Calibrated_Shuffled_Layer4_Only": evaluate_continuous_v13(obs_pb, d_r5_shuf, genes, target_genes),
    }

    sec_tests = {
        "L4_CellGemma_R5_official_minus_B03_R5": paired_cluster_inference_v14(cont["CellGemma_R5_k562_official"]["per_cond_pearson"], cont["B03_R5_context_clipped"]["per_cond_pearson"], cluster_ids=cluster_ids),
        "L4_CellGemma_R0_official_minus_B02_R0": paired_cluster_inference_v14(cont["CellGemma_R0_k562_official"]["per_cond_pearson"], cont["B02_R0_external_clipped"]["per_cond_pearson"], cluster_ids=cluster_ids),
        "L4_CellGemma_R5_devcal_minus_CalibratedShuffled": paired_cluster_inference_v14(cont["CellGemma_R5_dev_calibrated_TrackB"]["per_cond_pearson"], cont["Control_Calibrated_Shuffled_Layer4_Only"]["per_cond_pearson"], cluster_ids=cluster_ids),
        "L4_B05_Ridge_minus_B03_R5": paired_cluster_inference_v14(cont["B05_Ridge_R5"]["per_cond_pearson"], cont["B03_R5_context_clipped"]["per_cond_pearson"], cluster_ids=cluster_ids),
    }

    # Pathway Fidelity: MSigDB Hallmark v2024.1 + 8 domain modules with abundance/detection-matched random controls
    pw_summary = {"msigdb_hallmark_v2024_1": {}, "domain_8_modules": {}}
    for mname, pmat in [("B03_R5", r5_eff), ("B05_Ridge_R5", pred_b05_pb), ("CellGemma_R5_official", d_r5_off)]:
        pw_summary["domain_8_modules"][mname] = evaluate_pathways_abundance_matched(
            obs_pb, pmat, genes, DOMAIN_PATHWAY_MODULES, ctrl_mean_avg, det_freq_avg, min_genes=10, n_boot=500, n_rand_sets=50
        )
        h_res = evaluate_pathways_abundance_matched(
            obs_pb, pmat, genes, hallmark_sets, ctrl_mean_avg, det_freq_avg, min_genes=15, n_boot=500, n_rand_sets=50
        )
        fdr_sig = [k for k, v in h_res.items() if v.get("bh_fdr_q") is not None and v["bh_fdr_q"] < 0.05]
        r_vals = [v["r"] for v in h_res.values() if v.get("r") is not None]
        rand_vals = [v["matched_random_r_mean"] for v in h_res.values() if v.get("matched_random_r_mean") is not None]
        pw_summary["msigdb_hallmark_v2024_1"][mname] = {
            "n_evaluated": len(h_res),
            "mean_hallmark_r": round(float(np.mean(r_vals)), 4) if r_vals else None,
            "mean_matched_random_r": round(float(np.mean(rand_vals)), 4) if rand_vals else None,
            "n_fdr05_significant": len(fdr_sig),
            "n_fdr05_positive": sum(1 for k in fdr_sig if (h_res[k]["r"] or 0) > 0),
            "top5": sorted([(k, v["r"], v["bh_fdr_q"], v["matched_random_r_mean"]) for k, v in h_res.items() if v.get("r") is not None], key=lambda x: -x[1])[:5],
        }

    # Trim per_cond arrays from compact summary JSON while keeping full per-K stats
    def _strip_e4(d: dict) -> dict:
        return {"n_conditions": d["n_conditions"], "n_null_draws": d["n_null_draws"], "by_K": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("per_cond")} for k, v in d["by_K"].items()}}

    def _strip_c(d: dict) -> dict:
        return {k: v for k, v in d.items() if not k.startswith("per_cond")}

    return {
        "cohort_label": cohort_label,
        "modality_arm": modality_arm,
        "n_observations": len(cids),
        "n_unique_clusters": len(set(cluster_ids)),
        "layer2_primary_e04a": {
            "B05_Ridge_R5": _strip_e4(e04a_b05),
            "B07_MLP_R5": _strip_e4(e04a_b07),
            "CellGemma_R0": _strip_e4(e04a_cg_r0),
            "CellGemma_R5": _strip_e4(e04a_cg_r5),
        },
        "primary_family_A_tests": {
            "CellGemma_R5_minus_B05_Ridge_cluster_weighted": prim_cg_vs_ridge_cl,
            "CellGemma_R5_minus_PureRankNull1000_cluster_weighted": prim_cg_vs_null_cl,
            "CellGemma_R5_minus_B05_Ridge_obs_weighted": prim_cg_vs_ridge_obs,
            "CellGemma_R5_minus_PureRankNull1000_obs_weighted": prim_cg_vs_null_obs,
        },
        "layer3_operational_integrity": {
            "CellGemma_R0": def_r0,
            "CellGemma_R5": def_r5,
            "decoder_550_floor_R0": fa_r0,
            "decoder_550_floor_R5": fa_r5,
        },
        "layer4_secondary_continuous": {k: _strip_c(v) for k, v in cont.items()},
        "secondary_family_B_tests": sec_tests,
        "pathway_fidelity": pw_summary,
    }


def main():
    frozen_dir = ROOT / "08_predictions" / "stage_c_s2_frozen"
    in_dir = ROOT / "09_analysis" / "stage_c_inputs"
    out_dir = ROOT / "09_analysis" / "stage_c_confirmatory_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # HARD GOVERNANCE GATE: verify pre-unblinding SHA256 prediction freeze!
    freeze_meta = verify_prediction_freeze(frozen_dir)
    print("VERIFIED PRE-UNBLINDING PREDICTION FREEZE SHA256s. Unblinding CUSTODIAN_ONLY ground truth now...")

    kg_raw = json.loads((ROOT / "08_predictions" / "run_logs" / "nb03_v1" / "cellgemma_kg_genes.json").read_text(encoding="utf-8"))
    model_vocab = {str(g).upper() for g in (kg_raw.keys() if isinstance(kg_raw, dict) else kg_raw)}
    hallmark_sets = json.loads((ROOT / "09_analysis" / "nb07c_dual_scale" / "msigdb_hallmark_versioned.json").read_text(encoding="utf-8"))["pathways"]

    cg_bundle = json.loads((frozen_dir / "cellgemma_s2_1592_raw_predictions.json").read_text(encoding="utf-8"))
    cg_by_key = {(r["dataset_id"], r["condition_id"], r["reference_level"]): r for r in cg_bundle["predictions"]}
    print(f"Loaded {len(cg_bundle['predictions'])} frozen CellGemma S2 predictions.")

    results: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_version": "v1.4_LOCKED",
        "prediction_freeze_verified": freeze_meta,
        "cohorts": {},
        "stress_curve_gpu_100conds_R1_R4": {},
        "cpu_nested_reference_curves_20repeats": {},
    }

    # =========================================================================
    # COHORT 1 (PRIMARY IN-MODALITY CRISPRi): D03_GSE273677 (n=22 sealed test)
    # =========================================================================
    d03_in = np.load(in_dir / "stage_c_gse273677_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    d03_gt = np.load(in_dir / "CUSTODIAN_ONLY_stage_c_gse273677_sealed22_gt.npz", allow_pickle=True)
    g03 = [str(g) for g in d03_in["genes"].tolist()]
    assert g03 == [str(g) for g in d03_gt["genes"].tolist()]
    cids03 = [str(c) for c in d03_in["sealed_test_cids"].tolist()]
    assert cids03 == [str(c) for c in d03_gt["sealed_test_cids"].tolist()]
    g2i03 = {g: i for i, g in enumerate(g03)}
    libs03 = [c.split("::")[1] for c in cids03]
    tgs03 = [c.split("::")[2].upper() for c in cids03]
    dev_cids03 = [str(c) for c in d03_in["dev_cids"].tolist()]
    dev_libs03 = [c.split("::")[1] for c in dev_cids03]
    dev_tgs03 = [c.split("::")[2].upper() for c in dev_cids03]

    ctrl03_pb = np.vstack([d03_in[f"ctrl_pb19_{lb}"].astype(np.float64) for lb in libs03])
    ctrl03_mc = np.vstack([d03_in[f"ctrl_mpc36_{lb}"].astype(np.float64) for lb in libs03])
    ctrl03_ln = np.vstack([d03_in[f"ctrl_lin36_{lb}"].astype(np.float64) for lb in libs03])
    dev_ctrl03_pb = np.vstack([d03_in[f"ctrl_pb19_{lb}"].astype(np.float64) for lb in dev_libs03])
    dev_ctrl03_mc = np.vstack([d03_in[f"ctrl_mpc36_{lb}"].astype(np.float64) for lb in dev_libs03])
    ext03 = [d03_in[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]

    r5_03_pb = d03_in["ref_R5_pb"].astype(np.float64)
    r5_03_mc = d03_in["ref_R5_mpc"].astype(np.float64)
    dev_r5_eff03_pb, _ = effective_clipped_reference(dev_ctrl03_pb, r5_03_pb)
    dev_r5_eff03_mc, _ = effective_clipped_reference(dev_ctrl03_mc, r5_03_mc)
    dev_res03_pb = d03_in["dev_delta_pb19"].astype(np.float64) - dev_r5_eff03_pb
    dev_res03_mc = d03_in["dev_delta_mpc36"].astype(np.float64) - dev_r5_eff03_mc

    X03_dev = build_7_features_generic(dev_tgs03, dev_libs03, ["GWAS", "RQC"], dev_ctrl03_pb, ext03, g2i03)
    X03_tst = build_7_features_generic(tgs03, libs03, ["GWAS", "RQC"], ctrl03_pb, ext03, g2i03)
    b05_res03_pb = Ridge(alpha=1.0).fit(X03_dev, dev_res03_pb).predict(X03_tst)
    b07_res03_pb = MLPRegressor(hidden_layer_sizes=(32,), alpha=1.0, max_iter=500, random_state=42).fit(X03_dev, dev_res03_pb).predict(X03_tst)
    r5_eff03_pb, _ = effective_clipped_reference(ctrl03_pb, r5_03_pb)
    r5_eff03_mc, _ = effective_clipped_reference(ctrl03_mc, r5_03_mc)
    b05_03_mc = r5_eff03_mc + Ridge(alpha=1.0).fit(X03_dev, dev_res03_mc).predict(X03_tst)

    cg03_r0 = [cg_by_key[("D03_GSE273677", c, "R0")] for c in cids03]
    cg03_r5 = [cg_by_key[("D03_GSE273677", c, "R5")] for c in cids03]
    c03_avg = 0.5 * (d03_in["ctrl_pb19_GWAS"].astype(np.float64) + d03_in["ctrl_pb19_RQC"].astype(np.float64))
    d03_det = 0.5 * (d03_in["ctrl_det36_GWAS"].astype(np.float64) + d03_in["ctrl_det36_RQC"].astype(np.float64))

    res03 = evaluate_cohort_slice(
        "D03_GSE273677_sealed22", "CRISPRi_in_modality_primary", g03, model_vocab,
        cids03, tgs03, tgs03, d03_gt["obs_delta_pb19"].astype(np.float64), ctrl03_pb,
        d03_in["ref_R0_external_pb"].astype(np.float64), np.tile(r5_03_pb, (len(cids03), 1)),
        dev_res03_pb, r5_eff03_pb + b05_res03_pb, b05_res03_pb, r5_eff03_pb + b07_res03_pb, b07_res03_pb,
        cg03_r0, cg03_r5, hallmark_sets, c03_avg, d03_det,
    )
    pie03 = eval_pie_cohort_complete(
        frozen_dir / "pie_gse273677_s2.npz", cids03, tgs03, tgs03, g03,
        d03_gt["obs_delta_pb19"].astype(np.float64), d03_gt["obs_delta_mpc36"].astype(np.float64),
        d03_gt["pert_lin36"].astype(np.float64), ctrl03_mc, ctrl03_ln,
        d03_gt["de_fdr"].astype(np.float64), d03_gt["de_tested"].astype(bool),
        d03_in["ref_R0_pie_native_mpc"].astype(np.float64), d03_in["ref_R0_pie_measured_mask"].astype(bool),
        np.tile(r5_03_mc, (len(cids03), 1)), b05_03_mc,
    )
    res03["pie_native_scale_audit"] = {k: v for k, v in pie03.items() if not k.endswith("_for_pathways")}
    obs03_pb_map = {(lb, tg): d03_gt["obs_delta_pb19"][i].astype(np.float64) for i, (lb, tg) in enumerate(zip(libs03, tgs03))}
    obs03_mc_map = {(lb, tg): d03_gt["obs_delta_mpc36"][i].astype(np.float64) for i, (lb, tg) in enumerate(zip(libs03, tgs03))}
    ctrl03_pb_ctx = {"GWAS": d03_in["ctrl_pb19_GWAS"].astype(np.float64), "RQC": d03_in["ctrl_pb19_RQC"].astype(np.float64)}
    ctrl03_mc_ctx = {"GWAS": d03_in["ctrl_mpc36_GWAS"].astype(np.float64), "RQC": d03_in["ctrl_mpc36_RQC"].astype(np.float64)}
    res03["state_task_eligible_audit"] = eval_state_cohort_complete(
        frozen_dir / "state_gse273677_s2.json", g03, obs03_mc_map,
        d03_in["ref_R0_pie_native_mpc"].astype(np.float64), {"GWAS": r5_03_mc, "RQC": r5_03_mc},
        {"EndoC_bH1_GWAS": "GWAS", "EndoC_bH1_RQC": "RQC"},
        ctrl_by_ctx=ctrl03_mc_ctx, evaluation_scale="native_mpc_clipped_refs",
        obs_pb_by_ctx_gene=obs03_pb_map, ctrl_pb_by_ctx=ctrl03_pb_ctx,
        r0_pb_vec=d03_in["ref_R0_external_pb"].astype(np.float64), r5_pb_by_ctx={"GWAS": r5_03_pb, "RQC": r5_03_pb},
    )
    results["cohorts"]["D03_GSE273677"] = res03
    nested03, _ = compute_genuinely_nested_reference_draws(d03_in["dev_delta_pb19"].astype(np.float64), ctrl03_pb, d03_gt["obs_delta_pb19"].astype(np.float64))
    results["cpu_nested_reference_curves_20repeats"]["D03_GSE273677"] = nested03
    print("Completed D03_GSE273677 evaluation.")

    # =========================================================================
    # COHORT 2 (CROSS-MODALITY CRISPR KO STRESS ARM): D02_GSE327644 (167 x 2)
    # =========================================================================
    d02_in = np.load(in_dir / "stage_c_gse327644_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    d02_gt = np.load(in_dir / "CUSTODIAN_ONLY_stage_c_gse327644_sealed167_gt.npz", allow_pickle=True)
    g02 = [str(g) for g in d02_in["genes"].tolist()]
    assert g02 == [str(g) for g in d02_gt["genes"].tolist()]
    g2i02 = {g: i for i, g in enumerate(g02)}
    dev02_g = [str(g) for g in d02_in["dev_genes"].tolist()]
    tst02_g = [str(g) for g in d02_in["sealed_test_genes"].tolist()]
    assert tst02_g == [str(g) for g in d02_gt["sealed_test_genes"].tolist()]
    ext02 = [d02_in[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]

    results["cohorts"]["D02_GSE327644_CrossModality_KO"] = {"modality_note": "CRISPR-Cas9 KO evaluated via CellGemma 'Gene knockdown:' prompt; analyzed strictly separately from CRISPRi cohorts; single donor RG5581."}
    pooled_02 = {k: [] for k in ("cids", "tgs", "cl", "obs_pb", "obs_mc", "plin", "c_pb", "c_mc", "c_ln", "fdr", "tst", "r5_pb", "r5_mc", "b05_pb", "b05_res", "b05_mc", "b07_pb", "b07_res", "cg_r0", "cg_r5")}
    obs02_pb_map, obs02_mc_map, dev02_res_by_st = {}, {}, {}
    for st in ("Ctrl", "LPS"):
        cids_st = [f"D02_GSE327644::{st}::{g}::SLICeVLP" for g in tst02_g]
        obs_st_pb = d02_gt[f"obs_delta_pb_{st}"].astype(np.float64)
        obs_st_mc = d02_gt[f"obs_delta_mpc_{st}"].astype(np.float64)
        plin_st = d02_gt[f"pert_lin_{st}"].astype(np.float64)
        fdr_st = d02_gt[f"de_fdr_{st}"].astype(np.float64)
        tst_st = d02_gt[f"de_tested_{st}"].astype(bool)
        c_pb_v = d02_in[f"ctrl_pb_{st}"].astype(np.float64)
        c_mc_v = d02_in[f"ctrl_mpc_{st}"].astype(np.float64)
        c_ln_v = d02_in[f"ctrl_lin_{st}"].astype(np.float64)
        c_dt_v = d02_in[f"ctrl_det_{st}"].astype(np.float64)
        c_pb_m = np.tile(c_pb_v, (len(tst02_g), 1))
        c_mc_m = np.tile(c_mc_v, (len(tst02_g), 1))
        c_ln_m = np.tile(c_ln_v, (len(tst02_g), 1))
        r5_st_pb = d02_in[f"ref_{st}_R5_pb"].astype(np.float64)
        r5_st_mc = d02_in[f"ref_{st}_R5_mpc"].astype(np.float64)

        dev_c_pb = np.tile(c_pb_v, (len(dev02_g), 1))
        dev_c_mc = np.tile(c_mc_v, (len(dev02_g), 1))
        dev_r5_eff_pb, _ = effective_clipped_reference(dev_c_pb, r5_st_pb)
        dev_r5_eff_mc, _ = effective_clipped_reference(dev_c_mc, r5_st_mc)
        dev_res_pb = d02_in[f"dev_delta_pb_{st}"].astype(np.float64) - dev_r5_eff_pb
        dev_res_mc = d02_in[f"dev_delta_mpc_{st}"].astype(np.float64) - dev_r5_eff_mc

        X_dev = build_7_features_generic(dev02_g, [st] * len(dev02_g), [st], dev_c_pb, ext02, g2i02)
        X_tst = build_7_features_generic(tst02_g, [st] * len(tst02_g), [st], c_pb_m, ext02, g2i02)
        b05_res = Ridge(alpha=1.0).fit(X_dev, dev_res_pb).predict(X_tst)
        b07_res = MLPRegressor(hidden_layer_sizes=(32,), alpha=1.0, max_iter=500, random_state=42).fit(X_dev, dev_res_pb).predict(X_tst)
        r5_eff_pb, _ = effective_clipped_reference(c_pb_m, r5_st_pb)
        r5_eff_mc, _ = effective_clipped_reference(c_mc_m, r5_st_mc)
        b05_mc = r5_eff_mc + Ridge(alpha=1.0).fit(X_dev, dev_res_mc).predict(X_tst)

        cg_r0_st = [cg_by_key[("D02_GSE327644", c, "R0")] for c in cids_st]
        cg_r5_st = [cg_by_key[("D02_GSE327644", c, "R5")] for c in cids_st]

        res_st = evaluate_cohort_slice(
            f"D02_GSE327644_{st}_sealed167", "CRISPR_KO_cross_modality_stress_arm", g02, model_vocab,
            cids_st, tst02_g, tst02_g, obs_st_pb, c_pb_m,
            d02_in["ref_R0_external_pb"].astype(np.float64), np.tile(r5_st_pb, (len(tst02_g), 1)),
            dev_res_pb, r5_eff_pb + b05_res, b05_res, r5_eff_pb + b07_res, b07_res,
            cg_r0_st, cg_r5_st, hallmark_sets, c_pb_v, c_dt_v,
        )
        results["cohorts"]["D02_GSE327644_CrossModality_KO"][st] = res_st
        nested_st, _ = compute_genuinely_nested_reference_draws(d02_in[f"dev_delta_pb_{st}"].astype(np.float64), c_pb_m, obs_st_pb)
        results["cpu_nested_reference_curves_20repeats"][f"D02_GSE327644_{st}"] = nested_st

        dev02_res_by_st[st] = dev_res_pb
        for i, tg in enumerate(tst02_g):
            obs02_pb_map[(st, tg)] = obs_st_pb[i]
            obs02_mc_map[(st, tg)] = obs_st_mc[i]
        pooled_02["cids"].extend(cids_st)
        pooled_02["tgs"].extend(tst02_g)
        pooled_02["cl"].extend(tst02_g)
        pooled_02["obs_pb"].append(obs_st_pb)
        pooled_02["obs_mc"].append(obs_st_mc)
        pooled_02["plin"].append(plin_st)
        pooled_02["c_pb"].append(c_pb_m)
        pooled_02["c_mc"].append(c_mc_m)
        pooled_02["c_ln"].append(c_ln_m)
        pooled_02["fdr"].append(fdr_st)
        pooled_02["tst"].append(tst_st)
        pooled_02["r5_pb"].append(np.tile(r5_st_pb, (len(tst02_g), 1)))
        pooled_02["r5_mc"].append(np.tile(r5_st_mc, (len(tst02_g), 1)))
        pooled_02["b05_pb"].append(r5_eff_pb + b05_res)
        pooled_02["b05_res"].append(b05_res)
        pooled_02["b05_mc"].append(b05_mc)
        pooled_02["b07_pb"].append(r5_eff_pb + b07_res)
        pooled_02["b07_res"].append(b07_res)
        pooled_02["cg_r0"].extend(cg_r0_st)
        pooled_02["cg_r5"].extend(cg_r5_st)

    # Pooled target-clustered (C=167 clusters, 334 obs) D02 summary + PIE + STATE (state-matched Track B calibration!)
    dev02_blocks = [(slice(0, len(tst02_g)), dev02_res_by_st["Ctrl"]), (slice(len(tst02_g), 2 * len(tst02_g)), dev02_res_by_st["LPS"])]
    res02_pool = evaluate_cohort_slice(
        "D02_GSE327644_Pooled_TargetClustered_167x2", "CRISPR_KO_cross_modality_stress_arm", g02, model_vocab,
        pooled_02["cids"], pooled_02["tgs"], pooled_02["cl"], np.vstack(pooled_02["obs_pb"]), np.vstack(pooled_02["c_pb"]),
        d02_in["ref_R0_external_pb"].astype(np.float64), np.vstack(pooled_02["r5_pb"]),
        dev02_res_by_st["Ctrl"], np.vstack(pooled_02["b05_pb"]), np.vstack(pooled_02["b05_res"]),
        np.vstack(pooled_02["b07_pb"]), np.vstack(pooled_02["b07_res"]),
        pooled_02["cg_r0"], pooled_02["cg_r5"], hallmark_sets,
        0.5 * (d02_in["ctrl_pb_Ctrl"].astype(np.float64) + d02_in["ctrl_pb_LPS"].astype(np.float64)),
        0.5 * (d02_in["ctrl_det_Ctrl"].astype(np.float64) + d02_in["ctrl_det_LPS"].astype(np.float64)),
        dev_res_r5_pb_blocks=dev02_blocks,
    )
    pie02 = eval_pie_cohort_complete(
        frozen_dir / "pie_gse327644_s2.npz", pooled_02["cids"], pooled_02["tgs"], pooled_02["cl"], g02,
        np.vstack(pooled_02["obs_pb"]), np.vstack(pooled_02["obs_mc"]), np.vstack(pooled_02["plin"]),
        np.vstack(pooled_02["c_mc"]), np.vstack(pooled_02["c_ln"]), np.vstack(pooled_02["fdr"]), np.vstack(pooled_02["tst"]),
        d02_in["ref_R0_pie_native_mpc"].astype(np.float64), d02_in["ref_R0_pie_measured_mask"].astype(bool),
        np.vstack(pooled_02["r5_mc"]), np.vstack(pooled_02["b05_mc"]),
    )
    res02_pool["pie_native_scale_audit"] = {k: v for k, v in pie02.items() if not k.endswith("_for_pathways")}
    res02_pool["state_task_eligible_audit"] = eval_state_cohort_complete(
        frozen_dir / "state_gse327644_s2.json", g02, obs02_mc_map,
        d02_in["ref_R0_pie_native_mpc"].astype(np.float64),
        {"Ctrl": d02_in["ref_Ctrl_R5_mpc"].astype(np.float64), "LPS": d02_in["ref_LPS_R5_mpc"].astype(np.float64)},
        {"Macrophage_Ctrl": "Ctrl", "Macrophage_LPS": "LPS"},
        ctrl_by_ctx={"Ctrl": d02_in["ctrl_mpc_Ctrl"].astype(np.float64), "LPS": d02_in["ctrl_mpc_LPS"].astype(np.float64)},
        evaluation_scale="native_mpc_clipped_refs",
        obs_pb_by_ctx_gene=obs02_pb_map,
        ctrl_pb_by_ctx={"Ctrl": d02_in["ctrl_pb_Ctrl"].astype(np.float64), "LPS": d02_in["ctrl_pb_LPS"].astype(np.float64)},
        r0_pb_vec=d02_in["ref_R0_external_pb"].astype(np.float64),
        r5_pb_by_ctx={"Ctrl": d02_in["ref_Ctrl_R5_pb"].astype(np.float64), "LPS": d02_in["ref_LPS_R5_pb"].astype(np.float64)},
    )
    results["cohorts"]["D02_GSE327644_CrossModality_KO"]["Pooled_TargetClustered"] = res02_pool
    print("Completed D02_GSE327644 evaluation.")

    # =========================================================================
    # COHORT 3 (PRIMARY IN-MODALITY CRISPRi, TRACK S4b): D01_GSE314342 (60 x 4 LODO)
    # =========================================================================
    d01_in = np.load(in_dir / "stage_c_gse314342_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    d01_gt = np.load(in_dir / "CUSTODIAN_ONLY_stage_c_gse314342_frozen60_dual_gt.npz", allow_pickle=True)
    g01 = [str(g) for g in d01_in["genes"].tolist()]
    assert g01 == [str(g) for g in d01_gt["genes"].tolist()]
    g2i01 = {g: i for i, g in enumerate(g01)}
    dev01_g = [str(g) for g in d01_in["dev_genes"].tolist()]
    val01_g = [str(g) for g in d01_in["val_genes"].tolist()]
    f60 = [str(g) for g in d01_in["frozen60_genes"].tolist()]
    assert f60 == [str(g) for g in d01_gt["frozen60_genes"].tolist()]
    ext01 = [d01_in[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]

    pooled_01 = {k: [] for k in ("cids", "tgs", "cl", "obs_pb", "obs_mc", "plin", "c_pb", "c_mc", "c_ln", "fdr", "tst", "r5_pb", "r5_mc", "b05_pb", "b05_res", "b05_mc", "b07_pb", "b07_res", "cg_r0", "cg_r5")}
    donor_summaries = {}
    s4a_val_rows = []
    obs01_pb_map, obs01_mc_map, dev01_res_by_d = {}, {}, {}

    for d in ("D1", "D2", "D3", "D4"):
        cids_d = [f"D01_GSE314342::{d}_Rest::{g}::CRISPRi" for g in f60]
        obs_d_pb = d01_gt[f"obs_delta_pb_{d}"].astype(np.float64)
        obs_d_mc = d01_gt[f"obs_delta_mpc_{d}"].astype(np.float64)
        plin_d = d01_gt[f"pert_lin_{d}"].astype(np.float64)
        fdr_d = d01_gt[f"de_fdr_{d}"].astype(np.float64)
        tst_d = d01_gt[f"de_tested_{d}"].astype(bool)
        c_pb_v = d01_in[f"ctrl_pb_{d}"].astype(np.float64)
        c_mc_v = d01_in[f"ctrl_mpc_{d}"].astype(np.float64)
        c_ln_v = d01_in[f"ctrl_lin_{d}"].astype(np.float64)
        c_pb_m = np.tile(c_pb_v, (len(f60), 1))
        c_mc_m = np.tile(c_mc_v, (len(f60), 1))
        c_ln_m = np.tile(c_ln_v, (len(f60), 1))
        r5_d_pb = d01_in[f"ref_LODO_{d}_R5_pb"].astype(np.float64)
        r5_d_mc = d01_in[f"ref_LODO_{d}_R5_mpc"].astype(np.float64)

        dev3_pb = d01_in[f"dev3_pb_holdout_{d}"].astype(np.float64)
        dev3_mc = d01_in[f"dev3_mpc_holdout_{d}"].astype(np.float64)
        # Training control average of the 3 training donors (ZERO held-out donor leakage into Ridge/MLP training!)
        train_ds = [td for td in ("D1", "D2", "D3", "D4") if td != d]
        tr_c_pb_v = np.mean([d01_in[f"ctrl_pb_{td}"].astype(np.float64) for td in train_ds], axis=0)
        tr_c_mc_v = np.mean([d01_in[f"ctrl_mpc_{td}"].astype(np.float64) for td in train_ds], axis=0)
        tr_c_pb_m = np.tile(tr_c_pb_v, (len(dev01_g), 1))
        tr_c_mc_m = np.tile(tr_c_mc_v, (len(dev01_g), 1))
        dev_r5_eff_pb, _ = effective_clipped_reference(tr_c_pb_m, r5_d_pb)
        dev_r5_eff_mc, _ = effective_clipped_reference(tr_c_mc_m, r5_d_mc)
        dev_res_pb = dev3_pb - dev_r5_eff_pb
        dev_res_mc = dev3_mc - dev_r5_eff_mc

        X_dev = build_7_features_generic(dev01_g, ["Rest"] * len(dev01_g), ["Rest"], tr_c_pb_m, ext01, g2i01)
        X_tst = build_7_features_generic(f60, ["Rest"] * len(f60), ["Rest"], c_pb_m, ext01, g2i01)
        b05_res = Ridge(alpha=1.0).fit(X_dev, dev_res_pb).predict(X_tst)
        b07_res = MLPRegressor(hidden_layer_sizes=(32,), alpha=1.0, max_iter=300, random_state=42).fit(X_dev, dev_res_pb).predict(X_tst)
        r5_eff_pb, _ = effective_clipped_reference(c_pb_m, r5_d_pb)
        r5_eff_mc, _ = effective_clipped_reference(c_mc_m, r5_d_mc)
        b05_mc = r5_eff_mc + Ridge(alpha=1.0).fit(X_dev, dev_res_mc).predict(X_tst)

        cg_r0_d = [cg_by_key[("D01_GSE314342", c, "R0")] for c in cids_d]
        cg_r5_d = [cg_by_key[("D01_GSE314342", c, "R5")] for c in cids_d]

        # Track S4a (known-perturbation unseen-donor on validation_benchmark: B04 IS eligible!)
        v_obs = d01_in[f"val_obs_pb_{d}"].astype(np.float64)
        v_b04 = d01_in[f"val_train3d_pb_holdout_{d}"].astype(np.float64)
        v_r5, _ = effective_clipped_reference(np.tile(c_pb_v, (len(val01_g), 1)), r5_d_pb)
        s4a_val_rows.append({
            "held_out_donor": d,
            "n_val_targets": len(val01_g),
            "B03_R5_3donor_val_pearson": evaluate_continuous_v13(v_obs, v_r5, g01, val01_g)["pearson_all_mean"],
            "B04_same_pert_3donor_val_pearson": evaluate_continuous_v13(v_obs, v_b04, g01, val01_g)["pearson_all_mean"],
        })

        # Per-donor Track S4b quick summary (SP@50 & Pearson)
        p_r5_d, _, def_d = summarize_decoding_defects_v13(cg_r5_d, g01, model_vocab)
        e4_cg_d = evaluate_e04a_pure_rank_null(obs_d_pb - r5_eff_pb, g01, [p.ordered_signed for p in p_r5_d], n_null_draws=1000, seed=20261203)
        e4_b5_d = evaluate_e04a_pure_rank_null(obs_d_pb - r5_eff_pb, g01, continuous_residual_to_ranked_signed(b05_res, g01), n_null_draws=1000, seed=20261203)
        donor_summaries[d] = {
            "n_targets": len(f60),
            "CellGemma_R5_SP50": e4_cg_d["by_K"]["50"]["signed_precision"],
            "B05_Ridge_R5_SP50": e4_b5_d["by_K"]["50"]["signed_precision"],
            "PureNull_SP50": e4_cg_d["by_K"]["50"]["pure_rank_null_sp"],
            "B03_R5_pearson": evaluate_continuous_v13(obs_d_pb, r5_eff_pb, g01, f60)["pearson_all_mean"],
            "B05_Ridge_pearson": evaluate_continuous_v13(obs_d_pb, r5_eff_pb + b05_res, g01, f60)["pearson_all_mean"],
            "EOS_rate_R5": def_d["eos_rate"],
        }
        nested_d, _ = compute_genuinely_nested_reference_draws(dev3_pb, c_pb_m, obs_d_pb)
        results["cpu_nested_reference_curves_20repeats"][f"D01_GSE314342_{d}"] = nested_d

        for i, tg in enumerate(f60):
            obs01_pb_map[(d, tg)] = obs_d_pb[i]
            obs01_mc_map[(d, tg)] = obs_d_mc[i]
        dev01_res_by_d[d] = dev_res_pb
        pooled_01["cids"].extend(cids_d)
        pooled_01["tgs"].extend(f60)
        pooled_01["cl"].extend(f60)  # Target-clustered C=60 across 4 donors!
        pooled_01["obs_pb"].append(obs_d_pb)
        pooled_01["obs_mc"].append(obs_d_mc)
        pooled_01["plin"].append(plin_d)
        pooled_01["c_pb"].append(c_pb_m)
        pooled_01["c_mc"].append(c_mc_m)
        pooled_01["c_ln"].append(c_ln_m)
        pooled_01["fdr"].append(fdr_d)
        pooled_01["tst"].append(tst_d)
        pooled_01["r5_pb"].append(np.tile(r5_d_pb, (len(f60), 1)))
        pooled_01["r5_mc"].append(np.tile(r5_d_mc, (len(f60), 1)))
        pooled_01["b05_pb"].append(r5_eff_pb + b05_res)
        pooled_01["b05_res"].append(b05_res)
        pooled_01["b05_mc"].append(b05_mc)
        pooled_01["b07_pb"].append(r5_eff_pb + b07_res)
        pooled_01["b07_res"].append(b07_res)
        pooled_01["cg_r0"].extend(cg_r0_d)
        pooled_01["cg_r5"].extend(cg_r5_d)

    c01_avg = np.mean([d01_in[f"ctrl_pb_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)
    d01_det = np.mean([d01_in[f"ctrl_det_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)
    dev01_blocks = [(slice(di * len(f60), (di + 1) * len(f60)), dev01_res_by_d[d]) for di, d in enumerate(("D1", "D2", "D3", "D4"))]

    res01 = evaluate_cohort_slice(
        "D01_GSE314342_TrackS4b_Full4DonorLODO_60x4", "CRISPRi_in_modality_primary_TrackS4b", g01, model_vocab,
        pooled_01["cids"], pooled_01["tgs"], pooled_01["cl"], np.vstack(pooled_01["obs_pb"]), np.vstack(pooled_01["c_pb"]),
        d01_in["ref_R0_external_pb"].astype(np.float64), np.vstack(pooled_01["r5_pb"]),
        dev01_res_by_d["D1"], np.vstack(pooled_01["b05_pb"]), np.vstack(pooled_01["b05_res"]),
        np.vstack(pooled_01["b07_pb"]), np.vstack(pooled_01["b07_res"]),
        pooled_01["cg_r0"], pooled_01["cg_r5"], hallmark_sets, c01_avg, d01_det,
        dev_res_r5_pb_blocks=dev01_blocks,
    )
    pie01 = eval_pie_cohort_complete(
        frozen_dir / "pie_gse314342_s2.npz", pooled_01["cids"], pooled_01["tgs"], pooled_01["cl"], g01,
        np.vstack(pooled_01["obs_pb"]), np.vstack(pooled_01["obs_mc"]), np.vstack(pooled_01["plin"]),
        np.vstack(pooled_01["c_mc"]), np.vstack(pooled_01["c_ln"]), np.vstack(pooled_01["fdr"]), np.vstack(pooled_01["tst"]),
        d01_in["ref_R0_pie_native_mpc"].astype(np.float64), d01_in["ref_R0_pie_measured_mask"].astype(bool),
        np.vstack(pooled_01["r5_mc"]), np.vstack(pooled_01["b05_mc"]),
    )
    res01["pie_native_scale_audit"] = {k: v for k, v in pie01.items() if not k.endswith("_for_pathways")}
    res01["state_task_eligible_audit"] = eval_state_cohort_complete(
        frozen_dir / "state_gse314342_s2.json", g01, obs01_mc_map,
        d01_in["ref_R0_pie_native_mpc"].astype(np.float64),
        {d: d01_in[f"ref_LODO_{d}_R5_mpc"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")},
        {f"TCell_CD4_{d}_Rest": d for d in ("D1", "D2", "D3", "D4")},
        ctrl_by_ctx={d: d01_in[f"ctrl_mpc_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")},
        evaluation_scale="native_mpc_clipped_refs",
        obs_pb_by_ctx_gene=obs01_pb_map,
        ctrl_pb_by_ctx={d: d01_in[f"ctrl_pb_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")},
        r0_pb_vec=d01_in["ref_R0_external_pb"].astype(np.float64),
        r5_pb_by_ctx={d: d01_in[f"ref_LODO_{d}_R5_pb"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")},
    )
    res01["per_donor_breakdown_TrackS4b"] = donor_summaries
    res01["Track_S4a_known_pert_unseen_donor_validation_B04_eligible"] = s4a_val_rows
    results["cohorts"]["D01_GSE314342_TrackS4b"] = res01
    print("Completed D01_GSE314342 evaluation.")

    # =========================================================================
    # INTERMEDIATE REFERENCE STRESS CURVE (100 frozen pairs x R0..R5 GPU!)
    # =========================================================================
    df_stress = pd.read_csv(ROOT / "04_splits" / "stage_c_s2_frozen_100_stress_curve_conditions.tsv", sep="\t")
    stress_out = {}
    for rlvl in ("R0", "R1", "R2", "R3", "R4", "R5"):
        sp_cg_all, r_ref_all, r_cg_all, eos_all = [], [], [], []
        for _, row in df_stress.iterrows():
            ds, cid, donor, st, tg = row["dataset_id"], row["condition_id"], row["donor"], row["stimulation_state"], row["perturbation_gene"]
            rec = cg_by_key[(ds, cid, rlvl)]
            eos_all.append(1.0 if rec.get("hit_eos") else 0.0)
            if ds == "D03_GSE273677":
                idx = cids03.index(cid)
                obs_v = d03_gt["obs_delta_pb19"][idx].astype(np.float64)
                ctrl_v = d03_in[f"ctrl_pb19_{st}"].astype(np.float64)
                ref_v = d03_in["ref_R0_external_pb"].astype(np.float64) if rlvl == "R0" else d03_in[f"ref_{rlvl}_pb"].astype(np.float64)
                gs = g03
            elif ds == "D02_GSE327644":
                idx = tst02_g.index(tg)
                obs_v = d02_gt["obs_delta_pb_Ctrl"][idx].astype(np.float64)
                ctrl_v = d02_in["ctrl_pb_Ctrl"].astype(np.float64)
                ref_v = d02_in["ref_R0_external_pb"].astype(np.float64) if rlvl == "R0" else d02_in[f"ref_Ctrl_{rlvl}_pb"].astype(np.float64)
                gs = g02
            else:
                idx = f60.index(tg)
                obs_v = d01_gt[f"obs_delta_pb_{donor}"][idx].astype(np.float64)
                ctrl_v = d01_in[f"ctrl_pb_{donor}"].astype(np.float64)
                ref_v = d01_in["ref_R0_external_pb"].astype(np.float64) if rlvl == "R0" else d01_in[f"ref_LODO_{donor}_{rlvl}_pb"].astype(np.float64)
                gs = g01
            eff_r, _ = effective_clipped_reference(ctrl_v[None, :], ref_v)
            p_o = parse_cellgemma_output(rec["raw_text"], gs, model_vocab=model_vocab)
            tr_o = bool(rec.get("truncated", not rec.get("hit_eos", False)))
            d_cg, _, _ = reconstruct_k562_official_exact([p_o], [tr_o], gs, ctrl_v[None, :], ref_v, apply_truncation_floor=True)
            e4 = evaluate_e04a_pure_rank_null((obs_v - eff_r[0])[None, :], gs, [p_o.ordered_signed], ks=(50,), n_null_draws=1000, seed=42)
            sp_cg_all.append(e4["by_K"]["50"]["signed_precision"])
            r_ref_all.append(pearson_nan(obs_v, eff_r[0]))
            r_cg_all.append(pearson_nan(obs_v, d_cg[0]))
        stress_out[rlvl] = {
            "n_conditions": len(df_stress),
            "ref_only_pearson_mean": round(float(np.nanmean(r_ref_all)), 5),
            "cellgemma_official_pearson_mean": round(float(np.nanmean(r_cg_all)), 5),
            "cellgemma_sp50_mean": round(float(np.mean(sp_cg_all)), 5),
            "cellgemma_eos_rate": round(float(np.mean(eos_all)), 4),
        }
    results["stress_curve_gpu_100conds_R1_R4"] = stress_out

    out_json = out_dir / "stage_c_confirmatory_results_v1_4.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    _render_stage_c_figure(results, out_dir / "stage_c_confirmatory_summary_v1_4.png")
    if ARTIFACT_DIR.exists():
        _render_stage_c_figure(results, ARTIFACT_DIR / "stage_c_confirmatory_summary_v1_4.png")
    print(f"=== STAGE C.3 CONFIRMATORY EVALUATION COMPLETE -> {out_json} ===")


def _render_stage_c_figure(res: dict[str, Any], out_png: Path):
    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 9.6, "axes.titleweight": "bold", "figure.dpi": 220})
    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.8), constrained_layout=True)

    # Panel A: Layer 2 PRIMARY Signed Precision@50 across all 3 cohorts (separating CRISPRi vs KO arm!)
    ax = axes[0, 0]
    cohorts_a = [
        ("D03\nEndoC-βH1\n(CRISPRi, C=22)", res["cohorts"]["D03_GSE273677"]),
        ("D01 T-Cell\n4-Donor LODO\n(CRISPRi, C=60)", res["cohorts"]["D01_GSE314342_TrackS4b"]),
        ("D02 Mac Ctrl\n(KO Arm, C=167)", res["cohorts"]["D02_GSE327644_CrossModality_KO"]["Ctrl"]),
        ("D02 Mac LPS\n(KO Arm, C=167)", res["cohorts"]["D02_GSE327644_CrossModality_KO"]["LPS"]),
    ]
    x = np.arange(len(cohorts_a))
    w = 0.24
    y_ridge = [c[1]["layer2_primary_e04a"]["B05_Ridge_R5"]["by_K"]["50"]["signed_precision"] for c in cohorts_a]
    y_cg5 = [c[1]["layer2_primary_e04a"]["CellGemma_R5"]["by_K"]["50"]["signed_precision"] for c in cohorts_a]
    y_null = [c[1]["layer2_primary_e04a"]["CellGemma_R5"]["by_K"]["50"]["pure_rank_null_sp"] for c in cohorts_a]
    b1 = ax.bar(x - w, y_ridge, width=w, color="#1d4ed8", label="B05 Ridge (R5)")
    b2 = ax.bar(x, y_cg5, width=w, color="#dc2626", label="CellGemma (R5)")
    b3 = ax.bar(x + w, y_null, width=w, color="#94a3b8", label="Pure 1,000-Draw Null")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cohorts_a], fontsize=7.8)
    ax.set_ylabel("Signed Precision@50 (Fixed /50 Denom.)")
    ax.set_title("A. Layer 2 PRIMARY: Signed Precision@50")
    ax.legend(fontsize=7.6, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.4)

    # Panel B: Layer 4 Continuous Pearson Delta (B02 vs B03 vs B05 vs CellGemma R5 official)
    ax = axes[0, 1]
    y_r0 = [c[1]["layer4_secondary_continuous"]["B02_R0_external_clipped"]["pearson_all_mean"] for c in cohorts_a]
    y_r5 = [c[1]["layer4_secondary_continuous"]["B03_R5_context_clipped"]["pearson_all_mean"] for c in cohorts_a]
    y_b5 = [c[1]["layer4_secondary_continuous"]["B05_Ridge_R5"]["pearson_all_mean"] for c in cohorts_a]
    y_cg = [c[1]["layer4_secondary_continuous"]["CellGemma_R5_k562_official"]["pearson_all_mean"] for c in cohorts_a]
    w4 = 0.20
    ax.bar(x - 1.5 * w4, y_r0, width=w4, color="#94a3b8", label="B02 Ext R0")
    ax.bar(x - 0.5 * w4, y_r5, width=w4, color="#64748b", label="B03 Context R5")
    ax.bar(x + 0.5 * w4, y_b5, width=w4, color="#1d4ed8", label="B05 Ridge R5")
    ax.bar(x + 1.5 * w4, y_cg, width=w4, color="#dc2626", label="CellGemma R5 Official")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cohorts_a], fontsize=7.8)
    ax.set_ylabel("Mean Pearson r vs Observed Δ")
    ax.set_title("B. Layer 4 Secondary: Continuous Transcriptome r")
    ax.legend(fontsize=7.3, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.4)

    # Panel C: Layer 3 Operational Output Integrity (EOS rate & Contradiction rate at 8,192 tokens)
    ax = axes[0, 2]
    eos_r5 = [100.0 * c[1]["layer3_operational_integrity"]["CellGemma_R5"]["eos_rate"] for c in cohorts_a]
    con_r5 = [100.0 * c[1]["layer3_operational_integrity"]["CellGemma_R5"]["frac_with_contradictions"] for c in cohorts_a]
    ax.bar(x - 0.18, eos_r5, width=0.35, color="#10b981", label="EOS Termination (%)")
    ax.bar(x + 0.18, con_r5, width=0.35, color="#f59e0b", label="Cross-Sign Contradictions (%)")
    for xi, (e, c_) in enumerate(zip(eos_r5, con_r5)):
        ax.text(xi - 0.18, e + 1.5, f"{e:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
        ax.text(xi + 0.18, c_ + 1.5, f"{c_:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cohorts_a], fontsize=7.8)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Percentage of Generations (%)")
    ax.set_title("C. Layer 3: Operational Output Integrity (8,192 Budget)")
    ax.legend(fontsize=7.6, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.4)

    # Panel D: Layer 1 Reference Stress Curve (100 frozen condition pairs, R0..R5 GPU!)
    ax = axes[1, 0]
    lvls = ["R0", "R1", "R2", "R3", "R4", "R5"]
    sc = res["stress_curve_gpu_100conds_R1_R4"]
    ax.plot(lvls, [sc[l]["ref_only_pearson_mean"] for l in lvls], "o-", lw=2.2, color="#1d4ed8", label="Matched Ref Only (Pearson r)")
    ax.plot(lvls, [sc[l]["cellgemma_official_pearson_mean"] for l in lvls], "s--", lw=2.2, color="#dc2626", label="CellGemma Official Dec. (Pearson r)")
    ax.set_ylabel("Mean Pearson r (100 Frozen Stress Conditions)")
    ax.set_title("D. Layer 1: Reference Budget Stress Curve (R0 → R5)")
    ax.legend(fontsize=7.6, frameon=True)
    ax.grid(True, ls="--", alpha=0.4)

    # Panel E: PIE Native-Scale (mpc) Full-Transcriptome vs DE Identification vs Conditional DE Recovery
    ax = axes[1, 1]
    pie_cohorts = [
        ("D03\nEndoC-βH1", res["cohorts"]["D03_GSE273677"].get("pie_native_scale_audit", {})),
        ("D01\nCD4+ T-Cell", res["cohorts"]["D01_GSE314342_TrackS4b"].get("pie_native_scale_audit", {})),
        ("D02\nMacrophage", res["cohorts"]["D02_GSE327644_CrossModality_KO"]["Pooled_TargetClustered"].get("pie_native_scale_audit", {})),
    ]
    xp = np.arange(len(pie_cohorts))
    y_pie_r = [c[1].get("on_exact_mpc_scale_all_genes", {}).get("PIE_delta_p_clipped") or 0.0 for c in pie_cohorts]
    y_b02_r = [c[1].get("on_exact_mpc_scale_all_genes", {}).get("B02_R0_pie_native_mpc") or 0.0 for c in pie_cohorts]
    y_de_rho = [c[1].get("conditional_post_selection_de_metrics_model_compatible_ONLY", {}).get("spearman_lfc_on_true_de_mean") or 0.0 for c in pie_cohorts]
    ax.bar(xp - 0.24, y_pie_r, width=0.23, color="#10b981", label="PIE Full-Trans. r (mpc)")
    ax.bar(xp, y_b02_r, width=0.23, color="#64748b", label="B02 Native-mpc R0 r")
    ax.bar(xp + 0.24, y_de_rho, width=0.23, color="#7c3aed", label="PIE Cond. True-DE ρ")
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.set_xticks(xp)
    ax.set_xticklabels([c[0] for c in pie_cohorts], fontsize=8.0)
    ax.set_ylabel("Correlation (r or Conditional Spearman ρ)")
    ax.set_title("E. PIE Native-Scale: Global vs Conditional DE Recovery")
    ax.legend(fontsize=7.3, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.4)

    # Panel F: 4-Donor LODO Generalization on D01_GSE314342 (Track S4b, 60 frozen targets per donor)
    ax = axes[1, 2]
    ds_d = res["cohorts"]["D01_GSE314342_TrackS4b"]["per_donor_breakdown_TrackS4b"]
    donors = ["D1", "D2", "D3", "D4"]
    xd = np.arange(len(donors))
    ax.bar(xd - 0.18, [ds_d[d]["B05_Ridge_R5_SP50"] for d in donors], width=0.35, color="#1d4ed8", label="B05 Ridge (3-Donor R5)")
    ax.bar(xd + 0.18, [ds_d[d]["CellGemma_R5_SP50"] for d in donors], width=0.35, color="#dc2626", label="CellGemma (3-Donor R5)")
    ax.set_xticks(xd)
    ax.set_xticklabels([f"Holdout {d}\n(n=60)" for d in donors], fontsize=8.0)
    ax.set_ylabel("Signed Precision@50 (Unseen Pert. & Donor)")
    ax.set_title("F. Track S4b: 4-Donor LODO Generalization (GSE314342)")
    ax.legend(fontsize=7.6, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.4)

    fig.suptitle("CellPerturb-Audit — Stage C Confirmatory Multi-Cohort Audit (S2 Full 4-Donor LODO, n=249 Targets)", fontsize=13, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
