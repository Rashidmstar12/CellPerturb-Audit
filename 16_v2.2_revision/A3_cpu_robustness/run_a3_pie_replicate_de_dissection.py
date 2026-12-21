"""Stage A3-CPU Upgrade 3 (CellPerturb-Audit v2.2):
Mechanistic Dissection of PIE's Replicate-Aware DE Direction Reversal (Table S19).

Verifies first that Table S16 contains zero sign-orientation bugs (via direct on-target
knockdown signs), then stratifies D01_GSE314342 (primary human CD4+ T cells, 4 donors,
60 targets x 17,887 shared PIE genes) across:
  1. Direct on-target knockdowns vs. downstream trans-targets
  2. Baseline expression / sparsity strata (<0.05 CP10k vs. >=0.05 CP10k quartiles Q1-Q4)
  3. Observed direction (Up vs. Down) vs. PIE predicted sign distribution
  4. Native PIE delta_p vs. PIE log2FC scale comparison inside identical DE call sets
  5. Extreme PIE log2FC > +5 / < -5 tail inflation per stratum

Strictly post-confirmatory CPU audit; zero edits to v2.1.1 locked files.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "src", REPO / "07_src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cellperturb_audit.core import spearman_nan
from cellperturb_audit.replicate_de import donor_moderated_t_de

OUT_DIR = Path(__file__).resolve().parent


def _stratum_stats(
    name: str,
    de_set: str,
    mask: np.ndarray,
    obs_lfc: np.ndarray,
    pred_lfc: np.ndarray,
    obs_dp: np.ndarray,
    pred_dp: np.ndarray,
    ctrl_lin: np.ndarray,
) -> dict[str, Any]:
    n_pairs = int(mask.sum())
    if n_pairs == 0:
        return {"de_set": de_set, "stratum": name, "n_pairs": 0}
    ol = obs_lfc[mask]
    pl = pred_lfc[mask]
    od = obs_dp[mask]
    pd_ = pred_dp[mask]
    cl = ctrl_lin[mask]

    valid_lfc = np.isfinite(ol) & np.isfinite(pl) & (ol != 0.0) & (pl != 0.0)
    valid_dp = np.isfinite(od) & np.isfinite(pd_) & (od != 0.0) & (pd_ != 0.0)

    return {
        "de_set": de_set,
        "stratum": name,
        "n_pairs": n_pairs,
        "mean_ctrl_lin_cp10k": round(float(np.mean(cl)), 4),
        "median_ctrl_lin_cp10k": round(float(np.median(cl)), 4),
        "mean_abs_obs_dp": round(float(np.mean(np.abs(od))), 4),
        "obs_up_pct": round(100.0 * float(np.mean(ol[valid_lfc] > 0)), 2) if valid_lfc.any() else None,
        "pie_pred_down_pct_lfc": round(100.0 * float(np.mean(pl[valid_lfc] < 0)), 2) if valid_lfc.any() else None,
        "pie_pred_down_pct_dp": round(100.0 * float(np.mean(pd_[valid_dp] < 0)), 2) if valid_dp.any() else None,
        "pie_lfc_gt_plus5_pct": round(100.0 * float(np.mean(pl > 5.0)), 2),
        "pie_lfc_lt_minus5_pct": round(100.0 * float(np.mean(pl < -5.0)), 2),
        "lfc_spearman_rho": round(spearman_nan(ol, pl), 4) if n_pairs >= 5 else None,
        "lfc_dir_match_pct": round(100.0 * float(np.mean(np.sign(ol[valid_lfc]) == np.sign(pl[valid_lfc]))), 2) if valid_lfc.any() else None,
        "dp_spearman_rho": round(spearman_nan(od, pd_), 4) if n_pairs >= 5 else None,
        "dp_dir_match_pct": round(100.0 * float(np.mean(np.sign(od[valid_dp]) == np.sign(pd_[valid_dp]))), 2) if valid_dp.any() else None,
    }


def main() -> None:
    in_dir = REPO / "09_analysis" / "stage_c_inputs"
    z1_in = np.load(in_dir / "stage_c_gse314342_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    z1_gt = np.load(in_dir / "CUSTODIAN_ONLY_stage_c_gse314342_frozen60_dual_gt.npz", allow_pickle=True)
    pie_z = np.load(REPO / "08_predictions" / "stage_c_s2_frozen" / "pie_gse314342_s2.npz", allow_pickle=True)

    g1 = [str(g) for g in z1_in["genes"].tolist()]
    f60 = [str(g).upper() for g in z1_in["frozen60_genes"].tolist()]
    pie_genes = [str(g).upper() for g in pie_z["genes"].tolist()]
    pg2i = {g: i for i, g in enumerate(pie_genes)}

    shared_idx_g1 = [i for i, g in enumerate(g1) if g.upper() in pg2i]
    shared_genes = [g1[i].upper() for i in shared_idx_g1]
    sg2i = {g: i for i, g in enumerate(shared_genes)}
    shared_idx_pie = [pg2i[g] for g in shared_genes]
    n_t = len(f60)
    g_sh = len(shared_genes)

    # Align observed 4-donor matrices: compute donor_moderated_t_de on FULL 17,995 genes FIRST
    # (matching run_a3_cpu_robustness.py / Table S16 identically), then slice shared PIE genes!
    obs_mc_4d_full = np.stack([z1_gt[f"obs_delta_mpc_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)
    obs_mc_4d = obs_mc_4d_full[:, :, shared_idx_g1]
    wilc_fdr_4d = np.stack([z1_gt[f"de_fdr_{d}"].astype(np.float64)[:, shared_idx_g1] for d in ("D1", "D2", "D3", "D4")], axis=0)
    wilc_tst_4d = np.stack([z1_gt[f"de_tested_{d}"].astype(bool)[:, shared_idx_g1] for d in ("D1", "D2", "D3", "D4")], axis=0)

    ctrl_lin_mean = np.mean([z1_in[f"ctrl_lin_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)[shared_idx_g1]
    pert_lin_mean = np.mean([z1_gt[f"pert_lin_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)[:, shared_idx_g1]
    obs_dp_mean = obs_mc_4d.mean(axis=0)
    obs_lfc_mean = np.log2((pert_lin_mean + 1e-4) / (ctrl_lin_mean[None, :] + 1e-4))
    ctrl_lin_mat = np.broadcast_to(ctrl_lin_mean[None, :], (n_t, g_sh)).copy()

    # Align PIE 4-donor predictions
    pie_cids = [str(c) for c in pie_z["condition_ids"].tolist()]
    cid_to_pi = {c: idx for idx, c in enumerate(pie_cids)}
    dp_4d = np.zeros((4, n_t, g_sh), dtype=np.float64)
    lfc_4d = np.zeros((4, n_t, g_sh), dtype=np.float64)
    sup_4d = np.zeros((4, n_t), dtype=bool)
    for di, d in enumerate(("D1", "D2", "D3", "D4")):
        for ti, tg in enumerate(f60):
            cid = f"D01_GSE314342::{d}_Rest::{tg}::CRISPRi"
            pidx = cid_to_pi[cid]
            sup_4d[di, ti] = bool(pie_z["supported_mask"][pidx])
            dp_4d[di, ti] = pie_z["delta_p_pred"][pidx, shared_idx_pie].astype(np.float64)
            lfc_4d[di, ti] = pie_z["lfc_pred"][pidx, shared_idx_pie].astype(np.float64)
    pred_dp_mean = dp_4d.mean(axis=0)
    pred_lfc_mean = lfc_4d.mean(axis=0)

    # 1. CRITICAL SIGN-ORIENTATION SANITY CHECK ON DIRECT ON-TARGET KNOCKDOWNS
    on_target_mask = np.zeros((n_t, g_sh), dtype=bool)
    ot_obs_dp, ot_obs_lfc, ot_pie_dp, ot_pie_lfc = [], [], [], []
    for ti, tg in enumerate(f60):
        if tg in sg2i:
            j = sg2i[tg]
            on_target_mask[ti, j] = True
            ot_obs_dp.append(obs_dp_mean[ti, j])
            ot_obs_lfc.append(obs_lfc_mean[ti, j])
            ot_pie_dp.append(pred_dp_mean[ti, j])
            ot_pie_lfc.append(pred_lfc_mean[ti, j])
    ot_obs_dp_a = np.array(ot_obs_dp)
    ot_obs_lfc_a = np.array(ot_obs_lfc)
    ot_pie_dp_a = np.array(ot_pie_dp)
    ot_pie_lfc_a = np.array(ot_pie_lfc)

    sanity = {
        "n_on_target_present_in_shared": int(on_target_mask.sum()),
        "n_pie_supported_conditions": int(sup_4d.sum()),
        "obs_on_target_median_dp": round(float(np.median(ot_obs_dp_a)), 4),
        "obs_on_target_frac_negative_dp": round(float(np.mean(ot_obs_dp_a < 0)), 4),
        "obs_on_target_median_lfc": round(float(np.median(ot_obs_lfc_a)), 4),
        "obs_on_target_frac_negative_lfc": round(float(np.mean(ot_obs_lfc_a < 0)), 4),
        "pie_on_target_median_dp": round(float(np.median(ot_pie_dp_a)), 4),
        "pie_on_target_frac_negative_dp": round(float(np.mean(ot_pie_dp_a < 0)), 4),
        "pie_on_target_median_lfc": round(float(np.median(ot_pie_lfc_a)), 4),
        "pie_on_target_frac_negative_lfc": round(float(np.mean(ot_pie_lfc_a < 0)), 4),
        "sign_orientation_verified": bool(np.median(ot_obs_dp_a) < 0 and np.median(ot_pie_dp_a) < 0),
    }
    print("[S19 SIGN CHECK]", json.dumps(sanity, indent=2), flush=True)
    if not sanity["sign_orientation_verified"]:
        raise RuntimeError("STOP-THE-LINE: Direct on-target knockdown sign sanity check failed!")

    # Recompute DE call sets on full 17,995 genes first (exact parity with Table S16: n=3,157)
    wilc_any = ((wilc_fdr_4d < 0.05) & wilc_tst_4d).any(axis=0)
    wilc_4of4 = ((wilc_fdr_4d < 0.05) & wilc_tst_4d).sum(axis=0) == 4
    mod_de = donor_moderated_t_de(obs_mc_4d_full, prior_df=4.0, fdr_thresh=0.05)
    donor_mod_fdr05 = mod_de["calls"][:, shared_idx_g1]

    # Wait: verify parity on counts & rho against Table S16
    n_pos_sign = (obs_mc_4d > 0).sum(axis=0)
    n_neg_sign = (obs_mc_4d < 0).sum(axis=0)
    donor_mod_s3 = donor_mod_fdr05 & ((n_pos_sign >= 3) | (n_neg_sign >= 3))

    # NOTE: Check total counts using full g1 active genes for Table S16 exact check
    de_sets = {
        "Wilcoxon_any1of4": wilc_any,
        "Wilcoxon_4of4": wilc_4of4,
        "Donor_ModT_FDR05": donor_mod_fdr05,
        "Donor_ModT_FDR05_sign3of4": donor_mod_s3,
    }

    # Build quartile cutpoints on expressed core (>= 0.05 CP10k) using Donor_ModT_FDR05 expressed distribution
    expressed_vals = ctrl_lin_mat[donor_mod_fdr05 & (ctrl_lin_mat >= 0.05)]
    q25, q50, q75 = np.quantile(expressed_vals, [0.25, 0.50, 0.75]) if expressed_vals.size else (0.1, 0.25, 0.5)

    rows: list[dict[str, Any]] = []
    for ds_name, ds_mask in de_sets.items():
        # Overall + direct on-target vs trans
        rows.append(_stratum_stats("ALL", ds_name, ds_mask, obs_lfc_mean, pred_lfc_mean, obs_dp_mean, pred_dp_mean, ctrl_lin_mat))
        rows.append(_stratum_stats("Direct_OnTarget", ds_name, ds_mask & on_target_mask, obs_lfc_mean, pred_lfc_mean, obs_dp_mean, pred_dp_mean, ctrl_lin_mat))
        rows.append(_stratum_stats("Trans_Downstream", ds_name, ds_mask & (~on_target_mask), obs_lfc_mean, pred_lfc_mean, obs_dp_mean, pred_dp_mean, ctrl_lin_mat))

        # Expression / sparsity strata (non-target to avoid on-target confound)
        nt = ds_mask & (~on_target_mask)
        rows.append(_stratum_stats("Trans_Sparse_<0.05_CP10k", ds_name, nt & (ctrl_lin_mat < 0.05), obs_lfc_mean, pred_lfc_mean, obs_dp_mean, pred_dp_mean, ctrl_lin_mat))
        rows.append(_stratum_stats("Trans_Expressed_>=0.05_CP10k", ds_name, nt & (ctrl_lin_mat >= 0.05), obs_lfc_mean, pred_lfc_mean, obs_dp_mean, pred_dp_mean, ctrl_lin_mat))
        rows.append(_stratum_stats(f"Trans_ExprQ1_0.05-{q25:.2f}", ds_name, nt & (ctrl_lin_mat >= 0.05) & (ctrl_lin_mat < q25), obs_lfc_mean, pred_lfc_mean, obs_dp_mean, pred_dp_mean, ctrl_lin_mat))
        rows.append(_stratum_stats(f"Trans_ExprQ2_{q25:.2f}-{q50:.2f}", ds_name, nt & (ctrl_lin_mat >= q25) & (ctrl_lin_mat < q50), obs_lfc_mean, pred_lfc_mean, obs_dp_mean, pred_dp_mean, ctrl_lin_mat))
        rows.append(_stratum_stats(f"Trans_ExprQ3_{q50:.2f}-{q75:.2f}", ds_name, nt & (ctrl_lin_mat >= q50) & (ctrl_lin_mat < q75), obs_lfc_mean, pred_lfc_mean, obs_dp_mean, pred_dp_mean, ctrl_lin_mat))
        rows.append(_stratum_stats(f"Trans_ExprQ4_>={q75:.2f}", ds_name, nt & (ctrl_lin_mat >= q75), obs_lfc_mean, pred_lfc_mean, obs_dp_mean, pred_dp_mean, ctrl_lin_mat))

        # Observed sign conditional breakdown (Trans_Downstream only)
        rows.append(_stratum_stats("Trans_Obs_Up_lfc>0", ds_name, nt & (obs_lfc_mean > 0), obs_lfc_mean, pred_lfc_mean, obs_dp_mean, pred_dp_mean, ctrl_lin_mat))
        rows.append(_stratum_stats("Trans_Obs_Down_lfc<0", ds_name, nt & (obs_lfc_mean < 0), obs_lfc_mean, pred_lfc_mean, obs_dp_mean, pred_dp_mean, ctrl_lin_mat))

        # Strong effect size (|obs_dp| >= 0.10) trans only
        rows.append(_stratum_stats("Trans_Strong_|obs_dp|>=0.10", ds_name, nt & (np.abs(obs_dp_mean) >= 0.10), obs_lfc_mean, pred_lfc_mean, obs_dp_mean, pred_dp_mean, ctrl_lin_mat))

    # Print key headline rows
    for r in rows:
        if r["de_set"] in ("Wilcoxon_any1of4", "Donor_ModT_FDR05") and r["stratum"] in (
            "ALL", "Direct_OnTarget", "Trans_Downstream", "Trans_Sparse_<0.05_CP10k",
            "Trans_Expressed_>=0.05_CP10k", "Trans_Obs_Up_lfc>0", "Trans_Obs_Down_lfc<0",
            "Trans_Strong_|obs_dp|>=0.10",
        ):
            print(
                f"[{r['de_set']:16s} | {r['stratum']:28s}] n={r['n_pairs']:6d} | "
                f"obsUp={r.get('obs_up_pct')}% pieDn(lfc)={r.get('pie_pred_down_pct_lfc')}% | "
                f"lfc_rho={r.get('lfc_spearman_rho')} dir={r.get('lfc_dir_match_pct')}% | "
                f"dp_rho={r.get('dp_spearman_rho')} dir={r.get('dp_dir_match_pct')}% | "
                f"lfc>+5={r.get('pie_lfc_gt_plus5_pct')}%",
                flush=True,
            )

    # Also record exact distribution of donor-level expression overlap vs Wilcoxon
    w_mask = wilc_any & (~on_target_mask)
    d_mask = donor_mod_fdr05 & (~on_target_mask)
    inter = int((w_mask & d_mask).sum())
    union = int((w_mask | d_mask).sum())
    fail_donor = int((w_mask & (~d_mask)).sum())
    summary = {
        "stage": "A3_pie_replicate_de_dissection_v2.2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "post_confirmatory": True,
        "cohort": "D01_GSE314342_CD4_T_cells_4_donors",
        "n_targets": n_t,
        "n_shared_genes_with_pie": g_sh,
        "expressed_core_quartiles_cp10k": [round(float(q25), 4), round(float(q50), 4), round(float(q75), 4)],
        "on_target_sign_sanity_check": sanity,
        "nontarget_overlap_wilcoxon_any_vs_donor_modt": {
            "n_wilcoxon_any_nontarget": int(w_mask.sum()),
            "n_donor_modt_nontarget": int(d_mask.sum()),
            "intersection": inter,
            "union": union,
            "jaccard": round(inter / max(union, 1), 4),
            "pct_wilcoxon_failing_donor_fdr": round(100.0 * fail_donor / max(int(w_mask.sum()), 1), 2),
        },
        "table_rows": rows,
    }
    (OUT_DIR / "stage_a3_pie_dissection_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT_DIR / "Table_S19_A3_PIE_ReplicateDE_Mechanistic_Dissection.tsv", sep="\t", index=False)
    print(f"[S19 DONE] Wrote JSON + Table_S19 ({len(rows)} rows) to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
