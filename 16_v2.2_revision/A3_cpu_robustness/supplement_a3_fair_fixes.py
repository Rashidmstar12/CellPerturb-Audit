"""Fast addendum to Stage A3 CPU Robustness:
1. Fair test-cohort-SD z-scoring + 50-perm row-shuffled control + paired sign-flip p-value for cross-cohort zero-shot transfer Ridge (A3.1d).
2. Direct-target-excluded PIE |Delta p| / Ridge / R0 AUPRC & conditional log2FC rho + gene-set overlap between Donor_ModT_FDR05 and CellLevel_Wilcoxon_4of4 (A3.2).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "07_src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluation.evaluate_stage_c_confirmatory import build_7_features_generic
from evaluation.stage_c_stats import bh_fdr, effective_clipped_reference, paired_cluster_inference_v14, spearman_nan
from evaluation.stage_d_nb45_v19_second_depth_remediation import fast_sp50
from evaluation.stage_d_part1_integrity_engine_stats import _build_cohort_objects, _load_common

OUT_DIR = Path(__file__).resolve().parent


def main() -> None:
    common = _load_common(REPO)
    cohorts = _build_cohort_objects(REPO, common)
    in_dir = REPO / "09_analysis" / "stage_c_inputs"
    z3 = np.load(in_dir / "stage_c_gse273677_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    z2 = np.load(in_dir / "stage_c_gse327644_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    z1 = np.load(in_dir / "stage_c_gse314342_inputs_LEAKAGE_FREE.npz", allow_pickle=True)

    # 1. Fair cross-cohort zero-shot transfer Ridge (50-perm row shuffle + paired p)
    def get_pack(tag: str):
        if tag == "D03":
            g = [str(x) for x in z3["genes"].tolist()]
            g2i = {x: i for i, x in enumerate(g)}
            ext = [z3[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]
            dc_ids = [str(x) for x in z3["dev_cids"].tolist()]
            dc = np.vstack([z3["ctrl_pb19_" + x.split("::")[1]].astype(np.float64) for x in dc_ids])
            dt = [x.split("::")[2].upper() for x in dc_ids]
            dr = z3["dev_delta_pb19"].astype(np.float64) - effective_clipped_reference(dc, z3["ref_R5_pb"].astype(np.float64))[0]
            Xd = build_7_features_generic(dt, [x.split("::")[1] for x in dc_ids], ["GWAS", "RQC"], dc, ext, g2i)[:, :5]
            tc = cohorts["D03"]["ctrl_pb"]
            tt = cohorts["D03"]["tgs"]
            t_libs = [x.split("::")[1] for x in cohorts["D03"]["cids"]]
            Xt = build_7_features_generic(tt, t_libs, ["GWAS", "RQC"], tc, ext, g2i)[:, :5]
            return g, Xd, dr, Xt, cohorts["D03"]["obs_pb"] - cohorts["D03"]["r5_eff_pb"], tt
        if tag in ("D02_Ctrl", "D02_LPS"):
            st = tag.split("_")[1]
            g = [str(x) for x in z2["genes"].tolist()]
            g2i = {x: i for i, x in enumerate(g)}
            ext = [z2[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]
            dt = [str(x).upper() for x in z2["dev_genes"].tolist()]
            dc = np.tile(z2[f"ctrl_pb_{st}"].astype(np.float64), (len(dt), 1))
            dr = z2[f"dev_delta_pb_{st}"].astype(np.float64) - effective_clipped_reference(dc, z2[f"ref_{st}_R5_pb"].astype(np.float64))[0]
            Xd = build_7_features_generic(dt, [st] * len(dt), [st], dc, ext, g2i)[:, :5]
            tc = cohorts[tag]["ctrl_pb"]
            tt = cohorts[tag]["tgs"]
            Xt = build_7_features_generic(tt, [st] * len(tt), [st], tc, ext, g2i)[:, :5]
            return g, Xd, dr, Xt, cohorts[tag]["obs_pb"] - cohorts[tag]["r5_eff_pb"], tt
        # D01_D1
        g = [str(x) for x in z1["genes"].tolist()]
        g2i = {x: i for i, x in enumerate(g)}
        ext = [z1[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]
        dt = [str(x).upper() for x in z1["dev_genes"].tolist()]
        tr_c = np.tile(np.mean([z1[f"ctrl_pb_{td}"].astype(np.float64) for td in ("D2", "D3", "D4")], axis=0), (len(dt), 1))
        dr = z1["dev3_pb_holdout_D1"].astype(np.float64) - effective_clipped_reference(tr_c, z1["ref_LODO_D1_R5_pb"].astype(np.float64))[0]
        Xd = build_7_features_generic(dt, ["Rest"] * len(dt), ["Rest"], tr_c, ext, g2i)[:, :5]
        tc = np.tile(z1["ctrl_pb_D1"].astype(np.float64), (60, 1))
        tt = [str(x).upper() for x in z1["frozen60_genes"].tolist()]
        Xt = build_7_features_generic(tt, ["Rest"] * 60, ["Rest"], tc, ext, g2i)[:, :5]
        return g, Xd, dr, Xt, (cohorts["D01"]["obs_pb"] - cohorts["D01"]["r5_eff_pb"])[:60], tt

    rng = np.random.default_rng(20261218)
    fair_xfers = []
    for tr_k, te_k in (("D02_Ctrl", "D01_D1"), ("D01_D1", "D02_Ctrl"), ("D01_D1", "D02_LPS"), ("D02_Ctrl", "D03"), ("D01_D1", "D03")):
        gt, Xd, dr, _, _, _ = get_pack(tr_k)
        ge, _, dr_te, Xt, obs_te, cl_te = get_pack(te_k)
        gti = {x: i for i, x in enumerate(gt)}
        gei = {x: i for i, x in enumerate(ge)}
        sh = sorted(set(gti) & set(gei))
        it = np.array([gti[x] for x in sh], dtype=int)
        ie = np.array([gei[x] for x in sh], dtype=int)
        tr_sd = dr[:, it].std(axis=0)
        te_sd = dr_te[:, ie].std(axis=0)
        ytr_z = np.where((tr_sd > 1e-4)[None, :], dr[:, it] / np.maximum(tr_sd, 1e-4)[None, :], 0.0)
        yte_z = np.where((te_sd > 1e-4)[None, :], obs_te[:, ie] / np.maximum(te_sd, 1e-4)[None, :], 0.0)
        pr_z = Ridge(alpha=1.0).fit(Xd, ytr_z).predict(Xt)
        sp_obs, sps_obs = fast_sp50(yte_z, pr_z)
        sh_means = []
        sh_per_row = np.zeros(len(Xt), dtype=np.float64)
        for _ in range(50):
            perm = rng.permutation(len(Xt))
            sm, sr = fast_sp50(yte_z, pr_z[perm])
            sh_means.append(sm)
            sh_per_row += np.asarray(sr) / 50.0
        inf = paired_cluster_inference_v14(np.asarray(sps_obs), sh_per_row, cl_te, n_resamples=2000, seed=42)
        rec = {
            "transfer": f"{tr_k}->{te_k}",
            "n_shared_genes": len(sh),
            "fair_testSD_z_sp50": sp_obs,
            "row_shuf_z_sp50_mean": round(float(np.mean(sh_means)), 5),
            "diff_vs_shuf_pp": round((sp_obs - float(np.mean(sh_means))) * 100.0, 3),
            "perm_p_vs_shuf": inf["mc_perm_p_two_sided"],
            "ci95_pp": [round(inf["ci95_low"] * 100.0, 3), round(inf["ci95_high"] * 100.0, 3)],
        }
        fair_xfers.append(rec)
        print("[A3.1d FAIR]", json.dumps(rec))

    # 2. Direct-target-excluded check & Wilcoxon_4of4 vs ModT_FDR05 overlap on D01
    g1 = [str(g) for g in z1_in["genes"].tolist()] if "z1_in" in locals() else [str(g) for g in z1["genes"].tolist()]
    z1_gt = np.load(in_dir / "CUSTODIAN_ONLY_stage_c_gse314342_frozen60_dual_gt.npz", allow_pickle=True)
    pie_z = np.load(REPO / "08_predictions" / "stage_c_s2_frozen" / "pie_gse314342_s2.npz", allow_pickle=True)
    f60 = [str(g) for g in z1["frozen60_genes"].tolist()]
    g2i1 = {g: i for i, g in enumerate(g1)}
    obs_mc = np.stack([z1_gt[f"obs_delta_mpc_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)
    mean_mc = obs_mc.mean(axis=0)
    var_mc = obs_mc.var(axis=0, ddof=1)
    act = np.any(obs_mc != 0.0, axis=0)
    s0_sq = float(np.median(var_mc[act & (var_mc > 0)]))
    s_mod = np.sqrt((4.0 * s0_sq + 3.0 * var_mc) / 7.0)
    t_mod = np.where(act & (s_mod > 0), mean_mc / (s_mod / 2.0), 0.0)
    p_mod = np.where(act, 2.0 * student_t.sf(np.abs(t_mod), df=7.0), 1.0)
    fdr_mod = np.ones_like(p_mod)
    for i in range(60):
        m = act[i]
        if m.any():
            fdr_mod[i, m] = bh_fdr(p_mod[i, m])
    mod_sig = (fdr_mod < 0.05) & act
    wilc_4d = np.stack([(z1_gt[f"de_fdr_{d}"].astype(np.float64) < 0.05) & z1_gt[f"de_tested_{d}"].astype(bool) for d in ("D1", "D2", "D3", "D4")], axis=0)
    w_any = wilc_4d.any(axis=0)
    w_4 = wilc_4d.sum(axis=0) == 4
    ov = {
        "n_mod_sig": int(mod_sig.sum()),
        "n_wilc_4of4": int(w_4.sum()),
        "mod_vs_w4_intersection": int((mod_sig & w_4).sum()),
        "mod_vs_w4_jaccard": round(int((mod_sig & w_4).sum()) / max(int((mod_sig | w_4).sum()), 1), 4),
        "mod_vs_wany_intersection": int((mod_sig & w_any).sum()),
        "mod_vs_wany_jaccard": round(int((mod_sig & w_any).sum()) / max(int((mod_sig | w_any).sum()), 1), 4),
    }

    # Direct-target-excluded prospective AUPRC on ModT_FDR05
    pg = [str(g).upper() for g in pie_z["genes"].tolist()]
    pg2i = {g: i for i, g in enumerate(pg)}
    sh_g1 = [i for i, g in enumerate(g1) if g.upper() in pg2i]
    sh_p = [pg2i[g1[i].upper()] for i in sh_g1]
    c2i = {str(c): i for i, c in enumerate(pie_z["condition_ids"].tolist())}
    dp_4d = np.array([[pie_z["delta_p_pred"][c2i[f"D01_GSE314342::{d}_Rest::{g}::CRISPRi"], sh_p] for g in f60] for d in ("D1", "D2", "D3", "D4")], dtype=np.float64)
    pie_abs = np.abs(dp_4d.mean(axis=0))
    lfc_4d = np.array([[pie_z["lfc_pred"][c2i[f"D01_GSE314342::{d}_Rest::{g}::CRISPRi"], sh_p] for g in f60] for d in ("D1", "D2", "D3", "D4")], dtype=np.float64)
    pred_lfc = lfc_4d.mean(axis=0)
    ctrl_lin = np.mean([z1[f"ctrl_lin_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)[sh_g1]
    pert_lin = np.mean([z1_gt[f"pert_lin_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)[:, sh_g1]
    obs_lfc = np.log2((pert_lin + 1e-4) / (ctrl_lin[None, :] + 1e-4))
    keep_nt = np.ones((60, len(sh_g1)), dtype=bool)
    sh_pos = {gi: p for p, gi in enumerate(sh_g1)}
    for i, g in enumerate(f60):
        if g in g2i1 and g2i1[g] in sh_pos:
            keep_nt[i, sh_pos[g2i1[g]]] = False
    y_nt = mod_sig[:, sh_g1][keep_nt].astype(int)
    ap_nt = float(average_precision_score(y_nt, pie_abs[keep_nt]))
    prev_nt = float(y_nt.mean())
    w4_nt = w_4[:, sh_g1][keep_nt].astype(bool)
    w4_full = w_4[:, sh_g1]
    w4_rho_full = round(spearman_nan(obs_lfc[w4_full], pred_lfc[w4_full]), 4)
    w4_rho_nt = round(spearman_nan(obs_lfc[keep_nt][w4_nt], pred_lfc[keep_nt][w4_nt]), 4)
    w4_dt_cnt = int(w_4[:, sh_g1].sum() - w4_nt.sum())
    dte = {
        "mod_t_fdr05_nontarget_n_pos": int(y_nt.sum()),
        "mod_t_fdr05_nontarget_prev_pct": round(prev_nt * 100.0, 4),
        "mod_t_fdr05_nontarget_PIE_abs_dp_AUPRC": round(ap_nt, 5),
        "mod_t_fdr05_nontarget_PIE_abs_dp_fold_enr": round(ap_nt / prev_nt, 2),
        "wilc_4of4_direct_targets": w4_dt_cnt,
        "wilc_4of4_cond_rho_full": w4_rho_full,
        "wilc_4of4_cond_rho_nontarget": w4_rho_nt,
    }
    print("[A3.2 OVERLAP]", json.dumps(ov))
    print("[A3.2 DTE]", json.dumps(dte))

    out = {"fair_cross_cohort_transfers": fair_xfers, "de_overlap": ov, "direct_target_excluded_d01": dte}
    (OUT_DIR / "stage_a3_cpu_fair_addendum.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
