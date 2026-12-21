"""Stage A3 CPU Robustness (CellPerturb-Audit v2.2):
  1. Information-Access-Matched Linear & Aggregate-Only Controls (resolving Ridge vs CellGemma asymmetry):
     - A3.1a: Zero-pairing aggregate R5-only (matches CellGemma aggregate prompt mean)
     - A3.1b: Zero-feature dev-residual variance/mean-only priors (aggregate summary only, 0 paired outcomes)
     - A3.1c: Target-permuted TRAINING Ridge (20 fits: shuffles y_dev during fit, destroying (x,y) pairing)
     - A3.1d: Zero-shot Cross-Cohort External-Transfer Ridge (train on OTHER cohort over 17,995 shared genes!)
     - A3.1e: Nested Ridge sample-budget learning curve (R1 5% .. R5 100%, both raw & z-scored SP@50)
  2. Replicate-Aware Differential Expression Sensitivity on 4-Donor Primary CD4+ T cells (D01_GSE314342):
     - Computes donor-level paired pseudobulk DE (one-sample t-test & empirical-Bayes moderated t across D1-D4)
     - Compares against cell-level Wilcoxon DE labels (overlap, prevalence, Jaccard)
     - Re-evaluates PIE |Delta p|, PIE p(DE), external R0, Ridge R5, and CellGemma R5 on replicate-aware DE!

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
from scipy.stats import t as student_t
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "07_src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluation.evaluate_stage_b3 import summarize_decoding_defects_v13
from evaluation.evaluate_stage_c_confirmatory import build_7_features_generic
from evaluation.stage_c_stats import (
    bh_fdr,
    effective_clipped_reference,
    pearson_nan,
    spearman_nan,
)
from evaluation.stage_d_nb45_v19_second_depth_remediation import (
    fast_sp50,
    sp50_from_signed_lists,
)
from evaluation.stage_d_part1_integrity_engine_stats import (
    _build_cohort_objects,
    _load_common,
)

OUT_DIR = Path(__file__).resolve().parent


def _prep_cohort_dev_test(data_root: Path, common: dict[str, Any], cohorts: dict[str, Any]) -> dict[str, dict[str, Any]]:
    in_dir = data_root / "09_analysis" / "stage_c_inputs"
    packs: dict[str, dict[str, Any]] = {}

    # D03
    z3 = np.load(in_dir / "stage_c_gse273677_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    g3 = [str(g) for g in z3["genes"].tolist()]
    g2i3 = {g: i for i, g in enumerate(g3)}
    ext3 = [z3[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]
    dev_cids3 = [str(x) for x in z3["dev_cids"].tolist()]
    dev_libs3 = [x.split("::")[1] for x in dev_cids3]
    dev_tgs3 = [x.split("::")[2].upper() for x in dev_cids3]
    tst_cids3 = [str(x) for x in z3["sealed_test_cids"].tolist()]
    tst_libs3 = [x.split("::")[1] for x in tst_cids3]
    tst_tgs3 = [x.split("::")[2].upper() for x in tst_cids3]
    dev_ctrl3 = np.vstack([z3[f"ctrl_pb19_{lb}"].astype(np.float64) for lb in dev_libs3])
    tst_ctrl3 = np.vstack([z3[f"ctrl_pb19_{lb}"].astype(np.float64) for lb in tst_libs3])
    r5_3 = z3["ref_R5_pb"].astype(np.float64)
    dev_res3 = z3["dev_delta_pb19"].astype(np.float64) - effective_clipped_reference(dev_ctrl3, r5_3)[0]
    obs_res3 = cohorts["D03"]["obs_pb"] - cohorts["D03"]["r5_eff_pb"]
    X_dev3 = build_7_features_generic(dev_tgs3, dev_libs3, ["GWAS", "RQC"], dev_ctrl3, ext3, g2i3)
    X_tst3 = build_7_features_generic(tst_tgs3, tst_libs3, ["GWAS", "RQC"], tst_ctrl3, ext3, g2i3)
    packs["D03"] = {
        "genes": g3, "dev_res": dev_res3, "obs_res": obs_res3,
        "X_dev": X_dev3, "X_tst": X_tst3,
        "X_dev_noshared_ind": X_dev3[:, :5], "X_tst_noshared_ind": X_tst3[:, :5],
        "cg_r5": cohorts["D03"]["cg_r5"],
        "dev_tgs": dev_tgs3, "tst_tgs": tst_tgs3,
    }

    # D02 Ctrl & LPS
    z2 = np.load(in_dir / "stage_c_gse327644_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    g2 = [str(g) for g in z2["genes"].tolist()]
    g2i2 = {g: i for i, g in enumerate(g2)}
    ext2 = [z2[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]
    dev_g2 = [str(g).upper() for g in z2["dev_genes"].tolist()]
    tst_g2 = [str(g).upper() for g in z2["sealed_test_genes"].tolist()]
    for st in ("Ctrl", "LPS"):
        k = f"D02_{st}"
        dc = np.tile(z2[f"ctrl_pb_{st}"].astype(np.float64), (len(dev_g2), 1))
        tc = cohorts[k]["ctrl_pb"]
        r5 = z2[f"ref_{st}_R5_pb"].astype(np.float64)
        dev_res = z2[f"dev_delta_pb_{st}"].astype(np.float64) - effective_clipped_reference(dc, r5)[0]
        obs_res = cohorts[k]["obs_pb"] - cohorts[k]["r5_eff_pb"]
        Xd = build_7_features_generic(dev_g2, [st] * len(dev_g2), [st], dc, ext2, g2i2)
        Xt = build_7_features_generic(tst_g2, [st] * len(tst_g2), [st], tc, ext2, g2i2)
        packs[k] = {
            "genes": g2, "dev_res": dev_res, "obs_res": obs_res,
            "X_dev": Xd, "X_tst": Xt,
            "X_dev_noshared_ind": Xd[:, :5], "X_tst_noshared_ind": Xt[:, :5],
            "cg_r5": cohorts[k]["cg_r5"],
            "dev_tgs": dev_g2, "tst_tgs": tst_g2,
        }

    # D01 4-donor LODO slices
    z1 = np.load(in_dir / "stage_c_gse314342_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    g1 = [str(g) for g in z1["genes"].tolist()]
    g2i1 = {g: i for i, g in enumerate(g1)}
    ext1 = [z1[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]
    dev_g1 = [str(g).upper() for g in z1["dev_genes"].tolist()]
    f60 = [str(g).upper() for g in z1["frozen60_genes"].tolist()]
    d01_obs = cohorts["D01"]["obs_pb"] - cohorts["D01"]["r5_eff_pb"]
    for di, d in enumerate(("D1", "D2", "D3", "D4")):
        tds = [td for td in ("D1", "D2", "D3", "D4") if td != d]
        tr_c = np.tile(np.mean([z1[f"ctrl_pb_{td}"].astype(np.float64) for td in tds], axis=0), (len(dev_g1), 1))
        tc = np.tile(z1[f"ctrl_pb_{d}"].astype(np.float64), (len(f60), 1))
        r5 = z1[f"ref_LODO_{d}_R5_pb"].astype(np.float64)
        dev_res = z1[f"dev3_pb_holdout_{d}"].astype(np.float64) - effective_clipped_reference(tr_c, r5)[0]
        obs_res = d01_obs[di * 60 : (di + 1) * 60]
        Xd = build_7_features_generic(dev_g1, ["Rest"] * len(dev_g1), ["Rest"], tr_c, ext1, g2i1)
        Xt = build_7_features_generic(f60, ["Rest"] * len(f60), ["Rest"], tc, ext1, g2i1)
        packs[f"D01_{d}"] = {
            "genes": g1, "dev_res": dev_res, "obs_res": obs_res,
            "X_dev": Xd, "X_tst": Xt,
            "X_dev_noshared_ind": Xd[:, :5], "X_tst_noshared_ind": Xt[:, :5],
            "cg_r5": cohorts["D01"]["cg_r5"][di * 60 : (di + 1) * 60],
            "dev_tgs": dev_g1, "tst_tgs": f60,
        }
    return packs


def run_info_access_matched_controls(packs: dict[str, dict[str, Any]], model_vocab: set[str]) -> dict[str, Any]:
    rng = np.random.default_rng(20261218)
    out: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    # Primary slices (aggregate D01 across 4 donors afterwards too)
    slice_keys = ["D03", "D01_D1", "D01_D2", "D01_D3", "D01_D4", "D02_Ctrl", "D02_LPS"]
    for sk in slice_keys:
        pk = packs[sk]
        genes = pk["genes"]
        dev_res = pk["dev_res"]
        obs_res = pk["obs_res"]
        Xd = pk["X_dev"]
        Xt = pk["X_tst"]
        n_dev, G = dev_res.shape
        n_tst = obs_res.shape[0]

        dev_sd = dev_res.std(axis=0)
        sd_floor = np.maximum(dev_sd, 1e-4)
        active = dev_sd > 1e-4
        dev_z = np.where(active[None, :], dev_res / sd_floor[None, :], 0.0)
        obs_z = np.where(active[None, :], obs_res / sd_floor[None, :], 0.0)

        # Published R5 Ridge (raw & z-scored refit)
        m_pub = Ridge(alpha=1.0).fit(Xd, dev_res)
        pred_pub = m_pub.predict(Xt)
        sp_pub_raw = fast_sp50(obs_res, pred_pub)[0]
        m_pub_z = Ridge(alpha=1.0).fit(Xd, dev_z)
        pred_pub_z = m_pub_z.predict(Xt)
        sp_pub_z = fast_sp50(obs_z, pred_pub_z)[0]

        # CellGemma R5
        p_cg, _, _ = summarize_decoding_defects_v13(pk["cg_r5"], genes, model_vocab)
        cg_lists = [list(p.ordered_signed) for p in p_cg]
        sp_cg_raw = sp50_from_signed_lists(obs_res, genes, cg_lists)[0]
        sp_cg_z = sp50_from_signed_lists(obs_z, genes, cg_lists)[0]

        # A3.1a: Zero-pairing aggregate R5-only
        sp_r5_only_raw = 0.0
        sp_r5_only_z = 0.0

        # A3.1b: Aggregate-only dev-variance/mean top-50 (NO target-covariate pairs!)
        top50_sd_idx = np.argsort(dev_sd)[::-1][:50]
        dev_mean = dev_res.mean(axis=0)
        maj_signs = np.where(np.median(dev_res[:, top50_sd_idx], axis=0) >= 0, 1.0, -1.0)
        agg_maj = np.zeros_like(obs_res)
        agg_maj[:, top50_sd_idx] = maj_signs[None, :] * np.arange(50, 0, -1, dtype=np.float64)[None, :]
        sp_agg_maj_raw = fast_sp50(obs_res, agg_maj)[0]

        # Aggregate-only dev mean |r_dev| top-50 (note: mean residual across dev is ~0, checks uncentered residual drift)
        agg_mean_raw = fast_sp50(obs_res, np.tile(dev_mean[None, :], (n_tst, 1)))[0]
        agg_mean_z = fast_sp50(obs_z, np.tile(dev_z.mean(axis=0)[None, :], (n_tst, 1)))[0]

        # A3.1c: Target-permuted TRAINING Ridge (20 fits, destroys (x_dev, y_dev) pairing!)
        pt_raw, pt_z = [], []
        for _ in range(20):
            perm_d = rng.permutation(n_dev)
            pr_r = Ridge(alpha=1.0).fit(Xd, dev_res[perm_d]).predict(Xt)
            pr_z = Ridge(alpha=1.0).fit(Xd, dev_z[perm_d]).predict(Xt)
            pt_raw.append(fast_sp50(obs_res, pr_r)[0])
            pt_z.append(fast_sp50(obs_z, pr_z)[0])

        # A3.1e: Nested Ridge sample-budget learning curve (R1 5%, R2 10%, R3 25%, R4 50%, R5 100%)
        curve = []
        for lvl, frac in (("R1", 0.05), ("R2", 0.10), ("R3", 0.25), ("R4", 0.50), ("R5", 1.00)):
            m_k = max(5, int(round(n_dev * frac)))
            if frac == 1.0:
                sp_lr, sp_lz = sp_pub_raw, sp_pub_z
            else:
                r_raws, r_zs = [], []
                for _ in range(10):
                    idx = rng.choice(n_dev, size=m_k, replace=False)
                    pr_r = Ridge(alpha=1.0).fit(Xd[idx], dev_res[idx]).predict(Xt)
                    pr_z = Ridge(alpha=1.0).fit(Xd[idx], dev_z[idx]).predict(Xt)
                    r_raws.append(fast_sp50(obs_res, pr_r)[0])
                    r_zs.append(fast_sp50(obs_z, pr_z)[0])
                sp_lr = round(float(np.mean(r_raws)), 5)
                sp_lz = round(float(np.mean(r_zs)), 5)
            curve.append({"level": lvl, "frac": frac, "n_dev_used": m_k, "ridge_raw_sp50": sp_lr, "ridge_z_sp50": sp_lz})

        rec = {
            "n_dev": n_dev, "n_test": n_tst,
            "published_ridge_raw": sp_pub_raw, "published_ridge_z": sp_pub_z,
            "cellgemma_r5_raw": sp_cg_raw, "cellgemma_r5_z": sp_cg_z,
            "r5_only_zero_pair_raw": sp_r5_only_raw, "r5_only_zero_pair_z": sp_r5_only_z,
            "agg_dev_top50_sd_majority_sign_raw": sp_agg_maj_raw,
            "agg_dev_mean_raw": agg_mean_raw, "agg_dev_mean_z": agg_mean_z,
            "ridge_shuf_train_raw_mean": round(float(np.mean(pt_raw)), 5),
            "ridge_shuf_train_z_mean": round(float(np.mean(pt_z)), 5),
            "sample_budget_curve": curve,
        }
        out[sk] = rec
        rows.append({
            "slice": sk, "n_dev": n_dev, "n_test": n_tst,
            "CG_R5_raw": sp_cg_raw, "CG_R5_z": sp_cg_z,
            "Ridge_pub_raw": sp_pub_raw, "Ridge_pub_z": sp_pub_z,
            "Ridge_shuf_train_raw": rec["ridge_shuf_train_raw_mean"],
            "Ridge_shuf_train_z": rec["ridge_shuf_train_z_mean"],
            "Agg_Top50SD_majSign_raw": sp_agg_maj_raw,
            "Agg_dev_mean_raw": agg_mean_raw, "Agg_dev_mean_z": agg_mean_z,
            "R5_only_raw": 0.0,
        })
        print(
            f"[A3.1 {sk}] CG={sp_cg_raw:.2%}(z:{sp_cg_z:.2%}) | Ridge={sp_pub_raw:.2%}(z:{sp_pub_z:.2%}) | "
            f"ShufTrain={rec['ridge_shuf_train_raw_mean']:.2%}(z:{rec['ridge_shuf_train_z_mean']:.2%}) | "
            f"AggTop50SD={sp_agg_maj_raw:.2%} | R1->R5 z:{curve[0]['ridge_z_sp50']:.2%}->{curve[-1]['ridge_z_sp50']:.2%}",
            flush=True,
        )

    # A3.1d: Zero-shot Cross-Cohort External-Transfer Ridge (shared 17,995 genes, ZERO target-context outcomes!)
    transfer_pairs = [
        ("Train_D02_Ctrl -> Test_D01_D1", "D02_Ctrl", "D01_D1"),
        ("Train_D01_D1 -> Test_D02_Ctrl", "D01_D1", "D02_Ctrl"),
        ("Train_D01_D1 -> Test_D02_LPS", "D01_D1", "D02_LPS"),
        ("Train_D02_Ctrl -> Test_D03", "D02_Ctrl", "D03"),
        ("Train_D01_D1 -> Test_D03", "D01_D1", "D03"),
    ]
    transfers = {}
    for label, tr_k, te_k in transfer_pairs:
        tr, te = packs[tr_k], packs[te_k]
        g_tr = {g: i for i, g in enumerate(tr["genes"])}
        g_te = {g: i for i, g in enumerate(te["genes"])}
        shared = sorted(set(g_tr.keys()) & set(g_te.keys()))
        itr = np.array([g_tr[g] for g in shared], dtype=int)
        ite = np.array([g_te[g] for g in shared], dtype=int)
        # Note: use strictly target-free features: [ctrl_expr, 4 ext cell-line shifts] = 5 columns
        X_tr = tr["X_dev_noshared_ind"]
        X_te = te["X_tst_noshared_ind"]
        y_tr = tr["dev_res"][:, itr]
        y_te = te["obs_res"][:, ite]
        tr_sd = y_tr.std(axis=0)
        sd_f = np.maximum(tr_sd, 1e-4)
        act = tr_sd > 1e-4
        y_tr_z = np.where(act[None, :], y_tr / sd_f[None, :], 0.0)
        y_te_z = np.where(act[None, :], y_te / sd_f[None, :], 0.0)

        pr_raw = Ridge(alpha=1.0).fit(X_tr, y_tr).predict(X_te)
        pr_z = Ridge(alpha=1.0).fit(X_tr, y_tr_z).predict(X_te)
        sp_r = fast_sp50(y_te, pr_raw)[0]
        sp_z = fast_sp50(y_te_z, pr_z)[0]
        transfers[label] = {
            "n_shared_genes": len(shared),
            "n_train": int(X_tr.shape[0]),
            "n_test": int(X_te.shape[0]),
            "zero_shot_transfer_ridge_raw_sp50": sp_r,
            "zero_shot_transfer_ridge_z_sp50": sp_z,
        }
        print(f"[A3.1d XFER] {label} (G={len(shared)}): raw={sp_r:.2%}, z={sp_z:.2%}", flush=True)

    return {"slices": out, "summary_table": rows, "cross_cohort_zero_shot_transfers": transfers}


def run_replicate_aware_de_d01(data_root: Path, cohorts: dict[str, Any], model_vocab: set[str]) -> dict[str, Any]:
    """Replicate-aware donor-level DE sensitivity on 4-donor primary CD4+ T cells (D01_GSE314342)."""
    in_dir = data_root / "09_analysis" / "stage_c_inputs"
    z1_in = np.load(in_dir / "stage_c_gse314342_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    z1_gt = np.load(in_dir / "CUSTODIAN_ONLY_stage_c_gse314342_frozen60_dual_gt.npz", allow_pickle=True)
    pie_z = np.load(data_root / "08_predictions" / "stage_c_s2_frozen" / "pie_gse314342_s2.npz", allow_pickle=True)
    print(f"[A3.2 PIE keys] {pie_z.files}", flush=True)

    g1 = [str(g) for g in z1_in["genes"].tolist()]
    g2i1 = {g: i for i, g in enumerate(g1)}
    f60 = [str(g) for g in z1_in["frozen60_genes"].tolist()]
    n_t, G = 60, len(g1)

    # Stack 4 donors: shape (4, 60, 17995) on mpc (PIE native) and pb (CellGemma/Ridge)
    obs_mc_4d = np.stack([z1_gt[f"obs_delta_mpc_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)
    obs_pb_4d = np.stack([z1_gt[f"obs_delta_pb_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)
    wilc_fdr_4d = np.stack([z1_gt[f"de_fdr_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)
    wilc_tst_4d = np.stack([z1_gt[f"de_tested_{d}"].astype(bool) for d in ("D1", "D2", "D3", "D4")], axis=0)

    # Donor-level paired pseudobulk one-sample t-test across n=4 independent donors (df=3)
    # plus simple empirical-Bayes moderated variance (Smyth 2004 approximation: prior df=4, s0^2 = median gene var per target)
    mean_mc = obs_mc_4d.mean(axis=0)  # (60, G)
    var_mc = obs_mc_4d.var(axis=0, ddof=1)  # (60, G)
    sd_mc = np.sqrt(var_mc)
    active_mc = np.any(obs_mc_4d != 0.0, axis=0)

    # Ordinary paired t (df=3)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_ord = np.where((sd_mc > 0) & active_mc, mean_mc / (sd_mc / np.sqrt(4.0)), 0.0)
    p_ord = 2.0 * student_t.sf(np.abs(t_ord), df=3)
    p_ord = np.where(active_mc, p_ord, 1.0)

    # Moderated t (df=3+d0, d0=4, s0^2 = median nonzero variance across expressed genes)
    nz_vars = var_mc[active_mc & (var_mc > 0)]
    s0_sq = float(np.median(nz_vars))
    d0 = 4.0
    s_mod = np.sqrt((d0 * s0_sq + 3.0 * var_mc) / (d0 + 3.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_mod = np.where(active_mc & (s_mod > 0), mean_mc / (s_mod / np.sqrt(4.0)), 0.0)
    p_mod = 2.0 * student_t.sf(np.abs(t_mod), df=3.0 + d0)
    p_mod = np.where(active_mc, p_mod, 1.0)

    # Per-target BH-FDR across tested genes
    fdr_ord = np.ones_like(p_ord)
    fdr_mod = np.ones_like(p_mod)
    for i in range(n_t):
        m = active_mc[i]
        if m.any():
            fdr_ord[i, m] = bh_fdr(p_ord[i, m])
            fdr_mod[i, m] = bh_fdr(p_mod[i, m])

    # Sign consistency across all 4 donors
    n_pos = (obs_mc_4d > 0).sum(axis=0)
    n_neg = (obs_mc_4d < 0).sum(axis=0)
    sign_4of4 = (n_pos == 4) | (n_neg == 4)
    sign_3of4 = (n_pos >= 3) | (n_neg >= 3)
    wilc_any = (wilc_fdr_4d < 0.05) & wilc_tst_4d
    wilc_2of4 = wilc_any.sum(axis=0) >= 2
    wilc_3of4 = wilc_any.sum(axis=0) >= 3
    wilc_4of4 = wilc_any.sum(axis=0) == 4
    # Replicate-aware consensus DE: moderated t FDR < 0.05 AND >= 3/4 donor sign agreement
    rep_mod_fdr05 = (fdr_mod < 0.05) & active_mc
    rep_ord_fdr05 = (fdr_ord < 0.05) & active_mc
    rep_mod_fdr05_s3 = rep_mod_fdr05 & sign_3of4
    rep_mod_p01_s4 = (p_mod < 0.01) & sign_4of4 & active_mc

    # Direct target check (is target itself recovered under replicate-aware DE?)
    tgt_idx = [g2i1[g] for g in f60 if g in g2i1]
    tgt_wilc_rate = float(np.mean([wilc_any[:, i, g2i1[g]].mean() for i, g in enumerate(f60) if g in g2i1]))
    tgt_mod_fdr_rate = float(np.mean([rep_mod_fdr05[i, g2i1[g]] for i, g in enumerate(f60) if g in g2i1]))
    tgt_p01_s4_rate = float(np.mean([rep_mod_p01_s4[i, g2i1[g]] for i, g in enumerate(f60) if g in g2i1]))

    # Extract PIE predictions aligned to g1 (average across 4 donors since PIE is zero-shot donor-context)
    pie_genes = [str(g).upper() for g in pie_z["genes"].tolist()]
    pg2i = {g: i for i, g in enumerate(pie_genes)}
    shared_idx_g1 = [i for i, g in enumerate(g1) if g.upper() in pg2i]
    shared_idx_pie = [pg2i[g1[i].upper()] for i in shared_idx_g1]
    pie_cids = [str(c) for c in pie_z["condition_ids"].tolist()] if "condition_ids" in pie_z.files else [str(c) for c in pie_z["cids"].tolist()]
    # Detect key names for delta_p and p_de
    dp_key = next(k for k in pie_z.files if "delta_p" in k or "pred_dp" in k or k == "dp")
    pde_key = next(k for k in pie_z.files if "p_de" in k or "prob_de" in k or "pde" in k)
    lfc_key = next((k for k in pie_z.files if "log2fc" in k or "lfc" in k), None)
    print(f"[A3.2 PIE arrays] dp={dp_key} {pie_z[dp_key].shape}, pde={pde_key} {pie_z[pde_key].shape}, lfc={lfc_key}", flush=True)

    # Align (4 donors x 60 targets) -> mean across 4 donors on shared genes
    cid_to_pi = {c: idx for idx, c in enumerate(pie_cids)}
    dp_4d = np.zeros((4, n_t, len(shared_idx_g1)), dtype=np.float64)
    pde_4d = np.zeros((4, n_t, len(shared_idx_g1)), dtype=np.float64)
    lfc_4d = np.zeros((4, n_t, len(shared_idx_g1)), dtype=np.float64) if lfc_key else None
    for di, d in enumerate(("D1", "D2", "D3", "D4")):
        for ti, g in enumerate(f60):
            cid = f"D01_GSE314342::{d}_Rest::{g}::CRISPRi"
            if cid not in cid_to_pi:
                # try shorter key
                matches = [k for k in cid_to_pi if f"::{d}" in k and f"::{g}::" in k]
                if not matches:
                    raise KeyError(f"Cannot match PIE cid {cid}; sample={pie_cids[:3]}")
                pidx = cid_to_pi[matches[0]]
            else:
                pidx = cid_to_pi[cid]
            dp_4d[di, ti] = pie_z[dp_key][pidx, shared_idx_pie].astype(np.float64)
            pde_4d[di, ti] = pie_z[pde_key][pidx, shared_idx_pie].astype(np.float64)
            if lfc_4d is not None:
                lfc_4d[di, ti] = pie_z[lfc_key][pidx, shared_idx_pie].astype(np.float64)

    pie_abs_dp_mean = np.abs(dp_4d.mean(axis=0))
    pie_pde_mean = pde_4d.mean(axis=0)
    # Also external R0 (mpc) and Ridge R5 (mpc) mean across 4 donors
    r0_mpc_sh = z1_in["ref_R0_pie_native_mpc"].astype(np.float64)[shared_idx_g1]
    r0_abs_sh = np.tile(np.abs(r0_mpc_sh)[None, :], (n_t, 1))
    b05_mc_4d = np.stack([cohorts["D01"]["b05_mc"][di * 60 : (di + 1) * 60, shared_idx_g1] for di in range(4)], axis=0)
    ridge_abs_mean = np.abs(b05_mc_4d.mean(axis=0))

    label_sets = {
        "CellLevel_Wilcoxon_any1of4": (wilc_any.any(axis=0)[:, shared_idx_g1]),
        "CellLevel_Wilcoxon_2of4": (wilc_2of4[:, shared_idx_g1]),
        "CellLevel_Wilcoxon_3of4": (wilc_3of4[:, shared_idx_g1]),
        "CellLevel_Wilcoxon_4of4": (wilc_4of4[:, shared_idx_g1]),
        "Donor_ModT_FDR05": (rep_mod_fdr05[:, shared_idx_g1]),
        "Donor_ModT_FDR05_sign3of4": (rep_mod_fdr05_s3[:, shared_idx_g1]),
        "Donor_OrdT_FDR05": (rep_ord_fdr05[:, shared_idx_g1]),
        "Donor_ModT_p01_sign4of4": (rep_mod_p01_s4[:, shared_idx_g1]),
    }

    eval_table = []
    # Also compute conditional log2FC Spearman rho on positive genes where available
    ctrl_lin_mean = np.mean([z1_in[f"ctrl_lin_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)[shared_idx_g1]
    pert_lin_mean = np.mean([z1_gt[f"pert_lin_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)[:, shared_idx_g1]
    obs_lfc_mean = np.log2((pert_lin_mean + 1e-4) / (ctrl_lin_mean[None, :] + 1e-4))
    pred_lfc_mean = lfc_4d.mean(axis=0) if lfc_4d is not None else None

    for lname, ymat in label_sets.items():
        y_flat = ymat.astype(int).ravel()
        n_pos_lbl = int(y_flat.sum())
        prev = float(y_flat.mean())
        row: dict[str, Any] = {
            "de_label_definition": lname,
            "n_positive_pairs": n_pos_lbl,
            "prevalence_pct": round(prev * 100.0, 4),
        }
        if n_pos_lbl >= 5:
            for mname, score_mat in (
                ("PIE_abs_dp", pie_abs_dp_mean),
                ("PIE_pDE", pie_pde_mean),
                ("External_R0_abs", r0_abs_sh),
                ("Ridge_R5_abs", ridge_abs_mean),
            ):
                ap = float(average_precision_score(y_flat, score_mat.ravel()))
                row[f"{mname}_AUPRC"] = round(ap, 5)
                row[f"{mname}_fold_enr"] = round(ap / prev, 2) if prev > 0 else np.nan
            if pred_lfc_mean is not None:
                yy = ymat.ravel()
                row["PIE_cond_log2FC_spearman_rho"] = round(spearman_nan(obs_lfc_mean.ravel()[yy], pred_lfc_mean.ravel()[yy]), 4)
        eval_table.append(row)
        print(
            f"[A3.2 DE] {lname:28s} n+={n_pos_lbl:6d} ({prev*100:.3f}%) | "
            f"PIE|dp|={row.get('PIE_abs_dp_fold_enr', 'NA')}x | pDE={row.get('PIE_pDE_fold_enr', 'NA')}x | "
            f"R0={row.get('External_R0_abs_fold_enr', 'NA')}x | Ridge={row.get('Ridge_R5_abs_fold_enr', 'NA')}x | "
            f"cond_rho={row.get('PIE_cond_log2FC_spearman_rho', 'NA')}",
            flush=True,
        )

    # Also compute exact Jaccard between CellLevel_Wilcoxon_any1of4 vs Donor_ModT_FDR05
    a = label_sets["CellLevel_Wilcoxon_any1of4"]
    b = label_sets["Donor_ModT_FDR05"]
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return {
        "cohort": "D01_GSE314342_CD4_T_cells_4_donors",
        "n_targets": n_t,
        "n_donors": 4,
        "n_shared_genes_with_pie": len(shared_idx_g1),
        "s0_sq_median_var": s0_sq,
        "prior_df_d0": d0,
        "direct_target_recovery": {
            "wilcoxon_per_donor_mean_rate": round(tgt_wilc_rate, 4),
            "donor_mod_t_fdr05_rate": round(tgt_mod_fdr_rate, 4),
            "donor_mod_t_p01_sign4of4_rate": round(tgt_p01_s4_rate, 4),
        },
        "overlap_wilcoxon_any_vs_donor_mod_t": {
            "intersection": inter,
            "union": union,
            "jaccard": round(inter / max(union, 1), 4),
        },
        "evaluation_table": eval_table,
        "note_on_other_cohorts": "D02_GSE327644 derives from 1 donor x 2 stimulation states (no biological donor replicates); D03_GSE273677 archived NPZs contain pooled cell-level summaries without donor/replicate IDs.",
    }


def main() -> None:
    common = _load_common(REPO)
    cohorts = _build_cohort_objects(REPO, common)
    packs = _prep_cohort_dev_test(REPO, common, cohorts)

    a31 = run_info_access_matched_controls(packs, common["model_vocab"])
    a32 = run_replicate_aware_de_d01(REPO, cohorts, common["model_vocab"])

    res = {
        "stage": "A3_cpu_robustness_v2.2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "post_confirmatory": True,
        "A3_1_information_access_matched_controls": a31,
        "A3_2_replicate_aware_DE_D01": a32,
    }
    (OUT_DIR / "stage_a3_cpu_robustness_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    pd.DataFrame(a31["summary_table"]).to_csv(OUT_DIR / "Table_S15_A3_InfoAccess_Matched_Controls.tsv", sep="\t", index=False)
    pd.DataFrame(a32["evaluation_table"]).to_csv(OUT_DIR / "Table_S16_A3_ReplicateAware_DE_D01.tsv", sep="\t", index=False)
    print(f"[A3 CPU DONE] Saved JSON + Table S15 + Table S16 in {OUT_DIR}")


if __name__ == "__main__":
    main()
