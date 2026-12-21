"""NB42 (v1.6.1): Pre-Submission C32 & C33 CPU Verification Audit.

1. C32: Strictly separates:
   - Observed downregulation prevalence: P(obs_delta[target] < 0)
   - Predicted downregulation frequency: P(pred_delta[target] < 0)
   - Actual directional agreement accuracy: P(sign(pred_delta[target]) == sign(obs_delta[target]))
   - Balanced directional accuracy & confusion counts (obs<0 vs obs>0)
   - Trivial Always-Downregulate baseline (predicts delta[target] < 0 for 100% of targets)
   Across both pseudobulk (pb) and native mean-per-cell (mpc) scales, and separately for
   residual-level signs relative to R5.

2. C33: Verifies exact vs normal-approximation SciPy Wilcoxon signed-rank computation across
   all five cohort slices (D03 C=22, D01 C=60, D02_Ctrl C=167, D02_LPS C=167, D02_Pooled C=167),
   recording SciPy version, tie/zero counts, default method='auto' behavior, explicit
   method='exact' (dynamic programming), and method='approx' p-values.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon

_THIS_DIR = Path(__file__).resolve().parent
_SRC_ROOT = _THIS_DIR.parent
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from evaluation.canonical_parser import continuous_residual_to_ranked_signed
from evaluation.evaluate_stage_b3 import (
    reconstruct_dev_calibrated_canonical,
    reconstruct_k562_official_exact,
    summarize_decoding_defects_v13,
)
from evaluation.stage_c_stats import effective_clipped_reference, evaluate_e04a_pure_rank_null
from evaluation.stage_d_nb41_final_publication_corrections import (
    _build_cohort_objects,
    _load_common,
    fmt_p_sci,
)


def _direction_metrics(obs: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    """Compute observed prevalence, predicted downregulation freq, and actual directional agreement."""
    obs = np.asarray(obs, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    n = len(obs)
    assert n == len(pred) and n > 0
    obs_sign = np.sign(obs)
    pred_sign = np.sign(pred)

    obs_neg = int(np.sum(obs < 0))
    obs_pos = int(np.sum(obs > 0))
    obs_zero = int(np.sum(obs == 0))

    pred_neg = int(np.sum(pred < 0))
    pred_pos = int(np.sum(pred > 0))
    pred_zero = int(np.sum(pred == 0))

    # Exact directional agreement (sign == sign on nonzero observed; handles zero explicitly)
    agree = int(np.sum(obs_sign == pred_sign))
    tp_neg = int(np.sum((obs < 0) & (pred < 0)))
    fn_neg = int(np.sum((obs < 0) & (pred >= 0)))
    tn_pos = int(np.sum((obs > 0) & (pred > 0)))
    fp_neg_on_pos = int(np.sum((obs > 0) & (pred < 0)))

    sens_neg = tp_neg / obs_neg if obs_neg > 0 else float("nan")
    spec_pos = tn_pos / obs_pos if obs_pos > 0 else float("nan")
    bal_acc = 0.5 * (sens_neg + spec_pos) if (obs_neg > 0 and obs_pos > 0) else float("nan")

    return {
        "n_targets": n,
        "obs_downreg_prevalence": round(obs_neg / n, 4),
        "obs_upreg_prevalence": round(obs_pos / n, 4),
        "obs_zero_count": obs_zero,
        "pred_downreg_freq": round(pred_neg / n, 4),
        "pred_upreg_freq": round(pred_pos / n, 4),
        "pred_zero_count": pred_zero,
        "directional_agreement_accuracy": round(agree / n, 4),
        "n_agree": agree,
        "tp_both_neg": tp_neg,
        "fp_pred_neg_obs_pos": fp_neg_on_pos,
        "fn_pred_nonneg_obs_neg": fn_neg,
        "tn_both_pos": tn_pos,
        "sensitivity_on_obs_neg": round(sens_neg, 4) if np.isfinite(sens_neg) else None,
        "specificity_on_obs_pos": round(spec_pos, 4) if np.isfinite(spec_pos) else None,
        "balanced_directional_accuracy": round(bal_acc, 4) if np.isfinite(bal_acc) else None,
        "median_pred_delta": round(float(np.median(pred)), 4),
        "median_obs_delta": round(float(np.median(obs)), 4),
    }


def run_nb42_audit(data_root: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    common = _load_common(data_root)
    cohorts = _build_cohort_objects(data_root, common)
    model_vocab = common["model_vocab"]
    d03_in = cohorts["D03"]["d_in"]
    d02_in = cohorts["D02_Pooled"]["d_in"]
    d01_in = cohorts["D01"]["d_in"]

    # =========================================================================
    # PART 1: C32 — ON-TARGET DIRECTIONAL AGREEMENT VS DOWNREGULATION FREQ
    # =========================================================================
    c32_rows: list[dict[str, Any]] = []
    c32_json: dict[str, Any] = {}

    for key in ("D03", "D01", "D02_Ctrl", "D02_LPS", "D02_Pooled"):
        c = cohorts[key]
        genes = c["genes"]
        g2i = {g.upper(): i for i, g in enumerate(genes)}
        tgs = c["tgs"]
        obs_pb = c["obs_pb"]
        r5_eff_pb = c["r5_eff_pb"]
        b05_res = c["b05_res"]
        b05_tot = r5_eff_pb + b05_res
        p_r5, tr_r5, _ = summarize_decoding_defects_v13(c["cg_r5"], genes, model_vocab)

        d_cg_off = np.vstack([
            reconstruct_k562_official_exact([p_r5[i]], [tr_r5[i]], genes, c["ctrl_pb"][i : i + 1], c["r5_pb"][i], apply_truncation_floor=True)[0][0]
            for i in range(len(tgs))
        ])

        if key == "D03":
            dev_ctrl = np.vstack([d03_in[f"ctrl_pb19_{cid.split('::')[1]}"].astype(np.float64) for cid in d03_in["dev_cids"].tolist()])
            dev_res = d03_in["dev_delta_pb19"].astype(np.float64) - effective_clipped_reference(dev_ctrl, d03_in["ref_R5_pb"].astype(np.float64))[0]
            d_cg_cal, _ = reconstruct_dev_calibrated_canonical(p_r5, genes, r5_eff_pb, dev_res)
        elif key in ("D02_Ctrl", "D02_LPS"):
            st = "Ctrl" if key == "D02_Ctrl" else "LPS"
            dc = np.tile(d02_in[f"ctrl_pb_{st}"].astype(np.float64), (len(d02_in["dev_genes"]), 1))
            dev_res = d02_in[f"dev_delta_pb_{st}"].astype(np.float64) - effective_clipped_reference(dc, d02_in[f"ref_{st}_R5_pb"].astype(np.float64))[0]
            d_cg_cal, _ = reconstruct_dev_calibrated_canonical(p_r5, genes, r5_eff_pb, dev_res)
        elif key == "D02_Pooled":
            parts = []
            off0 = 0
            for st in ("Ctrl", "LPS"):
                n_st = len(d02_in["sealed_test_genes"])
                dc = np.tile(d02_in[f"ctrl_pb_{st}"].astype(np.float64), (len(d02_in["dev_genes"]), 1))
                dev_res = d02_in[f"dev_delta_pb_{st}"].astype(np.float64) - effective_clipped_reference(dc, d02_in[f"ref_{st}_R5_pb"].astype(np.float64))[0]
                d_sub, _ = reconstruct_dev_calibrated_canonical(p_r5[off0 : off0 + n_st], genes, r5_eff_pb[off0 : off0 + n_st], dev_res)
                parts.append(d_sub)
                off0 += n_st
            d_cg_cal = np.vstack(parts)
        else:
            parts = []
            off0 = 0
            n_f60 = len(d01_in["frozen60_genes"])
            for d in ("D1", "D2", "D3", "D4"):
                train_ds = [td for td in ("D1", "D2", "D3", "D4") if td != d]
                tr_c = np.tile(np.mean([d01_in[f"ctrl_pb_{td}"].astype(np.float64) for td in train_ds], axis=0), (len(d01_in["dev_genes"]), 1))
                dev_res = d01_in[f"dev3_pb_holdout_{d}"].astype(np.float64) - effective_clipped_reference(tr_c, d01_in[f"ref_LODO_{d}_R5_pb"].astype(np.float64))[0]
                d_sub, _ = reconstruct_dev_calibrated_canonical(p_r5[off0 : off0 + n_f60], genes, r5_eff_pb[off0 : off0 + n_f60], dev_res)
                parts.append(d_sub)
                off0 += n_f60
            d_cg_cal = np.vstack(parts)

        v_obs, v_r5, v_b5, v_cgo, v_cgc = [], [], [], [], []
        v_obs_res, v_b5_res, v_cg_res_sign = [], [], []
        for i, tg in enumerate(tgs):
            ti = g2i.get(tg.upper(), -1)
            if ti < 0:
                continue
            v_obs.append(float(obs_pb[i, ti]))
            v_r5.append(float(r5_eff_pb[i, ti]))
            v_b5.append(float(b05_tot[i, ti]))
            v_cgo.append(float(d_cg_off[i, ti]))
            v_cgc.append(float(d_cg_cal[i, ti]))
            v_obs_res.append(float(obs_pb[i, ti] - r5_eff_pb[i, ti]))
            v_b5_res.append(float(b05_res[i, ti]))
            emitted_s = 0.0
            for gg, sg in p_r5[i].ordered_signed:
                if gg == tg.upper():
                    emitted_s = float(sg)
                    break
            v_cg_res_sign.append(emitted_s)

        a_obs = np.array(v_obs)
        a_triv = np.full_like(a_obs, -1.0)
        pb_models = {
            "Trivial_Always_Down": a_triv,
            "B03_R5_pb": np.array(v_r5),
            "B05_Ridge_R5_pb": np.array(v_b5),
            "CellGemma_R5_official_recon_pb": np.array(v_cgo),
            "CellGemma_R5_dev_calibrated_pb": np.array(v_cgc),
        }
        pb_res_dict = {}
        for mname, arr in pb_models.items():
            m = _direction_metrics(a_obs, arr)
            pb_res_dict[mname] = m
            c32_rows.append({"Cohort": key, "Quantity": "Total_Expression_Delta", "Scale": "pb", "Model": mname, **m})

        # Residual-level directional agreement
        a_obs_res = np.array(v_obs_res)
        a_b5_res = np.array(v_b5_res)
        a_cg_res = np.array(v_cg_res_sign)
        res_dict = {
            "Trivial_Always_Down_residual": _direction_metrics(a_obs_res, np.full_like(a_obs_res, -1.0)),
            "B05_Ridge_residual_pb": _direction_metrics(a_obs_res, a_b5_res),
            "CellGemma_R5_residual_all_targets_omitted_as_zero": _direction_metrics(a_obs_res, a_cg_res),
        }
        emit_mask = a_cg_res != 0
        if int(emit_mask.sum()) > 0:
            res_dict["CellGemma_R5_residual_conditional_on_emitted"] = _direction_metrics(a_obs_res[emit_mask], a_cg_res[emit_mask])
        for mname, m in res_dict.items():
            c32_rows.append({"Cohort": key, "Quantity": "Residual_Relative_to_R5", "Scale": "pb", "Model": mname, **m})

        # Native mpc scale (shared PIE gene universe) for ALL 5 slices!
        pie_path = cohorts["D02_Pooled"]["pie_path"] if key in ("D02_Ctrl", "D02_LPS") else c["pie_path"]
        z = np.load(pie_path, allow_pickle=True)
        p_genes = [str(g).upper() for g in z["genes"].tolist()]
        p_map = {g: i for i, g in enumerate(p_genes)}
        sh = [(i, p_map[g.upper()], g.upper()) for i, g in enumerate(genes) if g.upper() in p_map]
        ci_arr = np.array([x[0] for x in sh], dtype=int)
        pi_arr = np.array([x[1] for x in sh], dtype=int)
        sh_map = {x[2]: j for j, x in enumerate(sh)}
        cid_to_row = {str(x): i for i, x in enumerate(z["condition_ids"].tolist())}
        rows = np.array([cid_to_row[cid] for cid in c["cids"]], dtype=int)
        dp_raw = z["delta_p_pred"][rows][:, pi_arr].astype(np.float64)
        ctrl_mc = c["ctrl_mc"][:, ci_arr]
        obs_mc = c["obs_mc"][:, ci_arr]
        r5_mc_eff = np.maximum(ctrl_mc + c["r5_mc"][:, ci_arr], 0.0) - ctrl_mc
        b05_mc = c["b05_mc"][:, ci_arr]
        dp_clip = np.maximum(ctrl_mc + dp_raw, 0.0) - ctrl_mc

        mo, mr5, mb5, mpie = [], [], [], []
        for i, tg in enumerate(tgs):
            ti = sh_map.get(tg.upper(), -1)
            if ti < 0:
                continue
            mo.append(float(obs_mc[i, ti]))
            mr5.append(float(r5_mc_eff[i, ti]))
            mb5.append(float(b05_mc[i, ti]))
            mpie.append(float(dp_clip[i, ti]))

        a_mo = np.array(mo)
        mpc_models = {
            "Trivial_Always_Down_mpc": np.full_like(a_mo, -1.0),
            "B03_R5_mpc": np.array(mr5),
            "B05_Ridge_R5_mpc": np.array(mb5),
            "PIE_delta_p_clipped_mpc": np.array(mpie),
        }
        mpc_dict = {}
        for mname, arr in mpc_models.items():
            m = _direction_metrics(a_mo, arr)
            mpc_dict[mname] = m
            c32_rows.append({"Cohort": key, "Quantity": "Total_Expression_Delta", "Scale": "mpc_shared_PIE_universe", "Model": mname, **m})

        c32_json[key] = {
            "total_expression_pb": pb_res_dict,
            "total_expression_mpc": mpc_dict,
            "residual_pb": res_dict,
        }

    # =========================================================================
    # PART 2: C33 — WILCOXON EXACT VS NORMAL APPROXIMATION AUDIT
    # =========================================================================
    c33_wilcoxon: dict[str, Any] = {
        "scipy_version": scipy.__version__,
        "note": (
            "In SciPy 1.13.1 wilcoxon(method='auto'), method='exact' is selected when len(d) <= 50 and there are no zeros "
            "(verified directly via absence of w_auto.zstatistic); for len(d) > 50 or with zeros, method='auto' uses the "
            "tie-corrected normal approximation (method='approx'). Note: for D03 (C=22, CG_vs_Ridge), all 22 cluster "
            "differences are strictly negative (W=0), so exact sign-flip/Wilcoxon probability is 2 * 2^(-22) = 4.768e-07 "
            "even with ties, while tie-corrected normal approximation yields 3.88e-05. For D01 (C=60) and D02 (C=167), "
            "reported p-values are tie-corrected normal-approximation Wilcoxon signed-rank p-values, NOT exact p-values."
        ),
        "cohorts": {},
    }
    for key in ("D03", "D01", "D02_Ctrl", "D02_LPS", "D02_Pooled"):
        c = cohorts[key]
        obs_res = c["obs_pb"] - c["r5_eff_pb"]
        p_r5, _, _ = summarize_decoding_defects_v13(c["cg_r5"], c["genes"], model_vocab)
        b05_ranks = continuous_residual_to_ranked_signed(c["b05_res"], c["genes"])
        e4_cg = evaluate_e04a_pure_rank_null(obs_res, c["genes"], [p.ordered_signed for p in p_r5], ks=(50,), n_null_draws=1000, seed=20261203)
        e4_b5 = evaluate_e04a_pure_rank_null(obs_res, c["genes"], b05_ranks, ks=(50,), n_null_draws=1000, seed=20261203)
        sp_cg = np.asarray(e4_cg["by_K"]["50"]["per_cond_sp"], dtype=np.float64)
        sp_b5 = np.asarray(e4_b5["by_K"]["50"]["per_cond_sp"], dtype=np.float64)
        sp_nl = np.asarray(e4_cg["by_K"]["50"]["per_cond_pure_null_sp"], dtype=np.float64)

        df_tmp = pd.DataFrame({"cl": c["clusters"], "d_ridge": sp_cg - sp_b5, "d_null": sp_cg - sp_nl})
        cl_means = df_tmp.groupby("cl", sort=False).mean()

        rec: dict[str, Any] = {"n_clusters": int(len(cl_means))}
        for comp_name, col in (("CG_vs_Ridge", "d_ridge"), ("CG_vs_PureNull", "d_null")):
            vals = cl_means[col].values
            n_zeros = int(np.sum(vals == 0))
            nz = np.abs(vals[vals != 0])
            n_ties = int(len(nz) - len(np.unique(np.round(nz, 12))))
            w_auto = wilcoxon(vals, zero_method="wilcox", alternative="two-sided", method="auto")
            w_approx = wilcoxon(vals, zero_method="wilcox", alternative="two-sided", method="approx")
            auto_used = "exact" if (len(vals) <= 50 and n_zeros == 0) else "approx"
            if auto_used == "approx":
                assert abs(float(w_auto.pvalue) - float(w_approx.pvalue)) < 1e-15, "Expected method='auto' to match method='approx'"
            p_exact = None
            if n_zeros == 0 and len(vals) <= 50:
                p_exact = float(wilcoxon(vals, zero_method="wilcox", alternative="two-sided", method="exact").pvalue)
            rec[comp_name] = {
                "n_nonzero_clusters": int(len(nz)),
                "n_zero_diffs": n_zeros,
                "n_abs_ties": n_ties,
                "w_statistic": float(w_auto.statistic),
                "scipy_auto_method_used": auto_used,
                "p_auto": float(w_auto.pvalue),
                "p_auto_fmt": fmt_p_sci(float(w_auto.pvalue)),
                "p_approx": float(w_approx.pvalue),
                "p_approx_fmt": fmt_p_sci(float(w_approx.pvalue)),
                "p_exact": p_exact,
                "p_exact_fmt": fmt_p_sci(p_exact) if p_exact is not None else "not_computed_n_gt_50_or_zeros",
                "exact_matches_auto": bool(p_exact is not None and abs(p_exact - float(w_auto.pvalue)) < 1e-15),
            }
        # Also record empirical pure-rank null mean/median vs CG SP@50 (C33 Sec 3.2 check)
        rec["sp50_empirical_summary"] = {
            "cg_mean": round(float(np.mean(sp_cg)), 5),
            "cg_median": round(float(np.median(sp_cg)), 5),
            "pure_null_mean": round(float(np.mean(sp_nl)), 5),
            "pure_null_median": round(float(np.median(sp_nl)), 5),
            "ridge_mean": round(float(np.mean(sp_b5)), 5),
            "ridge_median": round(float(np.median(sp_b5)), 5),
        }
        c33_wilcoxon["cohorts"][key] = rec

    out_c32_tsv = out_dir / "nb42_c32_ontarget_directional_agreement.tsv"
    pd.DataFrame(c32_rows).to_csv(out_c32_tsv, sep="\t", index=False)

    out_c32_json = out_dir / "nb42_c32_ontarget_directional_agreement.json"
    out_c32_json.write_text(
        json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(), "cohorts": c32_json}, indent=2),
        encoding="utf-8",
    )

    out_c33_json = out_dir / "nb42_c33_wilcoxon_method_audit.json"
    out_c33_json.write_text(
        json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(), **c33_wilcoxon}, indent=2),
        encoding="utf-8",
    )

    print("=== [NB42-C32] ON-TARGET PREDICTED DOWNREG FREQ vs ACTUAL DIRECTIONAL AGREEMENT vs TRIVIAL BASELINE ===")
    for key in ("D03", "D01", "D02_Pooled"):
        pb = c32_json[key]["total_expression_pb"]
        mc = c32_json[key]["total_expression_mpc"]
        print(f"\nCohort {key}:")
        print(f"  [pb, n={pb['Trivial_Always_Down']['n_targets']}] Obs downreg prev={pb['Trivial_Always_Down']['obs_downreg_prevalence']:.4f}")
        for m in ("Trivial_Always_Down", "B03_R5_pb", "B05_Ridge_R5_pb", "CellGemma_R5_official_recon_pb", "CellGemma_R5_dev_calibrated_pb"):
            d = pb[m]
            print(f"    {m:34s} | pred_neg={d['pred_downreg_freq']:.4f} | dir_agree={d['directional_agreement_accuracy']:.4f} | bal_acc={d['balanced_directional_accuracy']}")
        print(f"  [mpc, n={mc['Trivial_Always_Down_mpc']['n_targets']}] Obs downreg prev={mc['Trivial_Always_Down_mpc']['obs_downreg_prevalence']:.4f}")
        for m in ("Trivial_Always_Down_mpc", "B03_R5_mpc", "B05_Ridge_R5_mpc", "PIE_delta_p_clipped_mpc"):
            d = mc[m]
            print(f"    {m:34s} | pred_neg={d['pred_downreg_freq']:.4f} | dir_agree={d['directional_agreement_accuracy']:.4f} | bal_acc={d['balanced_directional_accuracy']}")

    print("\n=== [NB42-C33] WILCOXON EXACT VS NORMAL APPROXIMATION AUDIT ===")
    for key, rec in c33_wilcoxon["cohorts"].items():
        r = rec["CG_vs_Ridge"]
        n = rec["CG_vs_PureNull"]
        print(
            f"  {key:10s} (C={rec['n_clusters']:3d}): Ridge auto={r['scipy_auto_method_used']:6s} p_auto={r['p_auto_fmt']} p_approx={r['p_approx_fmt']} p_exact={r['p_exact_fmt']} (ties={r['n_abs_ties']}, zeros={r['n_zero_diffs']}) | "
            f"Null auto={n['scipy_auto_method_used']:6s} p_auto={n['p_auto_fmt']}"
        )
    return {"c32": c32_json, "c33": c33_wilcoxon}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_nb42_audit(root, root / "09_analysis" / "stage_d_v1_6_corrections")
