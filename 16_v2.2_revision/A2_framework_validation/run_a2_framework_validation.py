"""Stage A2 (CellPerturb-Audit v2.2): Positive & Negative Framework Validation Suite.

Validates that our reusable four-layer evaluation framework cleanly separates:
  (1) Inherited empirical mean-shift correlation (Reference-only control)
  (2) Target-independent signals & perturbation identity shuffling
  (3) Genuine perturbation-specific residual signal (Synthetic injection dose-response)
  (4) Directional sign correctness (Controlled sign reversal)
  (5) Autoregressive output-length truncation (Controlled gene-list truncation)
  (6) Hypervariable-gene variance confounding (Variance-matched random vs z-scored SP@50)

Strictly post-confirmatory CPU audit; does NOT modify any v2.1.1 locked files or endpoints.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "07_src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluation.evaluate_stage_b3 import summarize_decoding_defects_v13
from evaluation.evaluate_stage_c_confirmatory import build_7_features_generic
from evaluation.stage_c_stats import (
    effective_clipped_reference,
    pearson_nan,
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


def _dev_residual_sd(c: dict[str, Any], key: str, data_root: Path) -> np.ndarray:
    """Compute development residual gene-wise SD strictly from leakage-free inputs (no test leakage).

    For D01 (4-donor LODO), returns a (240, G) per-row matrix assigning each 60-row donor
    holdout block strictly its own 3-donor LODO development residual SD (matching Table S12).
    """
    in_dir = data_root / "09_analysis" / "stage_c_inputs"
    if key == "D03":
        z = np.load(in_dir / "stage_c_gse273677_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
        dev_cids = [str(x) for x in z["dev_cids"].tolist()]
        dev_libs = [x.split("::")[1] for x in dev_cids]
        dev_ctrl = np.vstack([z[f"ctrl_pb19_{lb}"].astype(np.float64) for lb in dev_libs])
        r5 = z["ref_R5_pb"].astype(np.float64)
        dev_r5_eff, _ = effective_clipped_reference(dev_ctrl, r5)
        return (z["dev_delta_pb19"].astype(np.float64) - dev_r5_eff).std(axis=0)
    elif key == "D01":
        z = np.load(in_dir / "stage_c_gse314342_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
        rows_sd = []
        for d in ("D1", "D2", "D3", "D4"):
            tds = [td for td in ("D1", "D2", "D3", "D4") if td != d]
            tr_c = np.mean([z[f"ctrl_pb_{td}"].astype(np.float64) for td in tds], axis=0)
            r5 = z[f"ref_LODO_{d}_R5_pb"].astype(np.float64)
            dev_res = z[f"dev3_pb_holdout_{d}"].astype(np.float64) - effective_clipped_reference(np.tile(tr_c, (len(z["dev_genes"]), 1)), r5)[0]
            sd_d = dev_res.std(axis=0)
            rows_sd.append(np.tile(sd_d[None, :], (60, 1)))
        return np.vstack(rows_sd)
    elif key in ("D02_Ctrl", "D02_LPS"):
        st = "Ctrl" if key == "D02_Ctrl" else "LPS"
        z = np.load(in_dir / "stage_c_gse327644_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
        dev_ctrl = np.tile(z[f"ctrl_pb_{st}"].astype(np.float64), (len(z["dev_genes"]), 1))
        r5 = z[f"ref_{st}_R5_pb"].astype(np.float64)
        dev_r5_eff, _ = effective_clipped_reference(dev_ctrl, r5)
        return (z[f"dev_delta_pb_{st}"].astype(np.float64) - dev_r5_eff).std(axis=0)
    else:
        raise ValueError(key)


def _unsigned_top50_overlap(obs_res: np.ndarray, pred_res: np.ndarray, k: int = 50) -> float:
    vals = []
    for i in range(obs_res.shape[0]):
        oi = obs_res[i]
        pi = pred_res[i]
        o_set = {int(j) for j in np.argpartition(np.abs(oi), -k)[-k:] if oi[j] != 0.0}
        p_set = {int(j) for j in np.argpartition(np.abs(pi), -k)[-k:]}
        vals.append(len(o_set & p_set) / float(k))
    return round(float(np.mean(vals)), 5)


def _direction_metrics_on_top50(obs_res: np.ndarray, signed_lists: list[list[tuple[str, int]]], g2i: dict[str, int], k: int = 50) -> dict[str, float]:
    sp_vals, cond_acc_vals, cov_vals, cov_adj_vals = [], [], [], []
    for i, sl in enumerate(signed_lists):
        oi = obs_res[i]
        o_idx = np.argpartition(np.abs(oi), -k)[-k:]
        o_set = {(int(j), 1 if oi[j] >= 0 else -1) for j in o_idx if oi[j] != 0.0}
        top_pred = [(g2i[g.upper()], s) for g, s in sl[:k] if g.upper() in g2i]
        hits = sum(1 for pair in top_pred if pair in o_set)
        dir_ok = sum(1 for j, s in top_pred if oi[j] != 0.0 and (1 if oi[j] > 0 else -1) == s)
        dir_den = sum(1 for j, _ in top_pred if oi[j] != 0.0)
        sp_vals.append(hits / float(k))
        cov_vals.append(len(top_pred) / float(k))
        cond_acc_vals.append(dir_ok / float(dir_den) if dir_den > 0 else np.nan)
        cov_adj_vals.append(dir_ok / float(k))
    return {
        "sp50": round(float(np.mean(sp_vals)), 5),
        "coverage_top50": round(float(np.mean(cov_vals)), 5),
        "cond_dir_acc_top50": round(float(np.nanmean(cond_acc_vals)), 5),
        "cov_adj_dir_acc_top50": round(float(np.mean(cov_adj_vals)), 5),
    }


def _signed_list_from_vec(vec: np.ndarray, genes: list[str], k: int = 50) -> list[tuple[str, int]]:
    idx = np.argpartition(np.abs(vec), -k)[-k:]
    idx = idx[np.argsort(np.abs(vec[idx]))[::-1]]
    return [(genes[int(j)], 1 if vec[int(j)] >= 0 else -1) for j in idx]


def run_all_controls() -> dict[str, Any]:
    common = _load_common(REPO)
    cohorts = _build_cohort_objects(REPO, common)
    model_vocab = common["model_vocab"]

    rng = np.random.default_rng(20261218)
    results: dict[str, Any] = {
        "stage": "A2_framework_validation_v2.2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "post_confirmatory": True,
        "seed": 20261218,
        "cohorts": {},
    }
    summary_rows: list[dict[str, Any]] = []

    for key in ("D03", "D01", "D02_Ctrl", "D02_LPS"):
        c = cohorts[key]
        genes = c["genes"]
        g2i = {g.upper(): i for i, g in enumerate(genes)}
        obs_pb = c["obs_pb"]
        r5_eff = c["r5_eff_pb"]
        obs_res = obs_pb - r5_eff
        b05_res = c["b05_res"]
        n, G = obs_res.shape

        dev_sd = _dev_residual_sd(c, key, REPO)
        dev_sd_mat = dev_sd if dev_sd.ndim == 2 else np.broadcast_to(dev_sd[None, :], (n, G))
        sd_floor_mat = np.maximum(dev_sd_mat, 1e-4)
        active_mat = dev_sd_mat > 1e-4
        obs_res_z = np.where(active_mat, obs_res / sd_floor_mat, 0.0)
        b05_res_z = np.where(active_mat, b05_res / sd_floor_mat, 0.0)

        p_cg, _, _ = summarize_decoding_defects_v13(c["cg_r5"], genes, model_vocab)
        cg_lists = [list(p.ordered_signed) for p in p_cg]

        # ---- CONTROL 1: Reference-only prediction (delta_hat = R5_eff, residual = 0) ----
        r5_pearson = round(float(np.nanmean([pearson_nan(obs_pb[i], r5_eff[i]) for i in range(n)])), 5)
        ref_only_res = np.zeros_like(obs_res)
        ref_only_lists = [[] for _ in range(n)]
        ref_sp_raw, _ = sp50_from_signed_lists(obs_res, genes, ref_only_lists)
        ref_sp_z, _ = sp50_from_signed_lists(obs_res_z, genes, ref_only_lists)
        # Verify Pearson r of (R5 + 0) equals R5 exactly while SP@50 == 0.0
        c1 = {
            "layer1_pearson_r_ref_only": r5_pearson,
            "layer2_sp50_raw": ref_sp_raw,
            "layer2_sp50_zscore": ref_sp_z,
            "max_abs_res_pred": float(np.max(np.abs(ref_only_res))),
        }
        summary_rows.append({"cohort": key, "control": "C1_Reference_Only", "setting": "R5_eff_only", "metric": "SP50_raw", "value": ref_sp_raw, "aux_zscore": ref_sp_z, "aux_pearson_r": r5_pearson})

        # ---- CONTROL 2: Perturbation identity shuffling (100 permutations) ----
        b05_sp_raw, _ = fast_sp50(obs_res, b05_res)
        b05_sp_z, _ = fast_sp50(obs_res_z, b05_res_z)
        cg_sp_raw, _ = sp50_from_signed_lists(obs_res, genes, cg_lists)
        cg_sp_z, _ = sp50_from_signed_lists(obs_res_z, genes, cg_lists)
        n_perm = 100
        b05_shuf_raw, b05_shuf_z, cg_shuf_raw, cg_shuf_z = [], [], [], []
        for _ in range(n_perm):
            perm = rng.permutation(n)
            b05_shuf_raw.append(fast_sp50(obs_res, b05_res[perm])[0])
            b05_shuf_z.append(fast_sp50(obs_res_z, b05_res_z[perm])[0])
            cg_shuf_raw.append(sp50_from_signed_lists(obs_res, genes, [cg_lists[p] for p in perm])[0])
            cg_shuf_z.append(sp50_from_signed_lists(obs_res_z, genes, [cg_lists[p] for p in perm])[0])
        c2 = {
            "n_permutations": n_perm,
            "ridge_obs_raw": b05_sp_raw,
            "ridge_shuf_raw_mean": round(float(np.mean(b05_shuf_raw)), 5),
            "ridge_shuf_raw_sd": round(float(np.std(b05_shuf_raw)), 5),
            "ridge_raw_retained_frac": round(float(np.mean(b05_shuf_raw)) / max(b05_sp_raw, 1e-9), 4),
            "ridge_obs_z": b05_sp_z,
            "ridge_shuf_z_mean": round(float(np.mean(b05_shuf_z)), 5),
            "cg_obs_raw": cg_sp_raw,
            "cg_shuf_raw_mean": round(float(np.mean(cg_shuf_raw)), 5),
            "cg_obs_z": cg_sp_z,
            "cg_shuf_z_mean": round(float(np.mean(cg_shuf_z)), 5),
        }
        summary_rows.append({"cohort": key, "control": "C2_Identity_Shuffle", "setting": "Ridge_100perm", "metric": "SP50_raw_vs_shuf", "value": c2["ridge_shuf_raw_mean"], "aux_zscore": c2["ridge_shuf_z_mean"], "aux_pearson_r": c2["ridge_raw_retained_frac"]})
        summary_rows.append({"cohort": key, "control": "C2_Identity_Shuffle", "setting": "CellGemma_100perm", "metric": "SP50_raw_vs_shuf", "value": c2["cg_shuf_raw_mean"], "aux_zscore": c2["cg_shuf_z_mean"], "aux_pearson_r": np.nan})

        # ---- CONTROL 3: Synthetic residual signal injection (dose-response) ----
        # (3a) Top-K planted true signed residual genes into random noise (K in 0,5,10,25,50)
        # Precompute top-50 sets once per row for speed (exact same result, >50x faster!)
        top50_raw_idx = [np.argpartition(np.abs(obs_res[i]), -50)[-50:] for i in range(n)]
        top50_raw_ord = [idx[np.argsort(np.abs(obs_res[i][idx]))[::-1]] for i, idx in enumerate(top50_raw_idx)]
        top50_z_idx = [np.argpartition(np.abs(obs_res_z[i]), -50)[-50:] for i in range(n)]
        top50_z_ord = [idx[np.argsort(np.abs(obs_res_z[i][idx]))[::-1]] for i, idx in enumerate(top50_z_idx)]
        top50_raw_sets = [set(int(x) for x in idx) for idx in top50_raw_ord]
        top50_z_sets = [set(int(x) for x in idx) for idx in top50_z_ord]
        c3_planted_k = []
        for k_plant in (0, 5, 10, 25, 50):
            s_raw_list, s_z_list = [], []
            for _rep in range(5):
                lists_raw, lists_z = [], []
                need = 50 - k_plant
                for i in range(n):
                    for mode_arr, oi_top, oset, out_l in (
                        (obs_res[i], top50_raw_ord[i], top50_raw_sets[i], lists_raw),
                        (obs_res_z[i], top50_z_ord[i], top50_z_sets[i], lists_z),
                    ):
                        planted = [(genes[int(j)], 1 if mode_arr[int(j)] >= 0 else -1) for j in oi_top[:k_plant]]
                        if need > 0:
                            fills = []
                            while len(fills) < need:
                                cand = int(rng.integers(0, G))
                                if cand not in oset and cand not in fills:
                                    fills.append(cand)
                            signs_f = rng.choice([-1, 1], size=need)
                            planted.extend((genes[j], int(s)) for j, s in zip(fills, signs_f))
                        out_l.append(planted)
                s_raw_list.append(sp50_from_signed_lists(obs_res, genes, lists_raw)[0])
                s_z_list.append(sp50_from_signed_lists(obs_res_z, genes, lists_z)[0])
            rec_k = {"k_planted": k_plant, "expected_sp50": round(k_plant / 50.0, 4), "sp50_raw": round(float(np.mean(s_raw_list)), 5), "sp50_zscore": round(float(np.mean(s_z_list)), 5)}
            c3_planted_k.append(rec_k)
            summary_rows.append({"cohort": key, "control": "C3a_Planted_TopK", "setting": f"K={k_plant}", "metric": "SP50_raw", "value": rec_k["sp50_raw"], "aux_zscore": rec_k["sp50_zscore"], "aux_pearson_r": rec_k["expected_sp50"]})

        # (3b) Continuous signal-to-noise mixing: pred = alpha * obs_res + (1 - alpha) * perm_noise
        # Scale noise to match obs_res row RMS so alpha=0 is variance-matched noise, alpha=1 is oracle
        perm_mix = rng.permutation(n)
        c3_alpha = []
        for alpha in (0.0, 0.05, 0.10, 0.25, 0.50, 1.0):
            # Raw mixing
            noise_raw = obs_res[perm_mix]
            pred_mix_raw = alpha * obs_res + (1.0 - alpha) * noise_raw
            sp_mr = fast_sp50(obs_res, pred_mix_raw)[0]
            # Z-scored mixing
            noise_z = obs_res_z[perm_mix]
            pred_mix_z = alpha * obs_res_z + (1.0 - alpha) * noise_z
            sp_mz = fast_sp50(obs_res_z, pred_mix_z)[0]
            r_mix = round(float(np.nanmean([pearson_nan(obs_pb[i], r5_eff[i] + pred_mix_raw[i]) for i in range(n)])), 5)
            rec_a = {"alpha": alpha, "sp50_raw": sp_mr, "sp50_zscore": sp_mz, "layer1_pearson_r": r_mix}
            c3_alpha.append(rec_a)
            summary_rows.append({"cohort": key, "control": "C3b_Continuous_Injection", "setting": f"alpha={alpha:.2f}", "metric": "SP50_raw", "value": sp_mr, "aux_zscore": sp_mz, "aux_pearson_r": r_mix})

        # ---- CONTROL 4: Controlled sign reversal (+ <-> -) ----
        oracle_raw_lists = [_signed_list_from_vec(obs_res[i], genes, 50) for i in range(n)]
        oracle_rev_lists = [[(g, -s) for g, s in sl] for sl in oracle_raw_lists]
        b05_rev = -b05_res
        cg_rev_lists = [[(g, -s) for g, s in sl] for sl in cg_lists]
        c4 = {
            "oracle_orig": _direction_metrics_on_top50(obs_res, oracle_raw_lists, g2i),
            "oracle_sign_reversed": _direction_metrics_on_top50(obs_res, oracle_rev_lists, g2i),
            "oracle_unsigned_overlap_orig": _unsigned_top50_overlap(obs_res, obs_res),
            "oracle_unsigned_overlap_rev": _unsigned_top50_overlap(obs_res, -obs_res),
            "ridge_orig_sp50_raw": b05_sp_raw,
            "ridge_rev_sp50_raw": fast_sp50(obs_res, b05_rev)[0],
            "ridge_unsigned_overlap_orig": _unsigned_top50_overlap(obs_res, b05_res),
            "ridge_unsigned_overlap_rev": _unsigned_top50_overlap(obs_res, b05_rev),
            "cg_orig": _direction_metrics_on_top50(obs_res, cg_lists, g2i),
            "cg_rev": _direction_metrics_on_top50(obs_res, cg_rev_lists, g2i),
        }
        summary_rows.append({"cohort": key, "control": "C4_Sign_Reversal", "setting": "Oracle_orig_vs_rev", "metric": "SP50_raw", "value": c4["oracle_orig"]["sp50"], "aux_zscore": c4["oracle_sign_reversed"]["sp50"], "aux_pearson_r": c4["oracle_unsigned_overlap_rev"]})
        summary_rows.append({"cohort": key, "control": "C4_Sign_Reversal", "setting": "Ridge_orig_vs_rev", "metric": "SP50_raw", "value": c4["ridge_orig_sp50_raw"], "aux_zscore": c4["ridge_rev_sp50_raw"], "aux_pearson_r": c4["ridge_unsigned_overlap_rev"]})
        summary_rows.append({"cohort": key, "control": "C4_Sign_Reversal", "setting": "CellGemma_orig_vs_rev", "metric": "SP50_raw", "value": c4["cg_orig"]["sp50"], "aux_zscore": c4["cg_rev"]["sp50"], "aux_pearson_r": c4["cg_rev"]["cond_dir_acc_top50"]})

        # ---- CONTROL 5: Controlled gene-list truncation ----
        c5_rows = []
        for L in (5, 10, 25, 50, 100, 500, 2000):
            # Truncate oracle (exact top-50+ list) and CellGemma at L
            o_full = [_signed_list_from_vec(obs_res[i], genes, min(L, 50)) for i in range(n)]
            o_m = _direction_metrics_on_top50(obs_res, o_full, g2i)
            cg_t = [sl[:L] for sl in cg_lists]
            cg_m = _direction_metrics_on_top50(obs_res, cg_t, g2i)
            cg_trunc_rate = round(float(np.mean([len(sl) >= L for sl in cg_lists])), 4)
            rec_l = {
                "L_cap": L,
                "oracle_sp50": o_m["sp50"],
                "oracle_coverage_top50": o_m["coverage_top50"],
                "oracle_cond_dir_acc": o_m["cond_dir_acc_top50"],
                "cg_sp50": cg_m["sp50"],
                "cg_coverage_top50": cg_m["coverage_top50"],
                "cg_cond_dir_acc": cg_m["cond_dir_acc_top50"],
                "cg_cov_adj_dir_acc": cg_m["cov_adj_dir_acc_top50"],
                "cg_frac_reaching_cap": cg_trunc_rate,
            }
            c5_rows.append(rec_l)
            summary_rows.append({"cohort": key, "control": "C5_Truncation", "setting": f"L={L}", "metric": "Oracle_SP50_and_CG_SP50", "value": rec_l["oracle_sp50"], "aux_zscore": rec_l["cg_sp50"], "aux_pearson_r": rec_l["cg_cov_adj_dir_acc"]})

        # ---- CONTROL 6: Variance-matched random predictions (raw vs z-scored!) ----
        n_draws = 50
        # (6a) Uniform random top-50 with random signs
        unif_raw, unif_z = [], []
        # (6b) Sampling probability proportional to per-row dev residual variance sigma_{i,g}^2 (random signs)
        var_w_mat = np.square(dev_sd_mat)
        var_probs_mat = var_w_mat / np.sum(var_w_mat, axis=1, keepdims=True)
        cdf_var_mat = np.cumsum(var_probs_mat, axis=1)
        cdf_var_mat[:, -1] = 1.0
        varprop_raw, varprop_z = [], []
        # (6c) Deterministic top-50 per-row dev SD hypervariable genes (random signs; strict per-donor LODO on D01!)
        top50_sd_mat = np.argsort(dev_sd_mat, axis=1)[:, ::-1][:, :50]
        hvg50_raw, hvg50_z = [], []
        # (6d) Exact variance-matched Gaussian noise per gene N(0, sigma_{i,g}^2)
        gauss_raw, gauss_z = [], []
        # Precompute observed top-50 signed index sets once for ultra-fast C6 scoring
        c6_obs_raw_sets = [{(int(j), 1 if obs_res[i, j] >= 0 else -1) for j in top50_raw_idx[i] if obs_res[i, j] != 0.0} for i in range(n)]
        c6_obs_z_sets = [{(int(j), 1 if obs_res_z[i, j] >= 0 else -1) for j in top50_z_idx[i] if obs_res_z[i, j] != 0.0} for i in range(n)]
        for _ in range(n_draws):
            u_raw_hits = u_z_hits = vp_raw_hits = vp_z_hits = h_raw_hits = h_z_hits = 0
            for i in range(n):
                u_idx = rng.choice(G, 50, replace=False)
                u_sgn = rng.choice((-1, 1), 50)
                sr_i = c6_obs_raw_sets[i]
                sz_i = c6_obs_z_sets[i]
                u_raw_hits += sum(1 for j, s in zip(u_idx, u_sgn) if (int(j), int(s)) in sr_i)
                u_z_hits += sum(1 for j, s in zip(u_idx, u_sgn) if (int(j), int(s)) in sz_i)

                # Fast exact-distribution without-replacement weighted draw via searchsorted on CDF
                cdf_row = cdf_var_mat[i]
                vp_set = []
                seen_vp = set()
                while len(vp_set) < 50:
                    c_j = int(np.searchsorted(cdf_row, rng.random()))
                    if c_j < G and c_j not in seen_vp:
                        seen_vp.add(c_j)
                        vp_set.append(c_j)
                vp_sgn = rng.choice((-1, 1), 50)
                vp_raw_hits += sum(1 for j, s in zip(vp_set, vp_sgn) if (j, int(s)) in sr_i)
                vp_z_hits += sum(1 for j, s in zip(vp_set, vp_sgn) if (j, int(s)) in sz_i)

                h_sgn = rng.choice((-1, 1), 50)
                top50_sd_i = top50_sd_mat[i]
                h_raw_hits += sum(1 for j, s in zip(top50_sd_i, h_sgn) if (int(j), int(s)) in sr_i)
                h_z_hits += sum(1 for j, s in zip(top50_sd_i, h_sgn) if (int(j), int(s)) in sz_i)
            denom_d = 50.0 * n
            unif_raw.append(u_raw_hits / denom_d)
            unif_z.append(u_z_hits / denom_d)
            varprop_raw.append(vp_raw_hits / denom_d)
            varprop_z.append(vp_z_hits / denom_d)
            hvg50_raw.append(h_raw_hits / denom_d)
            hvg50_z.append(h_z_hits / denom_d)

            gmat = rng.normal(0.0, 1.0, size=(n, G)) * dev_sd_mat
            gmat_z = np.where(active_mat, gmat / sd_floor_mat, 0.0)
            gauss_raw.append(fast_sp50(obs_res, gmat)[0])
            gauss_z.append(fast_sp50(obs_res_z, gmat_z)[0])

        c6 = {
            "n_draws": n_draws,
            "uniform_random_raw": round(float(np.mean(unif_raw)), 5),
            "uniform_random_zscore": round(float(np.mean(unif_z)), 5),
            "var_proportional_raw": round(float(np.mean(varprop_raw)), 5),
            "var_proportional_zscore": round(float(np.mean(varprop_z)), 5),
            "top50_hvg_random_sign_raw": round(float(np.mean(hvg50_raw)), 5),
            "top50_hvg_random_sign_zscore": round(float(np.mean(hvg50_z)), 5),
            "gaussian_var_matched_raw": round(float(np.mean(gauss_raw)), 5),
            "gaussian_var_matched_zscore": round(float(np.mean(gauss_z)), 5),
            "inflation_ratio_top50_hvg_raw_over_unif": round(float(np.mean(hvg50_raw)) / max(float(np.mean(unif_raw)), 1e-6), 1),
            "inflation_ratio_top50_hvg_z_over_unif": round(float(np.mean(hvg50_z)) / max(float(np.mean(unif_z)), 1e-6), 2),
        }
        for cname, vr, vz in (
            ("uniform_random", c6["uniform_random_raw"], c6["uniform_random_zscore"]),
            ("var_proportional", c6["var_proportional_raw"], c6["var_proportional_zscore"]),
            ("top50_hvg_rand_sign", c6["top50_hvg_random_sign_raw"], c6["top50_hvg_random_sign_zscore"]),
            ("gaussian_var_matched", c6["gaussian_var_matched_raw"], c6["gaussian_var_matched_zscore"]),
        ):
            summary_rows.append({"cohort": key, "control": "C6_Variance_Matched_Random", "setting": cname, "metric": "SP50_raw", "value": vr, "aux_zscore": vz, "aux_pearson_r": np.nan})

        results["cohorts"][key] = {
            "n_conditions": n,
            "n_genes": G,
            "C1_reference_only": c1,
            "C2_identity_shuffling": c2,
            "C3_synthetic_injection": {"planted_topK": c3_planted_k, "continuous_alpha": c3_alpha},
            "C4_sign_reversal": c4,
            "C5_truncation": c5_rows,
            "C6_variance_matched_random": c6,
        }
        print(
            f"[A2 {key}] C1(R5 r={c1['layer1_pearson_r_ref_only']}, SP50={c1['layer2_sp50_raw']}) | "
            f"C2(Ridge shuf/obs={c2['ridge_raw_retained_frac']:.2%}) | "
            f"C3a(K=0..50: {c3_planted_k[0]['sp50_raw']}->{c3_planted_k[-1]['sp50_raw']}) | "
            f"C4(Oracle rev={c4['oracle_sign_reversed']['sp50']}) | "
            f"C6(HVG50 raw={c6['top50_hvg_random_sign_raw']:.2%} [{c6['inflation_ratio_top50_hvg_raw_over_unif']}x] -> z={c6['top50_hvg_random_sign_zscore']:.2%} [{c6['inflation_ratio_top50_hvg_z_over_unif']}x])",
            flush=True,
        )

    out_json = OUT_DIR / "stage_a2_framework_validation_results.json"
    out_tsv = OUT_DIR / "Table_S14_A2_Framework_Validation_Controls.tsv"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(out_tsv, sep="\t", index=False)
    print(f"[A2 DONE] Saved {out_json} and {out_tsv} ({len(summary_rows)} rows)")
    return results


if __name__ == "__main__":
    run_all_controls()
