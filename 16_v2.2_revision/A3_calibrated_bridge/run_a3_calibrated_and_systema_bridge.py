"""Stage A3-CPU Upgrade 2 (CellPerturb-Audit v2.2):
Calibrated-Metrics & Systema Bridge (Table S18 — Revised Artifact-Free Formulation).

Key methodological safeguards (fixing shared-reference and cross-scale artifacts):
  1. Zero-shot PIE (native mpc scale):
     - Systema perturbation-centered Centroid Accuracy (CA / PDS) uses true cohort-mean centering:
       obs_c = obs_mc - mean_p(obs_mc) vs pred_c = pie_dp - mean_p(pie_dp) — zero shared -R0 subtraction!
     - Weighted calibrated metrics (WMSE, wR^2_vs_R0, wCos) evaluate total shifts (obs_mc vs pie_dp)
       directly, anchored against clipped R0_mpc (so near-zero predictions yield wCos ≈ 0, never fake 0.47).
  2. Zero-shot STATE (ST-SE and ST-HVG, native mpc scale matching Table S9):
     - Evaluated strictly on native mpc (obs_mc, r5_eff_mc, r0_eff_mc) over supported HVG subsets
       (D03 n=3, D02_Ctrl n=24, D02_LPS n=24; D01 n=1 -> CA N/A) vs matched-subset Ridge_mpc & PIE_mpc.
     - Perturbation-centered CA uses cohort-mean centering (zero shared-reference artifact).
  3. HVG50 random coin-flip baseline scaled by natural 1-SD dev_sd[hvg_idx] (interpretable wR^2).
  4. Runtime optimization: L1+L2+cosine on all primary models; fast BLAS L2+cosine on individual 13 decoders.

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
import torch
from sklearn.linear_model import Ridge

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "src", REPO / "07_src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cellperturb_audit.calibrated import (
    _pairwise_distance,
    centroid_accuracy,
    centroid_accuracy_from_distance,
    dynamic_range_fraction,
    interpolated_duplicate_prediction,
    model_recovery_fraction,
    weighted_delta_r2,
    weighted_mse,
    weighted_residual_cosine,
)
from cellperturb_audit.core import (
    effective_clipped_reference,
    paired_cluster_inference,
    pearson_nan,
    standardize_residuals,
)
from evaluation.evaluate_stage_b3 import (
    build_official_decoder_features,
    summarize_decoding_defects_v13,
)
from evaluation.evaluate_stage_c_confirmatory import build_7_features_generic
from evaluation.stage_d_nb48_all13_decoders_and_zscore_null import (
    OFFICIAL_13_DECODER_NAMES,
    load_verified_official_decoders,
)
from evaluation.stage_d_part1_integrity_engine_stats import (
    _build_cohort_objects,
    _load_common,
)

OUT_DIR = Path(__file__).resolve().parent


def _weighted_r2_vs_baseline(obs: np.ndarray, pred: np.ndarray, base: np.ndarray, w: np.ndarray) -> float:
    num = np.sum(w * ((obs - pred) ** 2), axis=1)
    den = np.sum(w * ((obs - base) ** 2), axis=1)
    per = np.where(den > 1e-12, 1.0 - (num / np.maximum(den, 1e-12)), np.nan)
    return float(np.nanmean(per))


def _eval_row(
    cohort: str,
    model_name: str,
    scale_label: str,
    obs_for_ca: np.ndarray,
    pred_for_ca: np.ndarray,
    obs_for_w: np.ndarray,
    pred_for_w: np.ndarray,
    base_for_w: np.ndarray,
    dev_sd: np.ndarray | None,
    weights: np.ndarray,
    pos_for_w: np.ndarray,
    pos_type: str,
    cluster_ids: list[str],
    rng: np.random.Generator,
    include_l1: bool = True,
    n_shuf: int = 100,
    is_constant_null: bool = False,
) -> dict[str, Any]:
    n = obs_for_ca.shape[0]
    metrics_list = ("l1", "l2", "cosine") if include_l1 else ("l2", "cosine")
    _r_list = [pearson_nan(obs_for_w[i], base_for_w[i] if is_constant_null else pred_for_w[i]) for i in range(n)]
    _r_valid = [x for x in _r_list if np.isfinite(x)]
    row: dict[str, Any] = {
        "cohort": cohort,
        "model": model_name,
        "scale": scale_label,
        "n_conditions": int(n),
        "pos_control_type": pos_type,
        "pearson_r_total_check": round(float(np.mean(_r_valid)), 5) if _r_valid else None,
    }

    if n >= 2:
        zp_raw = np.linalg.norm(pred_for_ca, axis=1) <= 1e-12
        for m in metrics_list:
            if m == "l2":
                dist_l2 = _pairwise_distance(pred_for_ca, obs_for_ca, metric="l2")
                ca_raw, vec_raw = centroid_accuracy_from_distance(dist_l2, is_zero_pred=zp_raw)
                row["ca_l2_raw"] = round(ca_raw, 5)
                if is_constant_null:
                    row["ca_l2_raw_shuf_null"] = 0.5
                    row["ca_l2_raw_perm_p"] = 1.0
                else:
                    sh = [centroid_accuracy_from_distance(dist_l2[p], is_zero_pred=zp_raw[p])[0] for p in (rng.permutation(n) for _ in range(n_shuf))]
                    row["ca_l2_raw_shuf_null"] = round(float(np.mean(sh)), 5)
                    inf = paired_cluster_inference(vec_raw, np.full(n, 0.5), cluster_ids=cluster_ids, n_resamples=2000, seed=20261219)
                    row["ca_l2_raw_ci95_lo"] = round(0.5 + float(inf["ci95_low"]), 5)
                    row["ca_l2_raw_ci95_hi"] = round(0.5 + float(inf["ci95_high"]), 5)
                    row["ca_l2_raw_perm_p"] = inf["mc_perm_p_two_sided"]
            else:
                ca_raw, vec_raw = centroid_accuracy(obs_for_ca, pred_for_ca, metric=m)
                row[f"ca_{m}_raw"] = round(ca_raw, 5)
                if m == "cosine" and not is_constant_null:
                    infc = paired_cluster_inference(vec_raw, np.full(n, 0.5), cluster_ids=cluster_ids, n_resamples=2000, seed=20261219)
                    row["ca_cos_raw_perm_p"] = infc["mc_perm_p_two_sided"]

        if dev_sd is not None:
            obs_z, _ = standardize_residuals(obs_for_ca, dev_sd, sd_floor=1e-4)
            pred_z, _ = standardize_residuals(pred_for_ca, dev_sd, sd_floor=1e-4)
            zp_z = np.linalg.norm(pred_z, axis=1) <= 1e-12
            for m in metrics_list:
                if m == "l2":
                    dist_lz = _pairwise_distance(pred_z, obs_z, metric="l2")
                    ca_z, vec_z = centroid_accuracy_from_distance(dist_lz, is_zero_pred=zp_z)
                    row["ca_l2_z"] = round(ca_z, 5)
                    if is_constant_null:
                        row["ca_l2_z_shuf_null"] = 0.5
                        row["ca_l2_z_perm_p"] = 1.0
                    else:
                        shz = [centroid_accuracy_from_distance(dist_lz[p], is_zero_pred=zp_z[p])[0] for p in (rng.permutation(n) for _ in range(n_shuf))]
                        row["ca_l2_z_shuf_null"] = round(float(np.mean(shz)), 5)
                        infz = paired_cluster_inference(vec_z, np.full(n, 0.5), cluster_ids=cluster_ids, n_resamples=2000, seed=20261219)
                        row["ca_l2_z_ci95_lo"] = round(0.5 + float(infz["ci95_low"]), 5)
                        row["ca_l2_z_ci95_hi"] = round(0.5 + float(infz["ci95_high"]), 5)
                        row["ca_l2_z_perm_p"] = infz["mc_perm_p_two_sided"]
                else:
                    ca_z, vec_z = centroid_accuracy(obs_z, pred_z, metric=m)
                    row[f"ca_{m}_z"] = round(ca_z, 5)
                    if m == "cosine" and not is_constant_null:
                        infcz = paired_cluster_inference(vec_z, np.full(n, 0.5), cluster_ids=cluster_ids, n_resamples=2000, seed=20261219)
                        row["ca_cos_z_perm_p"] = infcz["mc_perm_p_two_sided"]
    else:
        for k in ("ca_l1_raw", "ca_l2_raw", "ca_cosine_raw", "ca_l1_z", "ca_l2_z", "ca_cosine_z"):
            row[k] = None

    # Weighted calibrated metrics relative to explicit baseline anchor (base_for_w)
    obs_res_w = obs_for_w - base_for_w
    pred_res_w = pred_for_w - base_for_w
    pos_res_w = pos_for_w - base_for_w
    wmse_m, _ = weighted_mse(obs_res_w, pred_res_w, weights)
    wmse_0, _ = weighted_mse(obs_res_w, np.zeros_like(obs_res_w), weights)
    wr2_m = _weighted_r2_vs_baseline(obs_for_w, pred_for_w, base_for_w, weights)
    wr2_pos = _weighted_r2_vs_baseline(obs_for_w, pos_for_w, base_for_w, weights)
    # Cosine computed on unshifted pred_for_w vs obs_for_w when base_for_w is non-zero (avoids shared -base artifact!)
    # When scale_label starts with "pb" (residual space, base_for_w == 0), obs_for_w/pred_for_w are already residuals.
    wcos_m, _ = weighted_residual_cosine(obs_for_w, pred_for_w, weights)
    wcos_pos, _ = weighted_residual_cosine(obs_for_w, pos_for_w, weights)
    wcos_base, _ = weighted_residual_cosine(obs_for_w, base_for_w, weights)

    def _r5(val: float) -> float | None:
        fv = float(val)
        return round(fv, 5) if np.isfinite(fv) else None

    row.update({
        "wmse_model": round(wmse_m, 6),
        "wmse_base": round(wmse_0, 6),
        "w_r2_vs_base": round(wr2_m, 5),
        "w_r2_pos_ctrl": round(wr2_pos, 5),
        "drf_w_r2": _r5(dynamic_range_fraction(wr2_pos, 0.0, 1.0)),
        "recovery_w_r2": _r5(model_recovery_fraction(wr2_m, 0.0, wr2_pos)),
        "w_cos_model": round(wcos_m, 5),
        "w_cos_base": round(wcos_base, 5),
        "w_cos_pos_ctrl": round(wcos_pos, 5),
        "drf_w_cos": _r5(dynamic_range_fraction(wcos_pos, wcos_base, 1.0)),
        "recovery_w_cos": _r5(model_recovery_fraction(wcos_m, wcos_base, wcos_pos)),
    })
    return row


def _build_ridge_and_controls(
    data_root: Path,
    cohorts: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, dict[str, Any]]:
    in_dir = data_root / "09_analysis" / "stage_c_inputs"
    packs: dict[str, dict[str, Any]] = {}

    # D03
    z3 = np.load(in_dir / "stage_c_gse273677_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    g3 = [str(g) for g in z3["genes"].tolist()]
    g2i3 = {g: i for i, g in enumerate(g3)}
    ext3 = [z3[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]
    dc3_cids = [str(x) for x in z3["dev_cids"].tolist()]
    dc3_libs = [x.split("::")[1] for x in dc3_cids]
    dc3_tgs = [x.split("::")[2].upper() for x in dc3_cids]
    tc3_cids = [str(x) for x in z3["sealed_test_cids"].tolist()]
    tc3_libs = [x.split("::")[1] for x in tc3_cids]
    tc3_tgs = [x.split("::")[2].upper() for x in tc3_cids]
    dc3 = np.vstack([z3[f"ctrl_pb19_{lb}"].astype(np.float64) for lb in dc3_libs])
    tc3 = np.vstack([z3[f"ctrl_pb19_{lb}"].astype(np.float64) for lb in tc3_libs])
    dev_res3 = z3["dev_delta_pb19"].astype(np.float64) - effective_clipped_reference(dc3, z3["ref_R5_pb"].astype(np.float64))[0]
    obs_res3 = cohorts["D03"]["obs_pb"] - cohorts["D03"]["r5_eff_pb"]
    Xd3 = build_7_features_generic(dc3_tgs, dc3_libs, ["GWAS", "RQC"], dc3, ext3, g2i3)
    Xt3 = build_7_features_generic(tc3_tgs, tc3_libs, ["GWAS", "RQC"], tc3, ext3, g2i3)
    ridge3 = Ridge(alpha=1.0).fit(Xd3, dev_res3).predict(Xt3)
    shuf3 = Ridge(alpha=1.0).fit(Xd3, dev_res3[rng.permutation(len(dev_res3))]).predict(Xt3)
    packs["D03"] = {"obs_res": obs_res3, "dev_sd": dev_res3.std(axis=0), "ridge": ridge3, "shuf_train": shuf3}

    # D02 Ctrl / LPS
    z2 = np.load(in_dir / "stage_c_gse327644_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    g2 = [str(g) for g in z2["genes"].tolist()]
    g2i2 = {g: i for i, g in enumerate(g2)}
    ext2 = [z2[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]
    dg2 = [str(g).upper() for g in z2["dev_genes"].tolist()]
    tg2 = [str(g).upper() for g in z2["sealed_test_genes"].tolist()]
    for st in ("Ctrl", "LPS"):
        k = f"D02_{st}"
        dc = np.tile(z2[f"ctrl_pb_{st}"].astype(np.float64), (len(dg2), 1))
        tc = cohorts[k]["ctrl_pb"]
        dev_res = z2[f"dev_delta_pb_{st}"].astype(np.float64) - effective_clipped_reference(dc, z2[f"ref_{st}_R5_pb"].astype(np.float64))[0]
        obs_res = cohorts[k]["obs_pb"] - cohorts[k]["r5_eff_pb"]
        Xd = build_7_features_generic(dg2, [st] * len(dg2), [st], dc, ext2, g2i2)
        Xt = build_7_features_generic(tg2, [st] * len(tg2), [st], tc, ext2, g2i2)
        ridge = Ridge(alpha=1.0).fit(Xd, dev_res).predict(Xt)
        shuf = Ridge(alpha=1.0).fit(Xd, dev_res[rng.permutation(len(dev_res))]).predict(Xt)
        packs[k] = {"obs_res": obs_res, "dev_sd": dev_res.std(axis=0), "ridge": ridge, "shuf_train": shuf}

    # D01 4-donor LODO pooled
    z1 = np.load(in_dir / "stage_c_gse314342_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    g1 = [str(g) for g in z1["genes"].tolist()]
    g2i1 = {g: i for i, g in enumerate(g1)}
    ext1 = [z1[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]
    dg1 = [str(g).upper() for g in z1["dev_genes"].tolist()]
    f60 = [str(g).upper() for g in z1["frozen60_genes"].tolist()]
    d01_obs = cohorts["D01"]["obs_pb"] - cohorts["D01"]["r5_eff_pb"]
    sds, r_chunks, s_chunks = [], [], []
    for d in ("D1", "D2", "D3", "D4"):
        tds = [td for td in ("D1", "D2", "D3", "D4") if td != d]
        tr_c = np.tile(np.mean([z1[f"ctrl_pb_{td}"].astype(np.float64) for td in tds], axis=0), (len(dg1), 1))
        tc = np.tile(z1[f"ctrl_pb_{d}"].astype(np.float64), (len(f60), 1))
        dev_res = z1[f"dev3_pb_holdout_{d}"].astype(np.float64) - effective_clipped_reference(tr_c, z1[f"ref_LODO_{d}_R5_pb"].astype(np.float64))[0]
        sds.append(dev_res.std(axis=0))
        Xd = build_7_features_generic(dg1, ["Rest"] * len(dg1), ["Rest"], tr_c, ext1, g2i1)
        Xt = build_7_features_generic(f60, ["Rest"] * len(f60), ["Rest"], tc, ext1, g2i1)
        r_chunks.append(Ridge(alpha=1.0).fit(Xd, dev_res).predict(Xt))
        s_chunks.append(Ridge(alpha=1.0).fit(Xd, dev_res[rng.permutation(len(dev_res))]).predict(Xt))
    packs["D01"] = {
        "obs_res": d01_obs,
        "dev_sd": np.mean(np.vstack(sds), axis=0),
        "ridge": np.vstack(r_chunks),
        "shuf_train": np.vstack(s_chunks),
    }
    return packs


def _run_13_decoders_on_arm(c: dict[str, Any], decoders: dict[str, Any], model_vocab: set[str]) -> dict[str, np.ndarray]:
    genes = c["genes"]
    g2i = {g: i for i, g in enumerate(genes)}
    ctrl_pb, r5_pb, r5_eff_pb = c["ctrl_pb"], c["r5_pb"], c["r5_eff_pb"]
    bases = np.maximum(0.0, ctrl_pb + r5_pb)
    p_r5, tr_r5, _ = summarize_decoding_defects_v13(c["cg_r5"], genes, model_vocab)

    feat_chunks, cval_chunks, row_slices = [], [], []
    offset = 0
    for i, (parsed, is_trunc) in enumerate(zip(p_r5, tr_r5)):
        up_v = [g for g in parsed.pred_up if g in g2i]
        dn_v = [g for g in parsed.pred_down if g in g2i]
        feats_np, cvals_np, idxs = build_official_decoder_features(
            up_v, dn_v, bases[i], g2i, is_truncated=bool(is_trunc), apply_truncation_floor=True
        )
        if idxs:
            feat_chunks.append(feats_np)
            cval_chunks.append(cvals_np)
            row_slices.append((offset, offset + len(idxs), idxs))
            offset += len(idxs)
        else:
            row_slices.append((offset, offset, []))

    all_ft = torch.from_numpy(np.vstack(feat_chunks)) if feat_chunks else None
    all_ct = torch.from_numpy(np.concatenate(cval_chunks)) if cval_chunks else None
    base_res = bases - ctrl_pb - r5_eff_pb
    preds_by_dec: dict[str, np.ndarray] = {}
    for dname in OFFICIAL_13_DECODER_NAMES:
        dec = decoders[dname]
        pr = base_res.copy()
        if all_ft is not None and all_ct is not None:
            with torch.no_grad():
                vals = dec(all_ft, all_ct).numpy().flatten()
            for i, (s0, s1, idxs) in enumerate(row_slices):
                if idxs:
                    pr[i, idxs] += vals[s0:s1]
        preds_by_dec[dname] = pr
    return preds_by_dec


def _cg_signed_unit_residual(c: dict[str, Any], model_vocab: set[str], dev_sd: np.ndarray, top_k: int = 50) -> np.ndarray:
    genes = c["genes"]
    g2i = {g: i for i, g in enumerate(genes)}
    p_r5, _, _ = summarize_decoding_defects_v13(c["cg_r5"], genes, model_vocab)
    mat = np.zeros_like(c["obs_pb"], dtype=np.float64)
    for i, parsed in enumerate(p_r5):
        for rank, (g, sgn) in enumerate(parsed.ordered_signed[:top_k]):
            j = g2i.get(g.upper())
            if j is not None:
                mat[i, j] = float(sgn) * float(dev_sd[j])
    return mat


def main() -> None:
    torch.set_num_threads(1)
    rng = np.random.default_rng(20261219)
    common = _load_common(REPO)
    cohorts = _build_cohort_objects(REPO, common)
    model_vocab = common["model_vocab"]
    decoders, dec_meta = load_verified_official_decoders(REPO)
    packs = _build_ridge_and_controls(REPO, cohorts, rng)
    print("[S18 v2] Ready — running artifact-free Systema & calibrated-metrics audit...", flush=True)

    in_dir = REPO / "09_analysis" / "stage_c_inputs"
    z1_in = np.load(in_dir / "stage_c_gse314342_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    z1_gt = np.load(in_dir / "CUSTODIAN_ONLY_stage_c_gse314342_frozen60_dual_gt.npz", allow_pickle=True)
    z2_in = np.load(in_dir / "stage_c_gse327644_inputs_LEAKAGE_FREE.npz", allow_pickle=True)

    # Biological cross-donor LODO positive control for D01 (pb and mpc scales)
    obs_pb_4d = np.stack([z1_gt[f"obs_delta_pb_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)
    obs_mc_4d_full = np.stack([z1_gt[f"obs_delta_mpc_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)
    r5_d01_eff = cohorts["D01"]["r5_eff_pb"]
    d01_bio_pos_res = np.zeros_like(packs["D01"]["obs_res"])
    d01_bio_weights = np.zeros_like(packs["D01"]["obs_res"])
    for di in range(4):
        others = [k for k in range(4) if k != di]
        om = obs_pb_4d[others].mean(axis=0)
        d01_bio_pos_res[di * 60 : (di + 1) * 60] = om - r5_d01_eff[di * 60 : (di + 1) * 60]
        d01_bio_weights[di * 60 : (di + 1) * 60] = np.abs(om)

    all_rows: list[dict[str, Any]] = []
    decoder_rows: list[dict[str, Any]] = []

    for key in ("D03", "D01", "D02_Ctrl", "D02_LPS"):
        c = cohorts[key]
        pk = packs[key]
        obs_res = pk["obs_res"]
        dev_sd = pk["dev_sd"]
        clusters = [str(x) for x in c["clusters"]]
        n, g = obs_res.shape
        zero = np.zeros_like(obs_res)

        if key == "D01":
            weights, pos_res, pos_type = d01_bio_weights, d01_bio_pos_res, "bio_LODO_3donor_mean"
        else:
            weights = np.abs(obs_res)
            pos_res = interpolated_duplicate_prediction(obs_res, weights)
            pos_type = "interpolated_duplicate_alpha"

        # 1. PB residual-space models (base_for_w == 0)
        all_rows.append(_eval_row(key, "R5_eff_ref_only", "pb_resid", obs_res, zero, obs_res, zero, zero, dev_sd, weights, pos_res, pos_type, clusters, rng, is_constant_null=True))
        all_rows.append(_eval_row(key, "Ridge_R5_context_trained", "pb_resid", obs_res, pk["ridge"], obs_res, pk["ridge"], zero, dev_sd, weights, pos_res, pos_type, clusters, rng))
        all_rows.append(_eval_row(key, "Ridge_ShufTrain_control", "pb_resid", obs_res, pk["shuf_train"], obs_res, pk["shuf_train"], zero, dev_sd, weights, pos_res, pos_type, clusters, rng))

        # HVG50 scaled by natural 1-SD residual amplitude (dev_sd)
        hvg_idx = np.argsort(dev_sd)[::-1][:50]
        hvg_mat = np.zeros_like(obs_res)
        hvg_mat[:, hvg_idx] = rng.choice(np.array([-1.0, 1.0]), size=(n, 50)) * dev_sd[hvg_idx][None, :]
        all_rows.append(_eval_row(key, "HVG50_random_1SD", "pb_resid", obs_res, hvg_mat, obs_res, hvg_mat, zero, dev_sd, weights, pos_res, pos_type, clusters, rng))

        # CellGemma rank-signed scaled by dev_sd
        cg_vec = _cg_signed_unit_residual(c, model_vocab, dev_sd, top_k=50)
        all_rows.append(_eval_row(key, "CellGemma_R5_rank_signed", "pb_resid", obs_res, cg_vec, obs_res, cg_vec, zero, dev_sd, weights, pos_res, pos_type, clusters, rng))

        # All 13 official CellGemma Stage-2 decoders (fast L2 + cosine)
        dec_preds = _run_13_decoders_on_arm(c, decoders, model_vocab)
        arm_dec_rows = []
        for dname in OFFICIAL_13_DECODER_NAMES:
            dr = _eval_row(key, f"CellGemma_dec_{dname}", "pb_resid", obs_res, dec_preds[dname], obs_res, dec_preds[dname], zero, dev_sd, weights, pos_res, pos_type, clusters, rng, include_l1=False, n_shuf=40)
            arm_dec_rows.append(dr)
            decoder_rows.append(dr)
        med_dec = {k: (round(float(np.nanmedian([r[k] for r in arm_dec_rows if r.get(k) is not None])), 5) if any(r.get(k) is not None for r in arm_dec_rows) else None)
                   for k in ("ca_l2_raw", "ca_cosine_raw", "ca_l2_z", "ca_cosine_z", "w_r2_vs_base", "w_cos_model", "recovery_w_r2", "recovery_w_cos")}
        all_rows.append({"cohort": key, "model": "CellGemma_13dec_MEDIAN", "scale": "pb_resid", "n_conditions": n, "pos_control_type": pos_type, **med_dec})
        all_rows.extend(arm_dec_rows)

        if key == "D01":
            all_rows.append(_eval_row(key, "Bio_LODO_3donor_positive_ctrl", "pb_resid", obs_res, d01_bio_pos_res, obs_res, d01_bio_pos_res, zero, dev_sd, weights, pos_res, pos_type, clusters, rng))

        # 2. Zero-shot PIE (native mpc scale, TRUE cohort-mean perturbation centering, ZERO shared -R0 subtraction!)
        pie_file = {"D03": "pie_gse273677_s2.npz", "D01": "pie_gse314342_s2.npz", "D02_Ctrl": "pie_gse327644_s2.npz", "D02_LPS": "pie_gse327644_s2.npz"}[key]
        pz = np.load(REPO / "08_predictions" / "stage_c_s2_frozen" / pie_file, allow_pickle=True)
        p_genes = [str(x).upper() for x in pz["genes"].tolist()]
        pg2i = {gg: i for i, gg in enumerate(p_genes)}
        cg = [str(x).upper() for x in c["genes"]]
        sh_c = [i for i, gg in enumerate(cg) if gg in pg2i]
        sh_p = [pg2i[cg[i]] for i in sh_c]
        pcids = [str(x) for x in pz["condition_ids"].tolist()]
        p_map = {cid: idx for idx, cid in enumerate(pcids)}

        r0_arr_mc = c["r0_pie_mpc"][:, sh_c] if c["r0_pie_mpc"].ndim == 2 else c["r0_pie_mpc"][sh_c]
        r0_eff_mc, _ = effective_clipped_reference(c["ctrl_mc"][:, sh_c], r0_arr_mc)
        if key == "D03":
            obs_mc = c["obs_mc"][:, sh_c]
            p_idxs = [p_map[cid] for cid in c["cids"]]
            pie_dp = pz["delta_p_pred"][p_idxs][:, sh_p].astype(np.float64)
            pie_w = np.abs(obs_mc - r0_eff_mc)
            pie_pos = r0_eff_mc + interpolated_duplicate_prediction(obs_mc - r0_eff_mc, pie_w)
            pie_pos_type = "interpolated_duplicate_alpha"
        elif key == "D01":
            obs_mc_4d_sh = obs_mc_4d_full[:, :, sh_c]
            obs_mc = obs_mc_4d_sh.reshape(240, len(sh_c))
            f60 = [str(x).upper() for x in z1_in["frozen60_genes"].tolist()]
            p_idxs = [p_map[f"D01_GSE314342::{d}_Rest::{tg}::CRISPRi"] for d in ("D1", "D2", "D3", "D4") for tg in f60]
            pie_dp = pz["delta_p_pred"][p_idxs][:, sh_p].astype(np.float64)
            pie_pos = np.zeros_like(obs_mc)
            pie_w = np.zeros_like(obs_mc)
            for di in range(4):
                others = [kk for kk in range(4) if kk != di]
                om = obs_mc_4d_sh[others].mean(axis=0)
                pie_pos[di * 60 : (di + 1) * 60] = om
                pie_w[di * 60 : (di + 1) * 60] = np.abs(om)
            pie_pos_type = "bio_LODO_3donor_mean"
        else:
            st = "Ctrl" if key == "D02_Ctrl" else "LPS"
            obs_mc = c["obs_mc"][:, sh_c]
            tgs = [str(x).upper() for x in z2_in["sealed_test_genes"].tolist()]
            p_idxs = [p_map[f"D02_GSE327644::{st}::{tg}::SLICeVLP"] for tg in tgs]
            pie_dp = pz["delta_p_pred"][p_idxs][:, sh_p].astype(np.float64)
            pie_w = np.abs(obs_mc - r0_eff_mc)
            pie_pos = r0_eff_mc + interpolated_duplicate_prediction(obs_mc - r0_eff_mc, pie_w)
            pie_pos_type = "interpolated_duplicate_alpha"

        # Cohort-mean perturbation centering (Systema): removes ALL shared shift cleanly!
        obs_mc_c = obs_mc - obs_mc.mean(axis=0, keepdims=True)
        pie_dp_c = pie_dp - pie_dp.mean(axis=0, keepdims=True)
        all_rows.append(_eval_row(key, "PIE_native_mpc", "mpc_total_vs_R0", obs_mc_c, pie_dp_c, obs_mc, pie_dp, r0_eff_mc, dev_sd[sh_c], pie_w, pie_pos, pie_pos_type, clusters, rng))
        all_rows.append(_eval_row(key, "R0_mpc_ref_only", "mpc_total_vs_R0", obs_mc_c, np.zeros_like(obs_mc_c), obs_mc, r0_eff_mc, r0_eff_mc, dev_sd[sh_c], pie_w, pie_pos, pie_pos_type, clusters, rng, is_constant_null=True))

        # 3. Zero-shot STATE (ST-SE and ST-HVG) on TRUE NATIVE mpc scale (matching Table S9!)
        if key in ("D03", "D02_Ctrl", "D02_LPS"):
            st_file = "state_gse273677_s2.json" if key == "D03" else "state_gse327644_s2.json"
            sd_obj = json.loads((REPO / "08_predictions" / "stage_c_s2_frozen" / st_file).read_text(encoding="utf-8"))
            g2i_c = {gg: i for i, gg in enumerate(cg)}
            for variant, gkey, dkey in (("STATE_ST_SE", "st_se_genes", "st_se_deltas"), ("STATE_ST_HVG", "st_hvg_genes", "st_hvg_deltas")):
                st_genes = [str(x).upper() for x in sd_obj[gkey]]
                sh_c_st = [g2i_c[gg] for gg in st_genes if gg in g2i_c]
                sh_s_st = [i for i, gg in enumerate(st_genes) if gg in g2i_c]
                st_deltas = sd_obj[dkey]
                sub_rows, st_mat = [], []
                for i, cid in enumerate(c["cids"]):
                    if key == "D03":
                        lib, tg = cid.split("::")[1], cid.split("::")[2].upper()
                        sk = f"EndoC_bH1_{lib}::{tg}"
                    else:
                        st_lbl = "Ctrl" if key == "D02_Ctrl" else "LPS"
                        tg = cid.split("::")[2].upper()
                        sk = f"Macrophage_{st_lbl}::{tg}"
                    if sk in st_deltas:
                        sub_rows.append(i)
                        st_mat.append(np.asarray(st_deltas[sk], dtype=np.float64)[sh_s_st])
                if len(sub_rows) >= 2:
                    st_arr = np.vstack(st_mat)
                    obs_mc_sub = c["obs_mc"][sub_rows][:, sh_c_st]
                    r5_mc_arr = c["r5_mc"][sub_rows][:, sh_c_st] if c["r5_mc"].ndim == 2 else c["r5_mc"][sh_c_st]
                    r0_mc_arr = c["r0_pie_mpc"][sub_rows][:, sh_c_st] if c["r0_pie_mpc"].ndim == 2 else c["r0_pie_mpc"][sh_c_st]
                    r5_mc_sub, _ = effective_clipped_reference(c["ctrl_mc"][sub_rows][:, sh_c_st], r5_mc_arr)
                    r0_mc_sub, _ = effective_clipped_reference(c["ctrl_mc"][sub_rows][:, sh_c_st], r0_mc_arr)
                    # Cohort-mean perturbation centering (Systema): strictly zero shared-shift bias!
                    obs_sub_c = obs_mc_sub - obs_mc_sub.mean(axis=0, keepdims=True)
                    st_sub_c = st_arr - st_arr.mean(axis=0, keepdims=True)
                    w_sub = np.abs(obs_mc_sub - r5_mc_sub)
                    pos_sub = r5_mc_sub + interpolated_duplicate_prediction(obs_mc_sub - r5_mc_sub, w_sub)
                    cl_sub = [clusters[i] for i in sub_rows]
                    all_rows.append(_eval_row(key, f"{variant}_n{len(sub_rows)}", "mpc_2k_HVG_vs_R5", obs_sub_c, st_sub_c, obs_mc_sub, st_arr, r5_mc_sub, dev_sd[sh_c_st], w_sub, pos_sub, "interpolated_duplicate_alpha", cl_sub, rng))
                    if variant == "STATE_ST_SE":
                        # Matched-subset R0_mpc and context R5_mpc baselines + matched-subset Ridge_mpc (from b05_mc!)
                        ridge_mc_sub = c["b05_mc"][sub_rows][:, sh_c_st]
                        ridge_sub_c = ridge_mc_sub - ridge_mc_sub.mean(axis=0, keepdims=True)
                        r0_sub_c = r0_mc_sub - r0_mc_sub.mean(axis=0, keepdims=True)
                        all_rows.append(_eval_row(key, f"R5_mpc_STATE_subset_n{len(sub_rows)}", "mpc_2k_HVG_vs_R5", obs_sub_c, np.zeros_like(obs_sub_c), obs_mc_sub, r5_mc_sub, r5_mc_sub, dev_sd[sh_c_st], w_sub, pos_sub, "interpolated_duplicate_alpha", cl_sub, rng, is_constant_null=True))
                        all_rows.append(_eval_row(key, f"R0_mpc_STATE_subset_n{len(sub_rows)}", "mpc_2k_HVG_vs_R5", obs_sub_c, r0_sub_c, obs_mc_sub, r0_mc_sub, r5_mc_sub, dev_sd[sh_c_st], w_sub, pos_sub, "interpolated_duplicate_alpha", cl_sub, rng))
                        all_rows.append(_eval_row(key, f"Ridge_mpc_STATE_subset_n{len(sub_rows)}", "mpc_2k_HVG_vs_R5", obs_sub_c, ridge_sub_c, obs_mc_sub, ridge_mc_sub, r5_mc_sub, dev_sd[sh_c_st], w_sub, pos_sub, "interpolated_duplicate_alpha", cl_sub, rng))
                        # Also match PIE_mpc over exact same STATE HVG genes & subset!
                        sh_p_st = [pg2i[cg[j]] for j in sh_c_st if cg[j] in pg2i]
                        sh_c_st_p = [j for j in sh_c_st if cg[j] in pg2i]
                        if len(sh_p_st) >= 50:
                            if key == "D03":
                                p_sub_ids = [p_map[c["cids"][i]] for i in sub_rows]
                            else:
                                st_lbl = "Ctrl" if key == "D02_Ctrl" else "LPS"
                                p_sub_ids = [p_map[f"D02_GSE327644::{st_lbl}::{c['cids'][i].split('::')[2].upper()}::SLICeVLP"] for i in sub_rows]
                            pie_sub = pz["delta_p_pred"][p_sub_ids][:, sh_p_st].astype(np.float64)
                            obs_sub_p = c["obs_mc"][sub_rows][:, sh_c_st_p]
                            r5_sp_arr = c["r5_mc"][sub_rows][:, sh_c_st_p] if c["r5_mc"].ndim == 2 else c["r5_mc"][sh_c_st_p]
                            r5_sub_p, _ = effective_clipped_reference(c["ctrl_mc"][sub_rows][:, sh_c_st_p], r5_sp_arr)
                            w_sp = np.abs(obs_sub_p - r5_sub_p)
                            pos_sp = r5_sub_p + interpolated_duplicate_prediction(obs_sub_p - r5_sub_p, w_sp)
                            all_rows.append(_eval_row(key, f"PIE_mpc_STATE_subset_n{len(sub_rows)}", "mpc_2k_HVG_vs_R5", obs_sub_p - obs_sub_p.mean(0, keepdims=True), pie_sub - pie_sub.mean(0, keepdims=True), obs_sub_p, pie_sub, r5_sub_p, dev_sd[sh_c_st_p], w_sp, pos_sp, "interpolated_duplicate_alpha", cl_sub, rng))

        print(f"[S18 v2 DONE] {key}", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "Table_S18_A3_Calibrated_Metrics_and_Systema_Bridge.tsv", sep="\t", index=False)
    payload = {
        "stage": "A3_calibrated_metrics_and_systema_bridge_v2.2_revised",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "post_confirmatory": True,
        "notes": [
            "PIE zero-shot CA uses cohort-mean perturbation centering (zero shared -R0 subtraction).",
            "STATE ST-SE and ST-HVG evaluated on native mpc scale matching Table S9.",
            "HVG50 random coin-flip scaled by 1-SD dev_sd for interpretable wR2.",
        ],
        "decoders_metadata": dec_meta,
        "summary_rows": all_rows,
        "all_13_decoder_rows": decoder_rows,
    }
    (OUT_DIR / "stage_a3_calibrated_bridge_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== TABLE S18 REVISED HEADLINE SUMMARY ===")
    for r in all_rows:
        if r["model"].startswith("CellGemma_dec_"):
            continue
        print(
            f"{r['cohort']:8s} | {r['model']:31s} | r={str(r.get('pearson_r_total_check')):>7s} | "
            f"CA_L2 raw={str(r.get('ca_l2_raw')):>7s}(p={str(r.get('ca_l2_raw_perm_p')):>6s}) z={str(r.get('ca_l2_z')):>7s}(p={str(r.get('ca_l2_z_perm_p')):>6s}) | "
            f"CA_cos z={str(r.get('ca_cosine_z')):>7s} | wR2={str(r.get('w_r2_vs_base')):>7s} | wCos={str(r.get('w_cos_model')):>7s}(base={str(r.get('w_cos_base')):>7s})",
            flush=True,
        )


if __name__ == "__main__":
    main()
