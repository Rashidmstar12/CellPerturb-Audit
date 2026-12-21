"""NB48 — v2.1 Offline Executable Provenance for All-13 Official Google Decoders,
CellGemma-Specific Z-Scored Pure-Rank Null, and Cluster-Bootstrap Pathway Mean CIs.

Replaces hardcoded all-13-decoder summary tables in NB45 with direct, 100% offline CPU
recomputation from the bundled Apache-2.0 Stage-2 ExpressionDecoders in
`05_references/all_13_official_decoders/` (google/cellgemma-e4b@6212145e), adds a
CellGemma-specific 1,000-draw empirical pure-rank null evaluated against
variance-standardized (z-scored) observed residuals, and computes target-cluster
bootstrap 95% confidence intervals for the exploratory 50-pathway Hallmark means in Figure 5A.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch import nn
import safetensors.torch

_THIS_DIR = Path(__file__).resolve().parent
_SRC_ROOT = _THIS_DIR.parent
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from evaluation.evaluate_stage_b3 import (
    _build_expression_detection_strata,
    build_official_decoder_features,
    summarize_decoding_defects_v13,
)
from evaluation.evaluate_stage_c_confirmatory import build_7_features_generic
from evaluation.evaluate_stage_c_portable import resolve_file
from evaluation.stage_c_stats import (
    effective_clipped_reference,
    evaluate_e04a_pure_rank_null,
    paired_cluster_inference_v14,
    pearson_nan,
)
from evaluation.stage_d_part1_integrity_engine_stats import (
    _build_cohort_objects,
    _load_common,
)

OFFICIAL_13_DECODER_NAMES: tuple[str, ...] = (
    "k562", "jurkat", "rpe1", "hepg2", "parse", "tisch",
    "norman", "vcc", "dong", "emeraldbay", "l1000", "sciplex", "tahoe",
)


class ExpressionDecoder(nn.Module):
    """Exact official Google CellGemma Stage-2 ExpressionDecoder architecture (Apache-2.0)."""

    def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))
        self.max_exp_arg = max_exp_arg

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_verified_official_decoders(data_root: Path) -> tuple[dict[str, ExpressionDecoder], dict[str, Any]]:
    """Load and SHA256-verify all 13 bundled Apache-2.0 official Google Stage-2 decoders."""
    dec_root = data_root / "05_references" / "all_13_official_decoders"
    manifest_p = dec_root / "DECODERS_MANIFEST_SHA256.json"
    if not manifest_p.exists():
        raise FileNotFoundError(
            f"Missing bundled decoder manifest: {manifest_p}. "
            "All 13 Apache-2.0 Stage-2 decoders must be present for offline recomputation."
        )
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    decoders: dict[str, ExpressionDecoder] = {}
    verified_count = 0
    for name in OFFICIAL_13_DECODER_NAMES:
        d_dir = dec_root / name
        cfg_p = d_dir / "config.json"
        wt_p = d_dir / "model.safetensors"
        if not cfg_p.exists() or not wt_p.exists():
            raise FileNotFoundError(f"Missing official decoder files for '{name}' in {d_dir}")
        exp_cfg = manifest["decoders"][name]["config.json"]["sha256"]
        exp_wt = manifest["decoders"][name]["model.safetensors"]["sha256"]
        got_cfg = _sha256_file(cfg_p)
        got_wt = _sha256_file(wt_p)
        if got_cfg != exp_cfg:
            raise RuntimeError(f"SHA256 mismatch for {name}/config.json: expected {exp_cfg}, got {got_cfg}")
        if got_wt != exp_wt:
            raise RuntimeError(f"SHA256 mismatch for {name}/model.safetensors: expected {exp_wt}, got {got_wt}")
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
        dec.load_state_dict(safetensors.torch.load_file(str(wt_p)))
        dec.eval()
        decoders[name] = dec
        verified_count += 1
    meta = {
        "source_repo": manifest["source_repo"],
        "pinned_revision": manifest["pinned_revision"],
        "license": manifest["license"],
        "n_decoders_verified": verified_count,
        "manifest_path": "05_references/all_13_official_decoders/DECODERS_MANIFEST_SHA256.json",
    }
    return decoders, meta


def compute_all_13_decoders_offline(
    data_root: Path,
    cohorts: dict[str, Any] | None = None,
    model_vocab: set[str] | None = None,
) -> dict[str, Any]:
    """Recompute all 13 official Google Stage-2 decoders on frozen R5 outputs completely offline."""
    torch.set_num_threads(1)
    if cohorts is None or model_vocab is None:
        common = _load_common(data_root)
        cohorts = _build_cohort_objects(data_root, common)
        model_vocab = common["model_vocab"]

    decoders, dec_meta = load_verified_official_decoders(data_root)
    summary_table: dict[str, dict[str, float]] = {}
    detailed_inference: dict[str, Any] = {}

    for key in ("D03", "D01", "D02_Pooled"):
        c = cohorts[key]
        genes = c["genes"]
        g2i = {g: i for i, g in enumerate(genes)}
        obs_pb = c["obs_pb"]
        ctrl_pb = c["ctrl_pb"]
        r5_pb = c["r5_pb"]
        r5_eff_pb = c["r5_eff_pb"]
        clusters = c["clusters"]
        n, G = obs_pb.shape

        p_r5, tr_r5, _ = summarize_decoding_defects_v13(c["cg_r5"], genes, model_vocab)

        # Reference-only B03_R5 per-condition Pearson r
        r5_per_cond = [pearson_nan(obs_pb[i], r5_eff_pb[i]) for i in range(n)]
        r5_mean = round(float(np.nanmean(r5_per_cond)), 5)

        # Precompute official truncation-aware features ONCE per cohort and batch across all conditions
        bases = np.maximum(0.0, ctrl_pb + r5_pb)
        feat_chunks: list[np.ndarray] = []
        cval_chunks: list[np.ndarray] = []
        row_slices: list[tuple[int, int, list[int]]] = []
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

        # Pre-center observed rows for fast vectorized Pearson r
        obs_c = obs_pb - obs_pb.mean(axis=1, keepdims=True)
        obs_norm = np.sqrt(np.sum(obs_c * obs_c, axis=1))

        cohort_row: dict[str, float] = {"B03_R5_reference_only_r": r5_mean}
        cohort_detail: dict[str, Any] = {
            "n_conditions": int(n),
            "n_clusters": int(len(set(clusters))),
            "B03_R5_reference_only_r": r5_mean,
            "decoders": {},
        }

        base_delta = bases - ctrl_pb
        for dname in OFFICIAL_13_DECODER_NAMES:
            dec = decoders[dname]
            pred_mat = base_delta.copy()
            if all_ft is not None and all_ct is not None:
                with torch.no_grad():
                    all_out = dec(all_ft, all_ct).numpy().flatten()
                for i, (s0, s1, idxs) in enumerate(row_slices):
                    if idxs:
                        pred_mat[i, idxs] += all_out[s0:s1]
            pc = pred_mat - pred_mat.mean(axis=1, keepdims=True)
            pnorm = np.sqrt(np.sum(pc * pc, axis=1))
            denom = obs_norm * pnorm
            dec_per_cond = [
                float(np.dot(obs_c[i], pc[i]) / denom[i]) if denom[i] > 1e-12 else float("nan")
                for i in range(n)
            ]
            dec_mean = round(float(np.nanmean(dec_per_cond)), 5)
            cohort_row[dname] = dec_mean
            paired = paired_cluster_inference_v14(
                dec_per_cond, r5_per_cond, cluster_ids=clusters, n_resamples=5000, seed=20261203
            )
            cohort_detail["decoders"][dname] = {
                "mean_pearson_r": dec_mean,
                "diff_vs_R5_r": round(dec_mean - r5_mean, 5),
                "paired_cluster_diff_vs_R5": paired["mean_diff"],
                "paired_cluster_ci95": [paired["ci95_low"], paired["ci95_high"]],
                "paired_cluster_perm_p": paired["mc_perm_p_two_sided"],
            }

        best_name = max(OFFICIAL_13_DECODER_NAMES, key=lambda k: cohort_row[k])
        cohort_detail["best_decoder"] = best_name
        cohort_detail["best_decoder_r"] = cohort_row[best_name]
        cohort_detail["n_decoders_exceeding_R5"] = int(sum(1 for k in OFFICIAL_13_DECODER_NAMES if cohort_row[k] > r5_mean))
        summary_table[key] = cohort_row
        detailed_inference[key] = cohort_detail

    return {
        "provenance": dec_meta,
        "summary_table": summary_table,
        "detailed_inference": detailed_inference,
    }


def _fast_sp50_per_cond(obs_res: np.ndarray, pred_res: np.ndarray, k: int = 50) -> list[float]:
    sps: list[float] = []
    for i in range(obs_res.shape[0]):
        oi = obs_res[i]
        pi = pred_res[i]
        o_idx = np.argpartition(np.abs(oi), -k)[-k:]
        o_set = {(int(j), 1 if oi[j] >= 0 else -1) for j in o_idx if oi[j] != 0.0}
        p_idx = np.argpartition(np.abs(pi), -k)[-k:]
        hits = sum(1 for j in p_idx if (int(j), 1 if pi[j] >= 0 else -1) in o_set)
        sps.append(hits / float(k))
    return sps


def compute_zscore_cellgemma_pure_rank_null(
    cohorts: dict[str, Any],
    model_vocab: set[str],
    n_null_draws: int = 1000,
) -> dict[str, Any]:
    """Compute CellGemma-specific empirical pure-rank null on gene-variance-standardized (z-scored)
    observed residuals, clarifying methodological asymmetry vs Ridge (which is refit on z-scored residuals).
    """
    out: dict[str, Any] = {}

    def _eval_slice(
        X_dev: np.ndarray,
        dev_delta: np.ndarray,
        dev_ctrl: np.ndarray,
        r5_raw: np.ndarray,
        X_tst: np.ndarray,
        obs_delta: np.ndarray,
        tst_ctrl: np.ndarray,
        cg_recs: list[dict[str, Any]],
        genes: list[str],
        clusters: list[str],
    ) -> tuple[dict[str, Any], dict[str, list[float]]]:
        dev_r5_eff, _ = effective_clipped_reference(dev_ctrl, r5_raw)
        tst_r5_eff, _ = effective_clipped_reference(tst_ctrl, r5_raw)
        dev_res_clip = dev_delta - dev_r5_eff
        obs_res_clip = obs_delta - tst_r5_eff

        dev_sd = dev_res_clip.std(axis=0)
        sd_floor = np.maximum(dev_sd, 1e-4)
        active_mask = dev_sd > 1e-4
        dev_res_z = np.where(active_mask[None, :], dev_res_clip / sd_floor[None, :], 0.0)
        obs_res_z = np.where(active_mask[None, :], obs_res_clip / sd_floor[None, :], 0.0)

        # Ridge refit directly on z-scored residuals
        pred_ridge_z = Ridge(alpha=1.0).fit(X_dev, dev_res_z).predict(X_tst)
        sp_ridge_z = _fast_sp50_per_cond(obs_res_z, pred_ridge_z)

        # Row-shuffled Ridge control (50 draws -> per-condition average for paired comparison)
        rng = np.random.default_rng(20261210)
        shuf_mat = np.zeros((50, len(X_tst)), dtype=np.float64)
        for di in range(50):
            perm = rng.permutation(len(X_tst))
            shuf_mat[di] = _fast_sp50_per_cond(obs_res_z, pred_ridge_z[perm])
        sp_ridge_shuf_z = shuf_mat.mean(axis=0).tolist()

        # CellGemma existing signed rankings evaluated against z-scored observed residuals + 1,000-draw pure-rank null
        p_cg, _, _ = summarize_decoding_defects_v13(cg_recs, genes, model_vocab)
        cg_lists = [p.ordered_signed for p in p_cg]
        e4_cg_z = evaluate_e04a_pure_rank_null(
            obs_res_z, genes, cg_lists, ks=(50,), n_null_draws=n_null_draws, seed=20261203
        )
        sp_cg_z = [float(v) for v in e4_cg_z["by_K"]["50"]["per_cond_sp"]]
        sp_cg_null_z = [float(v) for v in e4_cg_z["by_K"]["50"]["per_cond_pure_null_sp"]]

        pair_cg_vs_null = paired_cluster_inference_v14(sp_cg_z, sp_cg_null_z, cluster_ids=clusters, n_resamples=5000, seed=20261203)
        pair_ridge_vs_shuf = paired_cluster_inference_v14(sp_ridge_z, sp_ridge_shuf_z, cluster_ids=clusters, n_resamples=5000, seed=20261203)
        pair_cg_vs_ridge = paired_cluster_inference_v14(sp_cg_z, sp_ridge_z, cluster_ids=clusters, n_resamples=5000, seed=20261203)

        rec = {
            "n_conditions": int(len(X_tst)),
            "n_clusters": int(len(set(clusters))),
            "n_genes_total": int(len(genes)),
            "n_genes_active_sd_gt_1e4": int(active_mask.sum()),
            "CellGemma_R5_zscored_obs_SP50": round(float(np.mean(sp_cg_z)), 5),
            "CellGemma_zscored_PureNull1000_SP50": round(float(np.mean(sp_cg_null_z)), 5),
            "CellGemma_vs_OwnPureNull_zscored": {
                "mean_diff": pair_cg_vs_null["mean_diff"],
                "ci95": [pair_cg_vs_null["ci95_low"], pair_cg_vs_null["ci95_high"]],
                "mc_perm_p_two_sided": pair_cg_vs_null["mc_perm_p_two_sided"],
            },
            "Ridge_ZScored_Fit_SP50": round(float(np.mean(sp_ridge_z)), 5),
            "Ridge_ZScored_RowShuffled50_SP50": round(float(np.mean(sp_ridge_shuf_z)), 5),
            "Ridge_vs_RowShuffled_zscored": {
                "mean_diff": pair_ridge_vs_shuf["mean_diff"],
                "ci95": [pair_ridge_vs_shuf["ci95_low"], pair_ridge_vs_shuf["ci95_high"]],
                "mc_perm_p_two_sided": pair_ridge_vs_shuf["mc_perm_p_two_sided"],
            },
            "CellGemma_vs_Ridge_zscored": {
                "mean_diff": pair_cg_vs_ridge["mean_diff"],
                "ci95": [pair_cg_vs_ridge["ci95_low"], pair_cg_vs_ridge["ci95_high"]],
                "mc_perm_p_two_sided": pair_cg_vs_ridge["mc_perm_p_two_sided"],
            },
        }
        raw_vecs = {
            "sp_cg_z": sp_cg_z,
            "sp_cg_null_z": sp_cg_null_z,
            "sp_ridge_z": sp_ridge_z,
            "sp_ridge_shuf_z": sp_ridge_shuf_z,
            "clusters": list(clusters),
        }
        return rec, raw_vecs

    # D03
    d03_in = cohorts["D03"]["d_in"]
    g03 = cohorts["D03"]["genes"]
    g2i03 = {g: i for i, g in enumerate(g03)}
    dev_cids03 = [str(c) for c in d03_in["dev_cids"].tolist()]
    dev_libs03 = [c.split("::")[1] for c in dev_cids03]
    dev_tgs03 = [c.split("::")[2].upper() for c in dev_cids03]
    dev_ctrl03_pb = np.vstack([d03_in[f"ctrl_pb19_{lb}"].astype(np.float64) for lb in dev_libs03])
    ext03 = [d03_in[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]
    X03_dev = build_7_features_generic(dev_tgs03, dev_libs03, ["GWAS", "RQC"], dev_ctrl03_pb, ext03, g2i03)
    X03_tst = build_7_features_generic(cohorts["D03"]["tgs"], cohorts["D03"]["libs"], ["GWAS", "RQC"], cohorts["D03"]["ctrl_pb"], ext03, g2i03)
    out["D03"], _ = _eval_slice(
        X03_dev, d03_in["dev_delta_pb19"].astype(np.float64), dev_ctrl03_pb, d03_in["ref_R5_pb"].astype(np.float64),
        X03_tst, cohorts["D03"]["obs_pb"], cohorts["D03"]["ctrl_pb"], cohorts["D03"]["cg_r5"], g03, cohorts["D03"]["clusters"],
    )

    # D01 4-donor LODO + pooled target-clustered (60 clusters across 240 pairs)
    d01_in, d01_gt = cohorts["D01"]["d_in"], cohorts["D01"]["d_gt"]
    g01 = cohorts["D01"]["genes"]
    g2i01 = {g: i for i, g in enumerate(g01)}
    dev01_g = [str(g) for g in d01_in["dev_genes"].tolist()]
    f60 = [str(g) for g in d01_in["frozen60_genes"].tolist()]
    ext01 = [d01_in[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]
    d01_donors: dict[str, Any] = {}
    d01_vecs_all: dict[str, list[Any]] = {"sp_cg_z": [], "sp_cg_null_z": [], "sp_ridge_z": [], "sp_ridge_shuf_z": [], "clusters": []}
    for di, d in enumerate(("D1", "D2", "D3", "D4")):
        train_ds = [td for td in ("D1", "D2", "D3", "D4") if td != d]
        tr_c = np.tile(np.mean([d01_in[f"ctrl_pb_{td}"].astype(np.float64) for td in train_ds], axis=0), (len(dev01_g), 1))
        tst_c = np.tile(d01_in[f"ctrl_pb_{d}"].astype(np.float64), (len(f60), 1))
        X_dev = build_7_features_generic(dev01_g, ["Rest"] * len(dev01_g), ["Rest"], tr_c, ext01, g2i01)
        X_tst = build_7_features_generic(f60, ["Rest"] * len(f60), ["Rest"], tst_c, ext01, g2i01)
        cg_sub = cohorts["D01"]["cg_r5"][di * 60 : (di + 1) * 60]
        cl_sub = cohorts["D01"]["clusters"][di * 60 : (di + 1) * 60]
        rec_d, vec_d = _eval_slice(
            X_dev, d01_in[f"dev3_pb_holdout_{d}"].astype(np.float64), tr_c, d01_in[f"ref_LODO_{d}_R5_pb"].astype(np.float64),
            X_tst, d01_gt[f"obs_delta_pb_{d}"].astype(np.float64), tst_c, cg_sub, g01, cl_sub,
        )
        d01_donors[d] = rec_d
        for k_v in d01_vecs_all:
            d01_vecs_all[k_v].extend(vec_d[k_v])

    p_d01_cg_null = paired_cluster_inference_v14(d01_vecs_all["sp_cg_z"], d01_vecs_all["sp_cg_null_z"], cluster_ids=d01_vecs_all["clusters"], n_resamples=5000, seed=20261203)
    p_d01_r_shuf = paired_cluster_inference_v14(d01_vecs_all["sp_ridge_z"], d01_vecs_all["sp_ridge_shuf_z"], cluster_ids=d01_vecs_all["clusters"], n_resamples=5000, seed=20261203)
    p_d01_cg_r = paired_cluster_inference_v14(d01_vecs_all["sp_cg_z"], d01_vecs_all["sp_ridge_z"], cluster_ids=d01_vecs_all["clusters"], n_resamples=5000, seed=20261203)
    out["D01_4donor_pooled"] = {
        "n_conditions": 240,
        "n_clusters": 60,
        "CellGemma_R5_zscored_obs_SP50": round(float(np.mean(d01_vecs_all["sp_cg_z"])), 5),
        "CellGemma_zscored_PureNull1000_SP50": round(float(np.mean(d01_vecs_all["sp_cg_null_z"])), 5),
        "CellGemma_vs_OwnPureNull_zscored": {
            "mean_diff": p_d01_cg_null["mean_diff"],
            "ci95": [p_d01_cg_null["ci95_low"], p_d01_cg_null["ci95_high"]],
            "mc_perm_p_two_sided": p_d01_cg_null["mc_perm_p_two_sided"],
        },
        "Ridge_ZScored_Fit_SP50": round(float(np.mean(d01_vecs_all["sp_ridge_z"])), 5),
        "Ridge_ZScored_RowShuffled50_SP50": round(float(np.mean(d01_vecs_all["sp_ridge_shuf_z"])), 5),
        "Ridge_vs_RowShuffled_zscored": {
            "mean_diff": p_d01_r_shuf["mean_diff"],
            "ci95": [p_d01_r_shuf["ci95_low"], p_d01_r_shuf["ci95_high"]],
            "mc_perm_p_two_sided": p_d01_r_shuf["mc_perm_p_two_sided"],
        },
        "CellGemma_vs_Ridge_zscored": {
            "mean_diff": p_d01_cg_r["mean_diff"],
            "ci95": [p_d01_cg_r["ci95_low"], p_d01_cg_r["ci95_high"]],
            "mc_perm_p_two_sided": p_d01_cg_r["mc_perm_p_two_sided"],
        },
        "per_donor": d01_donors,
    }

    # D02 Ctrl, LPS, and Pooled (167 clusters across 334 pairs)
    d02_in = cohorts["D02_Pooled"]["d_in"]
    g02 = cohorts["D02_Pooled"]["genes"]
    g2i02 = {g: i for i, g in enumerate(g02)}
    dev02_g = [str(g) for g in d02_in["dev_genes"].tolist()]
    ext02 = [d02_in[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]
    d02_vecs_all: dict[str, list[Any]] = {"sp_cg_z": [], "sp_cg_null_z": [], "sp_ridge_z": [], "sp_ridge_shuf_z": [], "clusters": []}
    for st in ("Ctrl", "LPS"):
        c = cohorts[f"D02_{st}"]
        dev_c = np.tile(d02_in[f"ctrl_pb_{st}"].astype(np.float64), (len(dev02_g), 1))
        X_dev = build_7_features_generic(dev02_g, [st] * len(dev02_g), [st], dev_c, ext02, g2i02)
        X_tst = build_7_features_generic(c["tgs"], [st] * len(c["tgs"]), [st], c["ctrl_pb"], ext02, g2i02)
        rec_s, vec_s = _eval_slice(
            X_dev, d02_in[f"dev_delta_pb_{st}"].astype(np.float64), dev_c, d02_in[f"ref_{st}_R5_pb"].astype(np.float64),
            X_tst, c["obs_pb"], c["ctrl_pb"], c["cg_r5"], g02, c["clusters"],
        )
        out[f"D02_{st}"] = rec_s
        for k_v in d02_vecs_all:
            d02_vecs_all[k_v].extend(vec_s[k_v])

    p_d02_cg_null = paired_cluster_inference_v14(d02_vecs_all["sp_cg_z"], d02_vecs_all["sp_cg_null_z"], cluster_ids=d02_vecs_all["clusters"], n_resamples=5000, seed=20261203)
    p_d02_r_shuf = paired_cluster_inference_v14(d02_vecs_all["sp_ridge_z"], d02_vecs_all["sp_ridge_shuf_z"], cluster_ids=d02_vecs_all["clusters"], n_resamples=5000, seed=20261203)
    p_d02_cg_r = paired_cluster_inference_v14(d02_vecs_all["sp_cg_z"], d02_vecs_all["sp_ridge_z"], cluster_ids=d02_vecs_all["clusters"], n_resamples=5000, seed=20261203)
    out["D02_Pooled"] = {
        "n_conditions": 334,
        "n_clusters": 167,
        "CellGemma_R5_zscored_obs_SP50": round(float(np.mean(d02_vecs_all["sp_cg_z"])), 5),
        "CellGemma_zscored_PureNull1000_SP50": round(float(np.mean(d02_vecs_all["sp_cg_null_z"])), 5),
        "CellGemma_vs_OwnPureNull_zscored": {
            "mean_diff": p_d02_cg_null["mean_diff"],
            "ci95": [p_d02_cg_null["ci95_low"], p_d02_cg_null["ci95_high"]],
            "mc_perm_p_two_sided": p_d02_cg_null["mc_perm_p_two_sided"],
        },
        "Ridge_ZScored_Fit_SP50": round(float(np.mean(d02_vecs_all["sp_ridge_z"])), 5),
        "Ridge_ZScored_RowShuffled50_SP50": round(float(np.mean(d02_vecs_all["sp_ridge_shuf_z"])), 5),
        "Ridge_vs_RowShuffled_zscored": {
            "mean_diff": p_d02_r_shuf["mean_diff"],
            "ci95": [p_d02_r_shuf["ci95_low"], p_d02_r_shuf["ci95_high"]],
            "mc_perm_p_two_sided": p_d02_r_shuf["mc_perm_p_two_sided"],
        },
        "CellGemma_vs_Ridge_zscored": {
            "mean_diff": p_d02_cg_r["mean_diff"],
            "ci95": [p_d02_cg_r["ci95_low"], p_d02_cg_r["ci95_high"]],
            "mc_perm_p_two_sided": p_d02_cg_r["mc_perm_p_two_sided"],
        },
    }
    return out


def _vectorized_pathway_cluster_boot_ci(
    obs_delta: np.ndarray,
    pred_delta: np.ndarray,
    genes: list[str],
    cluster_ids: list[str],
    block_ids: list[str],
    hallmark_sets: dict[str, list[str]],
    ctrl_mean: np.ndarray,
    detect_frac: np.ndarray,
    min_genes: int = 15,
    n_boot: int = 1000,
    n_rand_sets: int = 100,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Compute exact 50-pathway mean, across-pathway SD/SEM, and target-cluster bootstrap 95% CI
    for both the 50 MSigDB Hallmark pathways and their abundance/detection-matched random gene-set controls.
    """
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    uniq_clusters = list(dict.fromkeys(cluster_ids))
    uniq_blocks = list(dict.fromkeys(block_ids))
    C = len(uniq_clusters)
    M = len(uniq_blocks)
    pair_to_idx = {(c, b): i for i, (c, b) in enumerate(zip(cluster_ids, block_ids))}
    grid_idx = np.zeros((C, M), dtype=int)
    for ci, c in enumerate(uniq_clusters):
        for bi, b in enumerate(uniq_blocks):
            grid_idx[ci, bi] = pair_to_idx[(c, b)]

    pw_names: list[str] = []
    pw_idx_list: list[np.ndarray] = []
    for pname, glist in hallmark_sets.items():
        idxs = np.array([g2i[g.upper()] for g in glist if g.upper() in g2i], dtype=int)
        if len(idxs) >= min_genes:
            pw_names.append(pname)
            pw_idx_list.append(idxs)
    P = len(pw_names)

    # Precompute (n_cond, P) pathway matrices
    O_pw = np.column_stack([obs_delta[:, idxs].mean(axis=1) for idxs in pw_idx_list])
    Pr_pw = np.column_stack([pred_delta[:, idxs].mean(axis=1) for idxs in pw_idx_list])

    def _col_pearson(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        Ac = A - A.mean(axis=0, keepdims=True)
        Bc = B - B.mean(axis=0, keepdims=True)
        num = np.sum(Ac * Bc, axis=0)
        den = np.sqrt(np.sum(Ac * Ac, axis=0) * np.sum(Bc * Bc, axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(den > 1e-12, num / den, np.nan)
        return r

    r_obs = _col_pearson(O_pw, Pr_pw)
    r_valid = r_obs[np.isfinite(r_obs)]

    # Target-cluster bootstrap (B=1,000) of the 50-pathway mean correlation
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b_i in range(n_boot):
        s_cl = rng.integers(0, C, size=C)
        bi = grid_idx[s_cl].ravel()
        br = _col_pearson(O_pw[bi], Pr_pw[bi])
        boot_means[b_i] = float(np.nanmean(br))
    cl_lo, cl_hi = np.percentile(boot_means, [2.5, 97.5])

    # Matched-random control: 100 abundance/detection-matched random gene sets per pathway
    strata = _build_expression_detection_strata(ctrl_mean, detect_frac, n_bins=5)
    stratum_pools = {int(s): np.where(strata == s)[0] for s in np.unique(strata)}
    # Draw 10 matched-random realizations per pathway for fast cluster-bootstrap CI of random mean,
    # and exact 100-draw point estimate matching NB41!
    rand_point_means = np.empty(P, dtype=np.float64)
    # Use 20 matched-random draws per pathway in cluster bootstrap (1,000 total random sets per cohort!)
    O_rand_list: list[np.ndarray] = []
    Pr_rand_list: list[np.ndarray] = []
    for pi, idxs in enumerate(pw_idx_list):
        pw_strata = strata[idxs]
        uniq_s, cnts_s = np.unique(pw_strata, return_counts=True)
        rrs = []
        for ri in range(n_rand_sets):
            picked = [
                rng.choice(stratum_pools[int(sv)], size=int(cnt), replace=len(stratum_pools[int(sv)]) < int(cnt))
                for sv, cnt in zip(uniq_s, cnts_s)
            ]
            ridx = np.concatenate(picked)
            ov = obs_delta[:, ridx].mean(axis=1)
            pv = pred_delta[:, ridx].mean(axis=1)
            rr = pearson_nan(ov, pv)
            if np.isfinite(rr):
                rrs.append(rr)
            if ri < 10:
                O_rand_list.append(ov)
                Pr_rand_list.append(pv)
        rand_point_means[pi] = float(np.mean(rrs)) if rrs else float("nan")

    O_rm = np.column_stack(O_rand_list)
    Pr_rm = np.column_stack(Pr_rand_list)
    boot_rand_means = np.empty(n_boot, dtype=np.float64)
    rng_r = np.random.default_rng(seed + 100)
    for b_i in range(n_boot):
        s_cl = rng_r.integers(0, C, size=C)
        bi = grid_idx[s_cl].ravel()
        br = _col_pearson(O_rm[bi], Pr_rm[bi])
        boot_rand_means[b_i] = float(np.nanmean(br))
    rcl_lo, rcl_hi = np.percentile(boot_rand_means, [2.5, 97.5])

    return {
        "n_pathways": int(len(r_valid)),
        "n_target_clusters_C": int(C),
        "hallmark": {
            "mean_r": round(float(np.mean(r_valid)), 4),
            "sd_across_pathways": round(float(np.std(r_valid, ddof=1)), 4),
            "sem_across_pathways": round(float(np.std(r_valid, ddof=1) / np.sqrt(len(r_valid))), 4),
            "cluster_boot_ci95": [round(float(cl_lo), 4), round(float(cl_hi), 4)],
        },
        "matched_random": {
            "mean_r": round(float(np.nanmean(rand_point_means)), 4),
            "sd_across_pathways": round(float(np.nanstd(rand_point_means, ddof=1)), 4),
            "sem_across_pathways": round(float(np.nanstd(rand_point_means, ddof=1) / np.sqrt(np.sum(np.isfinite(rand_point_means)))), 4),
            "cluster_boot_ci95": [round(float(rcl_lo), 4), round(float(rcl_hi), 4)],
        },
    }


def compute_pathway_50_uncertainty(
    data_root: Path,
    cohorts: dict[str, Any],
    model_vocab: set[str],
) -> dict[str, Any]:
    """Compute target-cluster bootstrap 95% CIs for all 6 bars per cohort in Figure 5A."""
    hm_path = resolve_file(data_root, "09_analysis/nb07c_dual_scale/msigdb_hallmark_versioned.json", "msigdb_hallmark_versioned.json")
    hallmark_sets = json.loads(hm_path.read_text(encoding="utf-8"))["pathways"]
    d03_in = cohorts["D03"]["d_in"]
    d01_in = cohorts["D01"]["d_in"]
    d02_in = cohorts["D02_Pooled"]["d_in"]

    out: dict[str, Any] = {}
    specs = [
        ("D03", cohorts["D03"], cohorts["D03"]["clusters"], ["single"] * len(cohorts["D03"]["clusters"]),
         0.5 * (d03_in["ctrl_det36_GWAS"].astype(np.float64) + d03_in["ctrl_det36_RQC"].astype(np.float64))),
        ("D01", cohorts["D01"], cohorts["D01"]["clusters"], cohorts["D01"]["donors"],
         np.mean([d01_in[f"ctrl_det_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)),
        ("D02_Pooled", cohorts["D02_Pooled"], cohorts["D02_Pooled"]["clusters"], cohorts["D02_Pooled"]["states"],
         0.5 * (d02_in["ctrl_det_Ctrl"].astype(np.float64) + d02_in["ctrl_det_LPS"].astype(np.float64))),
    ]
    decoders, _ = load_verified_official_decoders(data_root)
    k562_dec = decoders["k562"]

    for ckey, c, cl_ids, blk_ids, det_v in specs:
        genes = c["genes"]
        g2i = {g: i for i, g in enumerate(genes)}
        mean_ctrl_pb = np.mean(c["ctrl_pb"], axis=0)
        p_r5, tr_r5, _ = summarize_decoding_defects_v13(c["cg_r5"], genes, model_vocab)
        bases = np.maximum(0.0, c["ctrl_pb"] + c["r5_pb"])
        d_cg_off = bases - c["ctrl_pb"]
        f_ch, c_ch, sls = [], [], []
        off0 = 0
        for i, (parsed, is_trunc) in enumerate(zip(p_r5, tr_r5)):
            up_v = [g for g in parsed.pred_up if g in g2i]
            dn_v = [g for g in parsed.pred_down if g in g2i]
            f_np, c_np, idxs = build_official_decoder_features(up_v, dn_v, bases[i], g2i, is_truncated=bool(is_trunc), apply_truncation_floor=True)
            if idxs:
                f_ch.append(f_np); c_ch.append(c_np); sls.append((off0, off0 + len(idxs), idxs)); off0 += len(idxs)
            else:
                sls.append((off0, off0, []))
        if f_ch:
            with torch.no_grad():
                out_k = k562_dec(torch.from_numpy(np.vstack(f_ch)), torch.from_numpy(np.concatenate(c_ch))).numpy().flatten()
            for i, (s0, s1, idxs) in enumerate(sls):
                if idxs:
                    d_cg_off[i, idxs] += out_k[s0:s1]
        b5_pb = _vectorized_pathway_cluster_boot_ci(c["obs_pb"], c["b05_pb"], genes, cl_ids, blk_ids, hallmark_sets, mean_ctrl_pb, det_v, seed=20261211)
        cg_pb = _vectorized_pathway_cluster_boot_ci(c["obs_pb"], d_cg_off, genes, cl_ids, blk_ids, hallmark_sets, mean_ctrl_pb, det_v, seed=20261212)

        z = np.load(c["pie_path"], allow_pickle=True)
        p_genes = [str(g).upper() for g in z["genes"].tolist()]
        p_map = {g: i for i, g in enumerate(p_genes)}
        sh = [(i, p_map[g.upper()], g.upper()) for i, g in enumerate(genes) if g.upper() in p_map]
        ci_arr = np.array([x[0] for x in sh], dtype=int)
        pi_arr = np.array([x[1] for x in sh], dtype=int)
        sh_names = [x[2] for x in sh]
        cid_to_row = {str(x): i for i, x in enumerate(z["condition_ids"].tolist())}
        rows = np.array([cid_to_row[cid] for cid in c["cids"]], dtype=int)
        dp_raw = z["delta_p_pred"][rows][:, pi_arr].astype(np.float64)
        ctrl_mc = c["ctrl_mc"][:, ci_arr]
        obs_mc = c["obs_mc"][:, ci_arr]
        dp_clip = np.maximum(ctrl_mc + dp_raw, 0.0) - ctrl_mc
        mean_ctrl_mc = np.mean(ctrl_mc, axis=0)
        det_sh = det_v[ci_arr]

        pie_mc = _vectorized_pathway_cluster_boot_ci(obs_mc, dp_clip, sh_names, cl_ids, blk_ids, hallmark_sets, mean_ctrl_mc, det_sh, seed=20261213)
        b5_mc = _vectorized_pathway_cluster_boot_ci(obs_mc, c["b05_mc"][:, ci_arr], sh_names, cl_ids, blk_ids, hallmark_sets, mean_ctrl_mc, det_sh, seed=20261214)

        out[ckey] = {
            "B05_Ridge_R5_pb": b5_pb,
            "B05_Ridge_R5_mpc": b5_mc,
            "CellGemma_R5_official_pb": cg_pb,
            "PIE_delta_p_clipped_mpc": pie_mc,
        }
    return out


def run_nb48_offline_audit(data_root: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    common = _load_common(data_root)
    cohorts = _build_cohort_objects(data_root, common)
    model_vocab = common["model_vocab"]

    dec_res = compute_all_13_decoders_offline(data_root, cohorts=cohorts, model_vocab=model_vocab)
    print("[NB48-A] Offline all-13 Google Stage-2 decoders verified & recomputed:", flush=True)
    for ck, d_info in dec_res["detailed_inference"].items():
        b = d_info["best_decoder"]
        bd = d_info["decoders"][b]
        print(
            f"  {ck:11s}: R5={d_info['B03_R5_reference_only_r']:.5f} | best={b} ({bd['mean_pearson_r']:.5f}, "
            f"diff={bd['diff_vs_R5_r']:+.5f}, cluster_p={bd['paired_cluster_perm_p']:.5f}) | "
            f"exceed_R5={d_info['n_decoders_exceeding_R5']}/13",
            flush=True,
        )

    znull_res = compute_zscore_cellgemma_pure_rank_null(cohorts, model_vocab, n_null_draws=1000)
    print("[NB48-B] CellGemma-specific z-scored empirical pure-rank null (1,000 draws):", flush=True)
    for ck in ("D03", "D01_4donor_pooled", "D02_Ctrl", "D02_LPS", "D02_Pooled"):
        v = znull_res[ck]
        print(
            f"  {ck:18s}: CG_z={v['CellGemma_R5_zscored_obs_SP50']*100:.3f}% vs OwnNull={v['CellGemma_zscored_PureNull1000_SP50']*100:.3f}% "
            f"(p={v['CellGemma_vs_OwnPureNull_zscored']['mc_perm_p_two_sided']:.4f}) | "
            f"Ridge_z={v['Ridge_ZScored_Fit_SP50']*100:.3f}% vs Shuf={v['Ridge_ZScored_RowShuffled50_SP50']*100:.3f}% "
            f"(p={v['Ridge_vs_RowShuffled_zscored']['mc_perm_p_two_sided']:.4f})",
            flush=True,
        )

    pw_ci = compute_pathway_50_uncertainty(data_root, cohorts, model_vocab)
    print("[NB48-C] 50-pathway target-cluster bootstrap 95% CIs (Figure 5A):", flush=True)
    for ck, pv in pw_ci.items():
        h_pie = pv["PIE_delta_p_clipped_mpc"]["hallmark"]
        h_r5 = pv["B05_Ridge_R5_pb"]["hallmark"]
        h_cg = pv["CellGemma_R5_official_pb"]["hallmark"]
        print(
            f"  {ck:11s}: PIE={h_pie['mean_r']:+.4f} {h_pie['cluster_boot_ci95']} | "
            f"Ridge_pb={h_r5['mean_r']:+.4f} {h_r5['cluster_boot_ci95']} | "
            f"CG_pb={h_cg['mean_r']:+.4f} {h_cg['cluster_boot_ci95']}",
            flush=True,
        )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "notebook": "NB48_v21_offline_13decoders_zscorenull_and_pwci",
        "offline_13_official_decoders": dec_res,
        "zscore_cellgemma_pure_rank_null": znull_res,
        "pathway_50_cluster_bootstrap_ci95": pw_ci,
    }
    out_p = out_dir / "nb48_v21_offline_13decoders_zscorenull_and_pwci.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[NB48] Saved offline executable audit -> {out_p}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline CPU recomputation of all 13 official Google decoders, z-scored CellGemma null, and Figure 5A cluster CIs.")
    ap.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    out_dir = args.out_dir or (args.data_root / "09_analysis" / "stage_d_v1_6_corrections")
    run_nb48_offline_audit(args.data_root, out_dir)


if __name__ == "__main__":
    main()
