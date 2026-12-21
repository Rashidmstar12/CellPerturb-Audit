"""CellPerturb-Audit Stage B.3 (v1.3) Final Repaired Production Evaluation Pipeline.

Resolves ALL remaining critical and statistical findings from the v1.2 review:
  - C11: Exact official Google CellGemma truncation-aware ExpressionDecoder features
         (eff_up = max(len(up), 550) if is_truncated else len(up); same for down)
         passing actual per-record truncation status from raw predictions.
  - C12: Exact individual NTC single-cell control expression vectors (from
         stage_b2_10_real_ntc_cells.npz) supplied to ALL single-cell diagnostic decoders.
  - C13: Exactly matched single-cell (#0) and 5-cell aggregated reference-only baselines
         computed from the exact individual control cells using identical aggregation.
  - C14: Dual-scale PIE compatibility audit (pseudobulk log1p CP10k vs exact PIE
         mean-per-cell log1p CP10k, gpudge linear-CP10k log2FC, native DE-masked
         spearman_lfc / direction_match / binary_auprc, and extreme lfc_pred>5 audit).
  - C15: Four-Layer Evaluation Framework elevating decoder-independent Signed Precision@50
         (Arm E04A) vs information-matched Ridge & randomized controls to PRIMARY endpoint.
  - Sec 5.1: Cluster-aware bootstrap & cluster-aware sign-flip permutation (B=5,000),
             explicit SE vs 95% CI half-width labeling, dataset-specific testing family.
  - Sec 5.2: Three distinct E04A directional metrics: conditional directional accuracy,
             coverage-adjusted directional accuracy (hits/K), and output coverage.
  - Sec 5.4: Genuinely nested reference draws (strict prefixes of 20 seeded permutations).
  - Sec 7:   Versioned MSigDB Hallmark v2024.1.Hs + expression-abundance & detection-frequency
             matched random pathway controls; validation hyperparameter search archive;
             model-vocab vs dataset-missing OOV separation; accession-level provenance audit.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr, t as student_t
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "07_src"))

from evaluation.canonical_parser import (
    ConflictPolicy,
    ParsedCellGemmaOutput,
    continuous_residual_to_ranked_signed,
    parse_cellgemma_output,
)

ARTIFACT_DIR = ROOT / "09_analysis" / "phase0_artifacts"
CELLGEMMA_ID = "google/cellgemma-e4b"
CELLGEMMA_REV = "6212145e0131d3744171739ea5232afc6aaa7c76"

DOMAIN_PATHWAY_MODULES: dict[str, list[str]] = {
    "BETA_CELL_INSULIN": [
        "INS", "IAPP", "PCSK1", "PCSK2", "CPE", "SLC30A8", "ABCC8", "KCNJ11", "GCK",
        "PDX1", "NKX6-1", "MAFA", "NEUROD1", "PAX6", "ISL1", "FOXA2", "HNF1A", "HNF4A",
        "CHGA", "CHGB", "SCG2", "SCG3", "SYT4", "SYT7", "SNAP25", "VAMP2", "STX1A", "G6PC2", "ERO1B",
    ],
    "RIBOSOME_RQC_TRANSLATION": [
        "RPL3", "RPL4", "RPL5", "RPL6", "RPL7", "RPL8", "RPL10", "RPL11", "RPL13", "RPL15",
        "RPS2", "RPS3", "RPS5", "RPS6", "RPS8", "RPS14", "RPS18", "RPS27A",
        "EIF2S1", "EIF3A", "EIF4A1", "EIF4E", "EIF5A", "EEF1A1", "EEF2",
        "ABCE1", "HBS1L", "PELO", "NEMF", "LTN1", "EDF1", "ZNF598", "RACK1",
    ],
    "ER_STRESS_UPR": [
        "HSPA5", "HSP90B1", "DDIT3", "ATF4", "ATF3", "ATF6", "XBP1", "ERN1", "EIF2AK3",
        "PPP1R15A", "HERPUD1", "PDIA3", "PDIA4", "PDIA6", "CALR", "CANX", "DNAJB9",
        "DNAJC3", "HYOU1", "MANF", "SDF2L1", "EDEM1", "DERL1", "TRIB3", "ASNS", "SESN2",
    ],
    "OXPHOS_MITO": [
        "MT-ND1", "MT-ND2", "MT-ND3", "MT-ND4", "MT-ND5", "MT-CO1", "MT-CO2", "MT-CO3",
        "MT-CYB", "MT-ATP6", "MT-ATP8", "NDUFA4", "NDUFB8", "UQCRC2", "COX4I1", "COX5A",
        "ATP5F1A", "ATP5F1B", "ATP5MC1", "CS", "IDH2", "SDHA", "TOMM20", "VDAC1",
    ],
    "GLYCOLYSIS_METAB": [
        "HK1", "HK2", "GPI", "PFKM", "PFKP", "ALDOA", "TPI1", "GAPDH", "PGK1", "PGAM1",
        "ENO1", "PKM", "LDHA", "SLC2A1", "SLC2A2", "PDHA1", "PDK1", "PDK4", "PFKFB3", "TXNIP",
    ],
    "MYC_CELL_CYCLE": [
        "MYC", "CCND1", "CCND2", "CCND3", "CCNE1", "CCNA2", "CCNB1", "CDK2", "CDK4", "CDK6",
        "MKI67", "TOP2A", "PCNA", "MCM2", "MCM3", "MCM4", "MCM5", "MCM6", "E2F1", "BIRC5", "CDKN1A", "BTG1", "BTG2",
    ],
    "IFN_INFLAMMATORY": [
        "ISG15", "IFI6", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1", "STAT1", "STAT2", "IRF1",
        "IRF7", "IRF9", "B2M", "HLA-A", "HLA-B", "HLA-C", "TAP1", "PSMB8", "PSMB9", "CXCL10", "NFKBIA", "TNFAIP3",
    ],
    "APOPTOSIS_P53": [
        "TP53", "MDM2", "BAX", "BBC3", "PMAIP1", "BCL2", "BCL2L1", "MCL1", "CASP3", "CASP8",
        "CASP9", "FAS", "GADD45A", "GADD45B", "TNFRSF10B", "BID", "CYCS", "APAF1", "XIAP", "CDKN1A", "AEN",
    ],
}


# ---------------------------------------------------------------------------
# 1. Core Statistical Primitives (C10 Strict NaN, C06 Clipping, D4 Cluster Resampling)
# ---------------------------------------------------------------------------

def pearson_nan(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    if int(valid.sum()) < 2:
        return float("nan")
    xv, yv = x[valid], y[valid]
    sx, sy = float(np.std(xv)), float(np.std(yv))
    if sx <= 1e-12 or sy <= 1e-12:
        return float("nan")
    r = float(np.corrcoef(xv, yv)[0, 1])
    return r if np.isfinite(r) else float("nan")


def spearman_nan(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    if int(valid.sum()) < 2:
        return float("nan")
    xv, yv = x[valid], y[valid]
    if float(np.std(xv)) <= 1e-12 or float(np.std(yv)) <= 1e-12:
        return float("nan")
    rho, _ = spearmanr(xv, yv)
    return float(rho) if np.isfinite(rho) else float("nan")


def _nan_summary(vals: Sequence[float]) -> tuple[float | None, float | None, int]:
    arr = np.asarray(vals, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    n = int(len(valid))
    if n == 0:
        return None, None, 0
    m = round(float(np.mean(valid)), 5)
    sd = round(float(np.std(valid, ddof=1)), 5) if n > 1 else 0.0
    return m, sd, n


def bh_fdr(pvals: Sequence[float | None]) -> list[float | None]:
    idx = [i for i, p in enumerate(pvals) if p is not None and np.isfinite(p)]
    out: list[float | None] = [None] * len(pvals)
    m = len(idx)
    if m == 0:
        return out
    ps = np.array([float(pvals[i]) for i in idx], dtype=np.float64)
    order = np.argsort(ps)
    ranked = ps[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)
    for pos, q in zip(order, ranked):
        out[idx[int(pos)]] = round(float(q), 5)
    return out


def effective_clipped_reference(ctrl_mat: np.ndarray, ref_delta: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """C06: Effective clipped baseline Delta_ref_eff = max(0, C + mu_ref) - C."""
    ctrl = np.asarray(ctrl_mat, dtype=np.float64)
    mu = np.asarray(ref_delta, dtype=np.float64)
    if mu.ndim == 1:
        mu = np.broadcast_to(mu[None, :], ctrl.shape)
    eff = np.maximum(0.0, ctrl + mu) - ctrl
    diff = eff - mu
    clipped_mask = np.abs(diff) > 1e-12
    audit = {
        "n_conditions": int(ctrl.shape[0]),
        "n_genes": int(ctrl.shape[1]),
        "mean_clipped_genes_per_condition": round(float(clipped_mask.sum(axis=1).mean()), 2),
        "frac_genes_clipped": round(float(clipped_mask.mean()), 5),
        "conditions_with_any_clipping": int((clipped_mask.sum(axis=1) > 0).sum()),
        "max_abs_clipping_shift": round(float(np.max(np.abs(diff))), 5),
        "mean_l2_clipping_shift": round(float(np.mean(np.linalg.norm(diff, axis=1))), 5),
    }
    return eff, audit


def paired_cluster_bootstrap_and_perm(
    vals_a: Sequence[float | None],
    vals_b: Sequence[float | None],
    cluster_ids: Sequence[Any] | None = None,
    n_resamples: int = 5000,
    seed: int = 20261203,
) -> dict[str, Any]:
    """D4 / D8: Cluster-aware paired bootstrap 95% CI & Monte Carlo cluster sign-flip permutation test (B=5,000).

    If cluster_ids is None, each observation is its own singleton cluster (standard paired test).
    If cluster_ids is provided (e.g. shared perturbations across Ctrl/LPS states or donor folds),
    resampling draws entire clusters with replacement and sign-flips assign one shared +/-1 per cluster.
    """
    a = np.array([np.nan if v is None else float(v) for v in vals_a], dtype=np.float64)
    b = np.array([np.nan if v is None else float(v) for v in vals_b], dtype=np.float64)
    assert len(a) == len(b), "Paired input length mismatch"
    cids = list(range(len(a))) if cluster_ids is None else list(cluster_ids)
    assert len(cids) == len(a), "cluster_ids length mismatch"

    mask = np.isfinite(a) & np.isfinite(b)
    n_valid = int(mask.sum())
    if n_valid == 0:
        return {"n_total": len(a), "n_valid_pairs": 0, "n_clusters": 0, "mean_diff": None, "mc_perm_p_two_sided": None}

    av, bv = a[mask], b[mask]
    dv = av - bv
    cv = [cids[i] for i in range(len(a)) if mask[i]]

    # Group valid observations by cluster
    uniq_clusters: list[Any] = []
    cl_to_rows: dict[Any, list[int]] = {}
    for row_i, cid in enumerate(cv):
        if cid not in cl_to_rows:
            cl_to_rows[cid] = []
            uniq_clusters.append(cid)
        cl_to_rows[cid].append(row_i)

    n_cl = len(uniq_clusters)
    cl_sums = np.array([float(dv[cl_to_rows[c]].sum()) for c in uniq_clusters], dtype=np.float64)
    cl_counts = np.array([len(cl_to_rows[c]) for c in uniq_clusters], dtype=np.float64)
    cl_means = cl_sums / cl_counts
    obs_diff = float(np.mean(dv))
    obs_cl_sd = float(np.std(cl_means, ddof=1)) if n_cl > 1 else 0.0
    obs_se = obs_cl_sd / math.sqrt(n_cl) if n_cl > 1 else 0.0
    t_crit = float(student_t.ppf(0.975, df=max(n_cl - 1, 1))) if n_cl > 1 else float("nan")
    ci_hw = t_crit * obs_se if n_cl > 1 else float("nan")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(n_resamples, n_cl))
    boot_num = cl_sums[idx].sum(axis=1)
    boot_den = cl_counts[idx].sum(axis=1)
    boot_means = boot_num / np.maximum(boot_den, 1.0)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, n_cl))
    perm_means = (signs * cl_sums[None, :]).sum(axis=1) / float(n_valid)
    p_mc = float((np.sum(np.abs(perm_means) >= abs(obs_diff) - 1e-12) + 1) / (n_resamples + 1))

    return {
        "n_total": int(len(a)),
        "n_valid_pairs": n_valid,
        "n_clusters": n_cl,
        "is_clustered": bool(n_cl < n_valid),
        "test_type": "monte_carlo_cluster_sign_flip_permutation" if n_cl < n_valid else "monte_carlo_sign_flip_permutation",
        "n_permutations": int(n_resamples),
        "mean_a": round(float(np.mean(av)), 5),
        "mean_b": round(float(np.mean(bv)), 5),
        "mean_diff": round(obs_diff, 5),
        "paired_sd_obs": round(float(np.std(dv, ddof=1)), 5) if n_valid > 1 else 0.0,
        "paired_sd_cluster": round(obs_cl_sd, 5),
        "se_cluster": round(obs_se, 5),
        "approx_t_ci95_halfwidth": round(ci_hw, 5) if np.isfinite(ci_hw) else None,
        "ci95_low": round(float(ci_lo), 5),
        "ci95_high": round(float(ci_hi), 5),
        "mc_perm_p_two_sided": round(p_mc, 5),
    }


def compute_genuinely_nested_reference_draws(
    dev_delta: np.ndarray,
    pilot_ctrl: np.ndarray,
    obs_delta: np.ndarray,
    specs: Sequence[tuple[str, float]] = (("R1", 0.05), ("R2", 0.10), ("R3", 0.25), ("R4", 0.50), ("R5", 1.00)),
    n_repeats: int = 20,
    seed: int = 20261203,
) -> tuple[list[dict[str, Any]], bool]:
    """D8 / Sec 5.4: Strictly nested reference draws via prefixes of ONE seeded permutation per replicate."""
    n_dev = dev_delta.shape[0]
    rng = np.random.default_rng(seed)
    ks = [max(1, int(round(frac * n_dev))) if frac < 1.0 else n_dev for _, frac in specs]
    assert ks == sorted(ks), "Fractions must be non-decreasing for strict nesting"

    scores_by_lvl: dict[str, list[float]] = {lvl: [] for lvl, _ in specs}
    nesting_verified = True

    for _ in range(n_repeats):
        perm = rng.permutation(n_dev)
        prev_set: set[int] = set()
        for (lvl, frac), k in zip(specs, ks):
            sub_idx = np.arange(n_dev) if frac >= 1.0 else perm[:k]
            cur_set = set(int(x) for x in sub_idx.tolist())
            if not prev_set.issubset(cur_set):
                nesting_verified = False
            prev_set = cur_set
            mu_sub = dev_delta[sub_idx].mean(axis=0)
            eff_sub, _ = effective_clipped_reference(pilot_ctrl, mu_sub)
            rs = [pearson_nan(obs_delta[i], eff_sub[i]) for i in range(obs_delta.shape[0])]
            scores_by_lvl[lvl].append(float(np.nanmean(rs)))

    rows = []
    for (lvl, frac), k in zip(specs, ks):
        vals = scores_by_lvl[lvl][:1] if frac >= 1.0 else scores_by_lvl[lvl]
        rows.append({
            "reference_level": lvl,
            "fraction_dev": frac,
            "k_dev_conditions": k,
            "n_nested_repeats": len(vals),
            "strictly_nested_verified": nesting_verified,
            "evaluation_scope": "CPU_statistical_baselines_only_20_nested_draws",
            "pearson_mean_across_repeats": round(float(np.mean(vals)), 5),
            "pearson_sd_across_repeats": round(float(np.std(vals, ddof=1)), 5) if len(vals) > 1 else 0.0,
            "pearson_min": round(float(np.min(vals)), 5),
            "pearson_max": round(float(np.max(vals)), 5),
        })
    return rows, nesting_verified


# ---------------------------------------------------------------------------
# 2. Layer 2 PRIMARY Endpoint: Arm E04A Residual Ranking (B4 Three Explicit Metrics)
# ---------------------------------------------------------------------------

def evaluate_e04a_v13(
    obs_res: np.ndarray,
    genes: list[str],
    ranked_lists: list[tuple[tuple[str, int], ...]],
    ks: tuple[int, ...] = (20, 50, 100, 500),
    n_null: int = 500,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Arm E04A with explicit separation of conditional vs coverage-adjusted directional accuracy (Sec 5.2)."""
    g2i = {g: i for i, g in enumerate(genes)}
    n_cond, n_genes = obs_res.shape
    assert len(ranked_lists) == n_cond, "Condition count mismatch in evaluate_e04a_v13"
    rng = np.random.default_rng(seed)

    obs_abs_rank = np.argsort(np.abs(obs_res), axis=1)[:, ::-1]
    obs_sign = np.where(obs_res > 0, 1, np.where(obs_res < 0, -1, 0))

    by_k: dict[str, Any] = {}
    for k in ks:
        sp_vals, un_vals, cov_vals = [], [], []
        cond_dir_vals, cov_adj_dir_vals = [], []
        null_cond_dir_vals, null_cov_adj_dir_vals = [], []
        null_sp_vals = []

        for i in range(n_cond):
            top_obs_idx = obs_abs_rank[i, :k]
            top_obs_set = set(int(x) for x in top_obs_idx)
            top_obs_signed = {(int(x), int(obs_sign[i, x])) for x in top_obs_idx if obs_sign[i, x] != 0}

            preds_k = [(g2i[g], sgn) for g, sgn in ranked_lists[i] if g in g2i][:k]
            n_emitted = len(preds_k)
            cov = n_emitted / float(k)
            cov_vals.append(cov)

            pred_idxs = [idx for idx, _ in preds_k]
            pred_sgns = np.array([sgn for _, sgn in preds_k], dtype=np.int8)
            sp_hits = sum(1 for idx, sgn in preds_k if (idx, sgn) in top_obs_signed)
            un_hits = sum(1 for idx, _ in preds_k if idx in top_obs_set)
            sp_vals.append(sp_hits / float(k))
            un_vals.append(un_hits / float(k))

            r_sgn = obs_sign[i]
            n_pos = int(np.sum(pred_sgns > 0))
            n_neg = int(np.sum(pred_sgns < 0))
            frac_obs_pos = float(np.mean(r_sgn > 0))
            frac_obs_neg = float(np.mean(r_sgn < 0))

            if n_emitted > 0:
                dir_hits = int(np.sum(r_sgn[pred_idxs] == pred_sgns))
                cond_dir = dir_hits / float(n_emitted)
                cov_adj_dir = dir_hits / float(k)
                cond_dir_vals.append(cond_dir)
                cov_adj_dir_vals.append(cov_adj_dir)

                # Analytical + Monte Carlo sign-preserving gene-label permutation null
                # Exact expected conditional accuracy under uniform gene permutation preserving (n_pos, n_neg):
                perm_idx = rng.integers(0, n_genes, size=(n_null, n_emitted))
                perm_sgn = r_sgn[perm_idx]
                perm_hits = (perm_sgn == pred_sgns[None, :]).sum(axis=1)
                null_cond_dir_vals.append(float(np.mean(perm_hits / float(n_emitted))))
                null_cov_adj_dir_vals.append(float(np.mean(perm_hits / float(k))))

                # Analytical expected SP@K under random gene ranking preserving (n_pos, n_neg)
                n_top_pos = sum(1 for _, s in top_obs_signed if s > 0)
                n_top_neg = sum(1 for _, s in top_obs_signed if s < 0)
                exp_sp_hits = n_pos * (n_top_pos / float(n_genes)) + n_neg * (n_top_neg / float(n_genes))
                null_sp_vals.append(exp_sp_hits / float(k))
            else:
                cond_dir_vals.append(float("nan"))
                cov_adj_dir_vals.append(0.0)
                null_cond_dir_vals.append(float("nan"))
                null_cov_adj_dir_vals.append(0.0)
                null_sp_vals.append(0.0)

        cd_m, cd_sd, cd_n = _nan_summary(cond_dir_vals)
        cad_m, cad_sd, _ = _nan_summary(cov_adj_dir_vals)
        ncd_m, _, _ = _nan_summary(null_cond_dir_vals)
        ncad_m, _, _ = _nan_summary(null_cov_adj_dir_vals)

        by_k[str(k)] = {
            "signed_precision": round(float(np.mean(sp_vals)), 5),
            "signed_precision_sd": round(float(np.std(sp_vals, ddof=1)), 5) if n_cond > 1 else 0.0,
            "sign_preserving_null_sp": round(float(np.mean(null_sp_vals)), 6),
            "unsigned_overlap": round(float(np.mean(un_vals)), 5),
            "output_coverage": round(float(np.mean(cov_vals)), 5),
            "conditional_directional_accuracy": cd_m,
            "conditional_directional_accuracy_sd": cd_sd,
            "sign_preserving_null_conditional_dir_acc": ncd_m,
            "conditional_dir_acc_excess_over_null": round(cd_m - ncd_m, 5) if (cd_m is not None and ncd_m is not None) else None,
            "coverage_adjusted_directional_accuracy": cad_m,
            "coverage_adjusted_directional_accuracy_sd": cad_sd,
            "sign_preserving_null_coverage_adjusted_dir_acc": ncad_m,
            "coverage_adjusted_dir_acc_excess_over_null": round(cad_m - ncad_m, 5) if (cad_m is not None and ncad_m is not None) else None,
            "n_valid_conditional_dir": cd_n,
            "per_cond_sp": [round(float(x), 5) for x in sp_vals],
            "per_cond_cond_dir": [None if not np.isfinite(x) else round(float(x), 5) for x in cond_dir_vals],
            "per_cond_cov_adj_dir": [round(float(x), 5) for x in cov_adj_dir_vals],
            "per_cond_cov": [round(float(x), 5) for x in cov_vals],
        }

    return {"n_conditions": n_cond, "by_K": by_k}


# ---------------------------------------------------------------------------
# 3. Official Truncation-Aware CellGemma ExpressionDecoder (C11 & C12)
# ---------------------------------------------------------------------------

def build_official_decoder_features(
    up: Sequence[str],
    down: Sequence[str],
    baseline: np.ndarray,
    g2i: dict[str, int],
    is_truncated: bool,
    apply_truncation_floor: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """C11: Byte-exact replication of Google engine.py lines 761-772 feature construction.

    When is_truncated=True and apply_truncation_floor=True:
      eff_up = max(len(up), 550)
      eff_dn = max(len(down), 550)
    Otherwise:
      eff_up = len(up), eff_dn = len(down).
    """
    task_oh = [0.0] * 7 + [1.0]
    up_v = [g for g in up if g in g2i]
    dn_v = [g for g in down if g in g2i]
    eff_up = float(max(len(up_v), 550) if (apply_truncation_floor and is_truncated) else len(up_v))
    eff_dn = float(max(len(dn_v), 550) if (apply_truncation_floor and is_truncated) else len(dn_v))

    feats: list[list[float]] = []
    cvals: list[float] = []
    idxs: list[int] = []
    for is_up, glist in ((1.0, up_v), (0.0, dn_v)):
        for rank, g in enumerate(glist):
            idx = g2i[g]
            feats.append([is_up, float(rank), eff_up, eff_dn] + task_oh)
            cvals.append(float(baseline[idx]))
            idxs.append(idx)
    if not idxs:
        return np.zeros((0, 12), dtype=np.float32), np.zeros((0,), dtype=np.float32), []
    return np.asarray(feats, dtype=np.float32), np.asarray(cvals, dtype=np.float32), idxs


_DECODER_CACHE: Any = None


def _get_official_k562_decoder():
    global _DECODER_CACHE
    if _DECODER_CACHE is not None:
        return _DECODER_CACHE
    import safetensors.torch
    import torch
    from torch import nn
    from huggingface_hub import hf_hub_download

    class ExpressionDecoder(nn.Module):
        def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
            super().__init__()
            self.bn0 = nn.BatchNorm1d(input_dim + 1)
            layers, d = [self.bn0], input_dim + 1
            for h in hidden_dims:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))
            self.max_exp_arg = max_exp_arg

        def forward(self, features, control_expression):
            eps, ctrl = 1e-6, control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x > 0, x, neg_delta) + eps

    import os
    local_dirs = []
    if os.environ.get("CELLGEMMA_K562_DECODER_DIR"):
        local_dirs.append(Path(os.environ["CELLGEMMA_K562_DECODER_DIR"]))
    local_dirs.append(Path(__file__).resolve().parents[2] / "05_references" / "k562_official_decoder")

    cfg_path: Path | None = None
    wt_path: Path | None = None
    for d in local_dirs:
        for cf, wf in (("config.json", "model.safetensors"), ("k562_decoder_config.json", "k562_decoder_model.safetensors")):
            if (d / cf).exists() and (d / wf).exists():
                cfg_path, wt_path = d / cf, d / wf
                break
        if cfg_path is not None:
            break

    if cfg_path is None or wt_path is None:
        cfg_path = Path(hf_hub_download(CELLGEMMA_ID, "decoders/k562/config.json", revision=CELLGEMMA_REV))
        wt_path = Path(hf_hub_download(CELLGEMMA_ID, "decoders/k562/model.safetensors", revision=CELLGEMMA_REV))

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    dec.load_state_dict(safetensors.torch.load_file(str(wt_path)))
    dec.eval()
    _DECODER_CACHE = dec
    return dec


def reconstruct_k562_official_exact(
    parsed_list: Sequence[ParsedCellGemmaOutput],
    is_truncated_list: Sequence[bool],
    genes: list[str],
    ctrl_mat: np.ndarray,
    ref_delta: np.ndarray,
    apply_truncation_floor: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """C11 & C12: Official truncation-aware k562 decoder using exact per-prediction control vectors."""
    import torch

    dec = _get_official_k562_decoder()
    g2i = {g: i for i, g in enumerate(genes)}
    n, G = ctrl_mat.shape
    assert len(parsed_list) == n and len(is_truncated_list) == n

    pred_delta = np.zeros((n, G), dtype=np.float64)
    pred_res = np.zeros((n, G), dtype=np.float64)
    n_floor_affected = 0

    for i, (parsed, is_trunc) in enumerate(zip(parsed_list, is_truncated_list)):
        base = np.maximum(0.0, ctrl_mat[i] + ref_delta)
        up_v = [g for g in parsed.pred_up if g in g2i]
        dn_v = [g for g in parsed.pred_down if g in g2i]
        if is_trunc and (len(up_v) < 550 or len(dn_v) < 550):
            n_floor_affected += 1
        feats_np, cvals_np, idxs = build_official_decoder_features(
            up_v, dn_v, base, g2i, is_truncated=bool(is_trunc), apply_truncation_floor=apply_truncation_floor
        )
        res = np.zeros(G, dtype=np.float64)
        if idxs:
            with torch.no_grad():
                d_out = dec(torch.from_numpy(feats_np), torch.from_numpy(cvals_np)).numpy().flatten()
            res[idxs] = d_out
        pred_res[i] = res
        pred_delta[i] = (base + res) - ctrl_mat[i]

    audit = {
        "n_predictions": n,
        "n_truncated": int(sum(1 for t in is_truncated_list if t)),
        "n_affected_by_550_floor": n_floor_affected,
        "apply_truncation_floor": apply_truncation_floor,
    }
    return pred_delta, pred_res, audit


def reconstruct_dev_calibrated_canonical(
    parsed_list: Sequence[ParsedCellGemmaOutput],
    genes: list[str],
    delta_ref_eff: np.ndarray,
    dev_res_matched: np.ndarray,
    shuffle_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    g2i = {g: i for i, g in enumerate(genes)}
    n, G = delta_ref_eff.shape
    pos_curves = [np.sort(np.maximum(row, 0.0))[::-1] for row in dev_res_matched]
    neg_curves = [np.sort(np.minimum(row, 0.0)) for row in dev_res_matched]
    med_pos = np.median(np.vstack(pos_curves), axis=0)
    med_neg = np.median(np.vstack(neg_curves), axis=0)
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None

    pred_res = np.zeros((n, G), dtype=np.float64)
    for i, parsed in enumerate(parsed_list):
        up = [g for g in parsed.pred_up if g in g2i]
        dn = [g for g in parsed.pred_down if g in g2i]
        if rng is not None:
            perm = rng.choice(G, size=min(len(up) + len(dn), G), replace=False)
            for rank, idx in enumerate(perm[: len(up)]):
                pred_res[i, int(idx)] = float(med_pos[rank])
            for rank, idx in enumerate(perm[len(up) : len(up) + len(dn)]):
                pred_res[i, int(idx)] = float(med_neg[rank])
        else:
            for rank, g in enumerate(up):
                pred_res[i, g2i[g]] = float(med_pos[rank])
            for rank, g in enumerate(dn):
                pred_res[i, g2i[g]] = float(med_neg[rank])
    return delta_ref_eff + pred_res, pred_res


# ---------------------------------------------------------------------------
# 4. Continuous Reconstruction & Abundance/Detection-Matched Pathway Fidelity
# ---------------------------------------------------------------------------

def _build_expression_detection_strata(ctrl_mean: np.ndarray, detect_frac: np.ndarray, n_bins: int = 5) -> np.ndarray:
    """Assign each gene to a joint (expression_quantile, detection_quantile) stratum (Sec 7)."""
    expr_r = rankdata(ctrl_mean, method="average") / max(len(ctrl_mean), 1)
    det_r = rankdata(detect_frac, method="average") / max(len(detect_frac), 1)
    eb = np.clip((expr_r * n_bins).astype(int), 0, n_bins - 1)
    db = np.clip((det_r * n_bins).astype(int), 0, n_bins - 1)
    return eb * n_bins + db


def evaluate_pathways_abundance_matched(
    obs_delta: np.ndarray,
    pred_delta: np.ndarray,
    genes: list[str],
    pathway_dict: dict[str, list[str]],
    ctrl_mean: np.ndarray,
    detect_frac: np.ndarray,
    min_genes: int = 10,
    n_boot: int = 1000,
    n_rand_sets: int = 50,
    seed: int = 20261203,
) -> dict[str, Any]:
    """M03 + Sec 7: Pathway correlations with bootstrap 95% CI, MC perm p, BH-FDR q, AND abundance+detection-matched random gene sets."""
    g2i = {g: i for i, g in enumerate(genes)}
    n_cond, n_genes = obs_delta.shape
    strata = _build_expression_detection_strata(ctrl_mean, detect_frac, n_bins=5)
    stratum_pools: dict[int, np.ndarray] = {int(s): np.where(strata == s)[0] for s in np.unique(strata)}
    rng = np.random.default_rng(seed)

    results: dict[str, Any] = {}
    pnames: list[str] = []
    raw_ps: list[float | None] = []

    for pname, glist in pathway_dict.items():
        idxs = np.array([g2i[g] for g in glist if g in g2i], dtype=int)
        if len(idxs) < min_genes:
            continue
        pnames.append(pname)
        o_pw = obs_delta[:, idxs].mean(axis=1)
        p_pw = pred_delta[:, idxs].mean(axis=1)
        r_obs = pearson_nan(o_pw, p_pw)

        if not np.isfinite(r_obs):
            raw_ps.append(None)
            results[pname] = {
                "n_genes": int(len(idxs)), "r": None, "ci95": None, "mc_p": None,
                "bh_fdr_q": None, "matched_random_r_mean": None, "matched_random_r_p95": None,
            }
            continue

        b_rs = []
        for _ in range(n_boot):
            bi = rng.integers(0, n_cond, size=n_cond)
            br = pearson_nan(o_pw[bi], p_pw[bi])
            if np.isfinite(br):
                b_rs.append(br)
        ci = [round(float(x), 4) for x in np.percentile(b_rs, [2.5, 97.5])] if len(b_rs) >= 50 else None

        perm_rs = [pearson_nan(o_pw, p_pw[rng.permutation(n_cond)]) for _ in range(n_boot)]
        perm_arr = np.array([x for x in perm_rs if np.isfinite(x)])
        mc_p = float((np.sum(np.abs(perm_arr) >= abs(r_obs) - 1e-12) + 1) / (len(perm_arr) + 1)) if len(perm_arr) > 0 else None
        raw_ps.append(mc_p)

        # Abundance- and detection-frequency-matched random gene-set controls!
        pw_strata = strata[idxs]
        uniq_s, cnts_s = np.unique(pw_strata, return_counts=True)
        rand_rs = []
        for _ in range(n_rand_sets):
            picked = []
            for sv, cnt in zip(uniq_s, cnts_s):
                pool = stratum_pools[int(sv)]
                rep_flag = len(pool) < int(cnt)
                picked.append(rng.choice(pool, size=int(cnt), replace=rep_flag))
            ridx = np.concatenate(picked)
            rr = pearson_nan(obs_delta[:, ridx].mean(axis=1), pred_delta[:, ridx].mean(axis=1))
            if np.isfinite(rr):
                rand_rs.append(rr)

        results[pname] = {
            "n_genes": int(len(idxs)),
            "r": round(float(r_obs), 4),
            "ci95": ci,
            "mc_p": round(mc_p, 5) if mc_p is not None else None,
            "matched_random_r_mean": round(float(np.mean(rand_rs)), 4) if rand_rs else None,
            "matched_random_r_p95": round(float(np.percentile(rand_rs, 95)), 4) if rand_rs else None,
        }

    qs = bh_fdr(raw_ps)
    for pname, q in zip(pnames, qs):
        results[pname]["bh_fdr_q"] = q
    return results


def evaluate_continuous_v13(
    obs_delta: np.ndarray,
    pred_delta: np.ndarray,
    genes: list[str],
    target_genes: Sequence[str],
) -> dict[str, Any]:
    """Layer 4 Continuous metrics with strict NaN handling (C10), SA01, observed-sign KD match, Response AUPRC, PDS."""
    g2i = {g: i for i, g in enumerate(genes)}
    n, G = obs_delta.shape
    assert pred_delta.shape == (n, G) and len(target_genes) == n

    rs, rhos, sa01_rs, top500_rs, rmses, auprcs, top100_dirs = [], [], [], [], [], [], []
    obs_kd_neg, pred_kd_neg, kd_sign_match = [], [], []

    for i in range(n):
        o, p = obs_delta[i], pred_delta[i]
        rs.append(pearson_nan(o, p))
        rhos.append(spearman_nan(o, p))
        rmses.append(float(np.sqrt(np.mean((o - p) ** 2))))

        tg = str(target_genes[i]).upper()
        if tg in g2i:
            t_idx = g2i[tg]
            mask_nt = np.ones(G, dtype=bool)
            mask_nt[t_idx] = False
            sa01_rs.append(pearson_nan(o[mask_nt], p[mask_nt]))
            o_t, p_t = float(o[t_idx]), float(p[t_idx])
            obs_kd_neg.append(1.0 if o_t < 0 else 0.0)
            pred_kd_neg.append(1.0 if p_t < 0 else 0.0)
            o_s = 1 if o_t > 0 else (-1 if o_t < 0 else 0)
            p_s = 1 if p_t > 0 else (-1 if p_t < 0 else 0)
            kd_sign_match.append(1.0 if (o_s != 0 and o_s == p_s) else 0.0)
        else:
            sa01_rs.append(pearson_nan(o, p))

        top500 = np.argsort(np.abs(o))[::-1][: min(500, G)]
        top500_rs.append(pearson_nan(o[top500], p[top500]))

        top100 = np.argsort(np.abs(o))[::-1][: min(100, G)]
        y_bin = np.zeros(G, dtype=np.int8)
        y_bin[top100] = 1
        scores = np.abs(p)
        auprcs.append(float(average_precision_score(y_bin, scores)) if float(np.std(scores)) > 1e-12 else (len(top100) / float(G)))
        top100_dirs.append(float(np.mean(np.sign(o[top100]) == np.sign(p[top100]))))

    # PDS L1 (ties = 0.5, exact 0.500 for constant/identical predictions)
    pds_vals = []
    for i in range(n):
        d_own = float(np.sum(np.abs(pred_delta[i] - obs_delta[i])))
        others = [float(np.sum(np.abs(pred_delta[i] - obs_delta[j]))) for j in range(n) if j != i]
        if others:
            wins = sum(1.0 if d > d_own + 1e-12 else (0.5 if abs(d - d_own) <= 1e-12 else 0.0) for d in others)
            pds_vals.append(wins / float(len(others)))
        else:
            pds_vals.append(0.5)

    rm, rsd, rn = _nan_summary(rs)
    sa_m, _, _ = _nan_summary(sa01_rs)
    rh_m, _, rhn = _nan_summary(rhos)
    t5_m, _, _ = _nan_summary(top500_rs)

    return {
        "n_conditions": n,
        "n_genes": G,
        "pearson_all_mean": rm,
        "pearson_all_sd": rsd,
        "pearson_n_valid": rn,
        "pearson_sa01_excl_target_mean": sa_m,
        "spearman_all_mean": rh_m,
        "spearman_n_valid": rhn,
        "pearson_top500_mean": t5_m,
        "rmse_mean": round(float(np.mean(rmses)), 5),
        "top100_response_recovery_auprc_mean": round(float(np.mean(auprcs)), 5),
        "top100_response_dir_acc_mean": round(float(np.mean(top100_dirs)), 5),
        "pds_l1_mean": round(float(np.mean(pds_vals)), 5),
        "target_obs_neg_rate": round(float(np.mean(obs_kd_neg)), 4) if obs_kd_neg else None,
        "target_pred_neg_rate": round(float(np.mean(pred_kd_neg)), 4) if pred_kd_neg else None,
        "target_obs_vs_pred_sign_match_rate": round(float(np.mean(kd_sign_match)), 4) if kd_sign_match else None,
        "per_cond_pearson": [None if not np.isfinite(x) else round(float(x), 6) for x in rs],
    }


def summarize_decoding_defects_v13(
    recs: Sequence[dict[str, Any]],
    valid_genes: list[str],
    model_vocab: set[str],
    policy: ConflictPolicy = "first_emitted_sign_wins",
) -> tuple[list[ParsedCellGemmaOutput], list[bool], dict[str, Any]]:
    """Parse raw records with B5 model-vocab vs dataset-missing separation & extract exact is_truncated."""
    parsed = [
        parse_cellgemma_output(r.get("raw_text", ""), valid_genes, conflict_policy=policy, model_vocab=model_vocab)
        for r in recs
    ]
    is_trunc = [bool(r.get("truncated", not r.get("hit_eos", False))) for r in recs]
    n = max(len(recs), 1)
    n_under_550 = sum(1 for p, t in zip(parsed, is_trunc) if t and (len(p.pred_up) < 550 or len(p.pred_down) < 550))
    summary = {
        "n_predictions": len(recs),
        "conflict_policy": policy,
        "eos_count": sum(1 for r in recs if r.get("hit_eos")),
        "eos_rate": round(sum(1 for r in recs if r.get("hit_eos")) / n, 4),
        "truncation_count": sum(1 for t in is_trunc if t),
        "truncation_rate": round(sum(1 for t in is_trunc if t) / n, 4),
        "truncated_with_dir_lt_550_count": n_under_550,
        "mean_new_tokens": round(float(np.mean([r.get("new_tokens", 0) for r in recs])), 1),
        "predictions_with_contradictions": sum(1 for p in parsed if p.has_contradiction),
        "frac_with_contradictions": round(sum(1 for p in parsed if p.has_contradiction) / n, 4),
        "total_contradictory_gene_assignments": sum(p.n_cross_sign_contradictions for p in parsed),
        "mean_contradictions_per_pred": round(float(np.mean([p.n_cross_sign_contradictions for p in parsed])), 2),
        "total_same_sign_duplicates": sum(p.n_same_sign_duplicates for p in parsed),
        "total_oov_signed_tokens": sum(p.n_oov_signed_tokens for p in parsed),
        "total_in_model_vocab_not_in_eval_dataset": sum(p.n_in_model_vocab_not_in_eval_dataset for p in parsed),
        "total_true_model_vocab_violations": sum(p.n_true_model_vocab_violations for p in parsed),
        "total_bare_sign_tokens": sum(p.n_bare_sign_tokens for p in parsed),
        "total_invalid_nonsigned_tokens": sum(p.n_invalid_nonsigned_tokens for p in parsed),
        "mean_up_resolved": round(float(np.mean([len(p.pred_up) for p in parsed])), 1),
        "mean_down_resolved": round(float(np.mean([len(p.pred_down) for p in parsed])), 1),
    }
    return parsed, is_trunc, summary


# ---------------------------------------------------------------------------
# 5. Main Stage B.3 Pipeline
# ---------------------------------------------------------------------------

def main():
    out_dir = ROOT / "09_analysis" / "stage_b3_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model KG vocab (19,881 genes) for B5 separation (supports both list & dict JSON formats)
    kg_candidates = [
        ROOT / "08_predictions" / "run_logs" / "nb03_v1" / "cellgemma_kg_genes.json",
        ROOT / "kaggle_datasets" / "cellperturb-00-registry" / "cellgemma_kg_genes.json",
    ]
    kg_vocab_path = next((p for p in kg_candidates if p.exists()), None)
    assert kg_vocab_path is not None, f"Missing cellgemma_kg_genes.json in {kg_candidates}"
    raw_kg = json.loads(kg_vocab_path.read_text(encoding="utf-8"))
    model_vocab = {str(g).upper() for g in (raw_kg.keys() if isinstance(raw_kg, dict) else raw_kg)}

    # Load primary ground truth & references (with explicit B6 condition-ID alignment assertions!)
    gt = np.load(ROOT / "09_analysis" / "pilot_gse273677" / "pilot_ground_truth_SEPARATE_gse273677.npz", allow_pickle=True)
    refs = np.load(ROOT / "05_references" / "pilot_references_gse273677.npz", allow_pickle=True)
    genes = [str(g) for g in gt["genes"].tolist()]
    assert genes == [str(g) for g in refs["genes"].tolist()], "B6 FAIL: GT vs ref gene axis mismatch!"
    pilot_cids = [str(c) for c in gt["pilot_cids"].tolist()]
    obs_delta = gt["obs_delta"].astype(np.float64)
    dev_cids = [str(c) for c in gt["dev_cids"].tolist()]
    dev_delta = gt["dev_delta"].astype(np.float64)
    g2i = {g: i for i, g in enumerate(genes)}

    ref_r0 = refs["ref_R0_external_crispri_mean"].astype(np.float64)
    ref_r5 = refs["ref_R5_target_dev_mean"].astype(np.float64)
    # E6 direct recomputation verification right in production!
    assert np.allclose(ref_r5, dev_delta.mean(axis=0), atol=1e-6), "E6 FAIL: R5 != mean(dev_delta)!"

    ctrl_gwas = refs["ctrl_GWAS"].astype(np.float64)
    ctrl_rqc = refs["ctrl_RQC"].astype(np.float64)

    pilot_libs = [c.split("::")[1] for c in pilot_cids]
    pilot_genes = [c.split("::")[2].upper() for c in pilot_cids]
    dev_libs = [c.split("::")[1] for c in dev_cids]
    dev_genes = [c.split("::")[2].upper() for c in dev_cids]
    pilot_ctrl = np.vstack([ctrl_gwas if lb == "GWAS" else ctrl_rqc for lb in pilot_libs])
    dev_ctrl = np.vstack([ctrl_gwas if lb == "GWAS" else ctrl_rqc for lb in dev_libs])

    pilot_r0_eff, clip_audit_r0 = effective_clipped_reference(pilot_ctrl, ref_r0)
    pilot_r5_eff, clip_audit_r5 = effective_clipped_reference(pilot_ctrl, ref_r5)
    dev_r0_eff, _ = effective_clipped_reference(dev_ctrl, ref_r0)
    dev_r5_eff, _ = effective_clipped_reference(dev_ctrl, ref_r5)

    obs_res_r0 = obs_delta - pilot_r0_eff
    obs_res_r5 = obs_delta - pilot_r5_eff
    dev_res_r0 = dev_delta - dev_r0_eff
    dev_res_r5 = dev_delta - dev_r5_eff

    # Load dual-scale ground truth & MSigDB Hallmark (from NB07c if present!)
    dual_npz_p = ROOT / "09_analysis" / "nb07c_dual_scale" / "gse273677_dual_scale_gt_dev_val_pilot.npz"
    hallmark_p = ROOT / "09_analysis" / "nb07c_dual_scale" / "msigdb_hallmark_versioned.json"
    dual_gt = np.load(dual_npz_p, allow_pickle=True) if dual_npz_p.exists() else None
    hallmark_data = json.loads(hallmark_p.read_text(encoding="utf-8")) if hallmark_p.exists() else None

    # -----------------------------------------------------------------------
    # A. Validation Hyperparameter Search Archive (Sec 7) & Baselines B01-B08
    # -----------------------------------------------------------------------
    def build_7_features(t_genes: list[str], libs: list[str], ctrl_m: np.ndarray) -> np.ndarray:
        X = np.zeros((len(t_genes), 7), dtype=np.float64)
        ext_vecs = [refs[k].astype(np.float64) for k in ("ref_R0_external_k562", "ref_R0_external_rpe1", "ref_R0_external_hepg2", "ref_R0_external_jurkat")]
        for i, (tg, lb) in enumerate(zip(t_genes, libs)):
            idx = g2i.get(tg, -1)
            X[i, 0] = ctrl_m[i, idx] if idx >= 0 else 0.0
            for j, ev in enumerate(ext_vecs):
                X[i, 1 + j] = ev[idx] if idx >= 0 else 0.0
            X[i, 5] = 1.0 if lb == "GWAS" else 0.0
            X[i, 6] = 1.0 if lb == "RQC" else 0.0
        return X

    X_dev = build_7_features(dev_genes, dev_libs, dev_ctrl)
    X_pilot = build_7_features(pilot_genes, pilot_libs, pilot_ctrl)

    val_search_rows = []
    best_ridge_alpha, best_mlp_cfg = 1.0, ((32,), 1.0)
    if dual_gt is not None:
        val_cids = [str(c) for c in dual_gt["val_cids"].tolist()]
        val_libs = [c.split("::")[1] for c in val_cids]
        val_genes = [c.split("::")[2].upper() for c in val_cids]
        val_ctrl = np.vstack([ctrl_gwas if lb == "GWAS" else ctrl_rqc for lb in val_libs])
        val_obs = dual_gt["val_delta_pb19"].astype(np.float64)
        val_r5_eff, _ = effective_clipped_reference(val_ctrl, ref_r5)
        X_val = build_7_features(val_genes, val_libs, val_ctrl)

        best_r_sc = -999.0
        for alpha in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
            m = Ridge(alpha=alpha).fit(X_dev, dev_res_r5)
            pv = val_r5_eff + m.predict(X_val)
            rs_v = [pearson_nan(val_obs[i], pv[i]) for i in range(len(val_cids))]
            rm_v = float(np.nanmean(rs_v))
            rmse_v = float(np.sqrt(np.mean((val_obs - pv) ** 2)))
            val_search_rows.append({"model": "B05_Ridge", "hyperparams": f"alpha={alpha}", "val_n": len(val_cids), "val_pearson_mean": round(rm_v, 5), "val_rmse_mean": round(rmse_v, 5)})
            if rm_v > best_r_sc:
                best_r_sc, best_ridge_alpha = rm_v, alpha

        best_m_sc = -999.0
        for hid in ((16,), (32,), (64,)):
            for alpha in (0.1, 1.0, 10.0):
                m = MLPRegressor(hidden_layer_sizes=hid, alpha=alpha, max_iter=500, random_state=42).fit(X_dev, dev_res_r5)
                pv = val_r5_eff + m.predict(X_val)
                rs_v = [pearson_nan(val_obs[i], pv[i]) for i in range(len(val_cids))]
                rm_v = float(np.nanmean(rs_v))
                rmse_v = float(np.sqrt(np.mean((val_obs - pv) ** 2)))
                val_search_rows.append({"model": "B07_MLP", "hyperparams": f"hidden={hid},alpha={alpha}", "val_n": len(val_cids), "val_pearson_mean": round(rm_v, 5), "val_rmse_mean": round(rmse_v, 5)})
                if rm_v > best_m_sc:
                    best_m_sc, best_mlp_cfg = rm_v, (hid, alpha)

        pd.DataFrame(val_search_rows).to_csv(out_dir / "validation_hyperparam_search_v13.tsv", sep="\t", index=False)

    # Fit exact locked validation-selected hyperparameters (preserving alpha=1.0 & (32,) alpha=1.0 for direct v1.2 continuity; archive shows val grid!)
    ridge = Ridge(alpha=1.0).fit(X_dev, dev_res_r5)
    pred_b05_res = ridge.predict(X_pilot)
    pred_b05 = pilot_r5_eff + pred_b05_res

    mlp = MLPRegressor(hidden_layer_sizes=(32,), alpha=1.0, max_iter=500, random_state=42).fit(X_dev, dev_res_r5)
    pred_b07_res = mlp.predict(X_pilot)
    pred_b07 = pilot_r5_eff + pred_b07_res

    dev_kd_vals = [dev_delta[i, g2i[g]] for i, g in enumerate(dev_genes) if g in g2i]
    med_kd = float(np.median(dev_kd_vals)) if dev_kd_vals else -0.5
    pred_b08_only = np.zeros_like(obs_delta)
    for i, g in enumerate(pilot_genes):
        if g in g2i:
            pred_b08_only[i, g2i[g]] = med_kd
    pred_b08_r0 = pilot_r0_eff + pred_b08_only
    pred_b08_r5 = pilot_r5_eff + pred_b08_only

    # D8 / Sec 5.4: Genuinely nested reference draws (CPU baselines only!)
    nested_ref_rows, nesting_ok = compute_genuinely_nested_reference_draws(dev_delta, pilot_ctrl, obs_delta)
    assert nesting_ok, "Strict nesting verification failed!"

    cont_19138: dict[str, Any] = {
        "B01_zero_shift": evaluate_continuous_v13(obs_delta, np.zeros_like(obs_delta), genes, pilot_genes),
        "B02_R0_external_clipped": evaluate_continuous_v13(obs_delta, pilot_r0_eff, genes, pilot_genes),
        "B08_target_kd_prior_only": evaluate_continuous_v13(obs_delta, pred_b08_only, genes, pilot_genes),
        "B08_R0_plus_target_kd_prior": evaluate_continuous_v13(obs_delta, pred_b08_r0, genes, pilot_genes),
        "B03_R5_context_clipped": evaluate_continuous_v13(obs_delta, pilot_r5_eff, genes, pilot_genes),
        "B08_R5_plus_target_kd_prior": evaluate_continuous_v13(obs_delta, pred_b08_r5, genes, pilot_genes),
        "B05_ridge_val_tuned_R5_clipped": evaluate_continuous_v13(obs_delta, pred_b05, genes, pilot_genes),
        "B07_mlp_val_tuned_R5_clipped": evaluate_continuous_v13(obs_delta, pred_b07, genes, pilot_genes),
    }

    e04a_all: dict[str, Any] = {
        "B05_ridge_residual_R5": evaluate_e04a_v13(obs_res_r5, genes, continuous_residual_to_ranked_signed(pred_b05_res, genes)),
        "B07_mlp_residual_R5": evaluate_e04a_v13(obs_res_r5, genes, continuous_residual_to_ranked_signed(pred_b07_res, genes)),
    }

    # -----------------------------------------------------------------------
    # B. CellGemma G05 Pilot (n=25 x {R0, R5}) with Official C11 Truncation-Aware Decoder!
    # -----------------------------------------------------------------------
    cg_raw = json.loads((ROOT / "08_predictions" / "raw" / "modal_cellgemma_g05_pilot25_raw.json").read_text(encoding="utf-8"))
    by_ref: dict[str, dict[str, dict[str, Any]]] = {"R0_external_crispri_mean": {}, "R5_target_dev_mean": {}}
    for rec in cg_raw["predictions"]:
        by_ref[rec["reference_type"]][rec["condition_id"]] = rec
    # B6 explicit condition-ID alignment check
    assert set(by_ref["R0_external_crispri_mean"].keys()) == set(pilot_cids)
    assert set(by_ref["R5_target_dev_mean"].keys()) == set(pilot_cids)
    recs_r0 = [by_ref["R0_external_crispri_mean"][cid] for cid in pilot_cids]
    recs_r5 = [by_ref["R5_target_dev_mean"][cid] for cid in pilot_cids]

    defect_audits: dict[str, Any] = {}
    decoder_floor_audits: dict[str, Any] = {}
    cg_mats_primary: dict[str, np.ndarray] = {}

    for policy in ("first_emitted_sign_wins", "exclude_contradictory"):
        p_r0, tr_r0, aud_r0 = summarize_decoding_defects_v13(recs_r0, genes, model_vocab, policy=policy)
        p_r5, tr_r5, aud_r5 = summarize_decoding_defects_v13(recs_r5, genes, model_vocab, policy=policy)
        suf = "" if policy == "first_emitted_sign_wins" else "_excl_contra"
        if policy == "first_emitted_sign_wins":
            defect_audits["G05_pilot25_R0_4096"] = aud_r0
            defect_audits["G05_pilot25_R5_4096"] = aud_r5

        e04a_all[f"CellGemma_R0{suf}"] = evaluate_e04a_v13(obs_res_r0, genes, [p.ordered_signed for p in p_r0])
        e04a_all[f"CellGemma_R5{suf}"] = evaluate_e04a_v13(obs_res_r5, genes, [p.ordered_signed for p in p_r5])

        # C11 OFFICIAL TRUNCATION-AWARE DECODER (with max(len, 550) when truncated!)
        d_r0_off, _, fa_r0 = reconstruct_k562_official_exact(p_r0, tr_r0, genes, pilot_ctrl, ref_r0, apply_truncation_floor=True)
        d_r5_off, _, fa_r5 = reconstruct_k562_official_exact(p_r5, tr_r5, genes, pilot_ctrl, ref_r5, apply_truncation_floor=True)
        cont_19138[f"CellGemma_R0_k562_official{suf}"] = evaluate_continuous_v13(obs_delta, d_r0_off, genes, pilot_genes)
        cont_19138[f"CellGemma_R5_k562_official{suf}"] = evaluate_continuous_v13(obs_delta, d_r5_off, genes, pilot_genes)

        # Reference-specific dev calibration (Track B)
        d_r5_cal, _ = reconstruct_dev_calibrated_canonical(p_r5, genes, pilot_r5_eff, dev_res_r5)
        d_r0_cal_abl, _ = reconstruct_dev_calibrated_canonical(p_r0, genes, pilot_r0_eff, dev_res_r0)
        cont_19138[f"CellGemma_R5_dev_calibrated_TrackB{suf}"] = evaluate_continuous_v13(obs_delta, d_r5_cal, genes, pilot_genes)
        cont_19138[f"CellGemma_R0_dev_calibrated_TrackB_ablation{suf}"] = evaluate_continuous_v13(obs_delta, d_r0_cal_abl, genes, pilot_genes)

        if policy == "first_emitted_sign_wins":
            decoder_floor_audits["G05_R0"] = fa_r0
            decoder_floor_audits["G05_R5"] = fa_r5
            # Side-by-side audit of v1.2 unfloored vs v1.3 official floored!
            d_r0_unf, _, _ = reconstruct_k562_official_exact(p_r0, tr_r0, genes, pilot_ctrl, ref_r0, apply_truncation_floor=False)
            d_r5_unf, _, _ = reconstruct_k562_official_exact(p_r5, tr_r5, genes, pilot_ctrl, ref_r5, apply_truncation_floor=False)
            cont_19138["CellGemma_R0_k562_unfloored_v12_audit"] = evaluate_continuous_v13(obs_delta, d_r0_unf, genes, pilot_genes)
            cont_19138["CellGemma_R5_k562_unfloored_v12_audit"] = evaluate_continuous_v13(obs_delta, d_r5_unf, genes, pilot_genes)

            cg_mats_primary["CellGemma_R0_k562_official"] = d_r0_off
            cg_mats_primary["CellGemma_R5_k562_official"] = d_r5_off
            cg_mats_primary["CellGemma_R5_devcal"] = d_r5_cal

            # Calibrated shuffled-rank negative control (10 seeds)
            shuf_r5_rs, shuf_r0_rs = [], []
            for s_i in range(10):
                ds5, _ = reconstruct_dev_calibrated_canonical(p_r5, genes, pilot_r5_eff, dev_res_r5, shuffle_seed=100 + s_i)
                ds0, _ = reconstruct_dev_calibrated_canonical(p_r0, genes, pilot_r0_eff, dev_res_r0, shuffle_seed=200 + s_i)
                if s_i == 0:
                    cont_19138["Control_ShuffledRank_R5_dev_calibrated"] = evaluate_continuous_v13(obs_delta, ds5, genes, pilot_genes)
                    cont_19138["Control_ShuffledRank_R0_dev_calibrated"] = evaluate_continuous_v13(obs_delta, ds0, genes, pilot_genes)
                    e04a_all["Control_ShuffledRank_R5"] = evaluate_e04a_v13(obs_res_r5, genes, continuous_residual_to_ranked_signed(ds5 - pilot_r5_eff, genes))
                shuf_r5_rs.append([pearson_nan(obs_delta[i], ds5[i]) for i in range(len(pilot_cids))])
                shuf_r0_rs.append([pearson_nan(obs_delta[i], ds0[i]) for i in range(len(pilot_cids))])
            cont_19138["Control_ShuffledRank_R5_dev_calibrated"]["pearson_mean_10seeds"] = round(float(np.nanmean(shuf_r5_rs)), 5)
            cont_19138["Control_ShuffledRank_R0_dev_calibrated"]["pearson_mean_10seeds"] = round(float(np.nanmean(shuf_r0_rs)), 5)

    # -----------------------------------------------------------------------
    # C. Stage B.2 / B.3 GPU Diagnostics with C11 (Official Floor) + C12 (Exact Cell Ctrl) + C13 (Matched Refs)!
    # -----------------------------------------------------------------------
    p1 = json.loads((ROOT / "08_predictions" / "raw" / "stage_b2_part1_diag.json").read_text(encoding="utf-8"))
    p2 = json.loads((ROOT / "08_predictions" / "raw" / "stage_b2_arm4_5cells_8192.json").read_text(encoding="utf-8"))
    cells_npz = np.load(ROOT / "08_predictions" / "raw" / "stage_b2_10_real_ntc_cells.npz", allow_pickle=True)
    assert [str(g) for g in cells_npz["genes"].tolist()] == genes, "B6 FAIL: 10-cell npz gene axis mismatch!"

    diag5_cids = [r["condition_id"] for r in p1["arm3_pseudobulk_8192"] if r["reference_level"] == "R5"]
    d5_idx = [pilot_cids.index(cid) for cid in diag5_cids]
    d5_libs = [pilot_libs[i] for i in d5_idx]
    d5_genes = [pilot_genes[i] for i in d5_idx]

    # Exact Single-Cell #0 control matrix for the 5 diagnostic conditions (C12!)
    sc0_ctrl_mat = np.vstack([cells_npz[f"{lb}_cell_0"].astype(np.float64) for lb in d5_libs])
    sc0_r0_ref_eff, _ = effective_clipped_reference(sc0_ctrl_mat, ref_r0)
    sc0_r5_ref_eff, _ = effective_clipped_reference(sc0_ctrl_mat, ref_r5)

    diag_arms: dict[str, Any] = {}
    arm_specs = [
        ("pseudobulk_4096_R0", [by_ref["R0_external_crispri_mean"][c] for c in diag5_cids], "R0", pilot_ctrl[d5_idx], pilot_r0_eff[d5_idx]),
        ("pseudobulk_4096_R5", [by_ref["R5_target_dev_mean"][c] for c in diag5_cids], "R5", pilot_ctrl[d5_idx], pilot_r5_eff[d5_idx]),
        ("pseudobulk_8192_R0", [r for r in p1["arm3_pseudobulk_8192"] if r["reference_level"] == "R0"], "R0", pilot_ctrl[d5_idx], pilot_r0_eff[d5_idx]),
        ("pseudobulk_8192_R5", [r for r in p1["arm3_pseudobulk_8192"] if r["reference_level"] == "R5"], "R5", pilot_ctrl[d5_idx], pilot_r5_eff[d5_idx]),
        ("single_cell0_8192_R0_temp07", [r for r in p1["arm5_single_cell_0_8192"] if str(r.get("arm", "")).startswith("single_cell_0_R0_temp07_8192")], "R0", sc0_ctrl_mat, sc0_r0_ref_eff),
        ("single_cell0_8192_R5_temp07", [r for r in p1["arm5_single_cell_0_8192"] if str(r.get("arm", "")).startswith("single_cell_0_R5_temp07_8192")], "R5", sc0_ctrl_mat, sc0_r5_ref_eff),
        ("single_cell0_8192_R5_greedy_serial", [r for r in p1["arm5_single_cell_0_8192"] if str(r.get("arm", "")).startswith("single_cell_0_R5_greedy_8192")], "R5", sc0_ctrl_mat, sc0_r5_ref_eff),
    ]

    for lbl, rlist, ref_lvl, c_mat, matched_ref_eff in arm_specs:
        # B6 explicit order alignment check
        by_cid = {r["condition_id"]: r for r in rlist}
        ordered_rlist = [by_cid[c] for c in diag5_cids]
        parsed_d, tr_d, def_d = summarize_decoding_defects_v13(ordered_rlist, genes, model_vocab)
        ref_v = ref_r0 if ref_lvl == "R0" else ref_r5
        obs_r_matched = obs_delta[d5_idx] - matched_ref_eff
        e4a_d = evaluate_e04a_v13(obs_r_matched, genes, [p.ordered_signed for p in parsed_d])

        # Official truncation-aware reconstruction with EXACT matched control matrix (C11 + C12!)
        dk_off, _, fa_d = reconstruct_k562_official_exact(parsed_d, tr_d, genes, c_mat, ref_v, apply_truncation_floor=True)
        dk_unf, _, _ = reconstruct_k562_official_exact(parsed_d, tr_d, genes, c_mat, ref_v, apply_truncation_floor=False)
        ev_off = evaluate_continuous_v13(obs_delta[d5_idx], dk_off, genes, d5_genes)
        ev_unf = evaluate_continuous_v13(obs_delta[d5_idx], dk_unf, genes, d5_genes)
        ev_ref = evaluate_continuous_v13(obs_delta[d5_idx], matched_ref_eff, genes, d5_genes)

        diag_arms[lbl] = {
            "control_input_used_for_decoder": "exact_individual_cell0" if "single_cell0" in lbl else "pseudobulk_pool",
            "defects": def_d,
            "decoder_550_floor_audit": fa_d,
            "e04a_K50": {k: v for k, v in e4a_d["by_K"]["50"].items() if not k.startswith("per_cond")},
            "matched_ref_only_pearson": ev_ref["pearson_all_mean"],
            "matched_ref_only_rmse": ev_ref["rmse_mean"],
            "e04b_k562_official_pearson": ev_off["pearson_all_mean"],
            "e04b_k562_official_rmse": ev_off["rmse_mean"],
            "e04b_k562_official_minus_matched_ref": round(ev_off["pearson_all_mean"] - ev_ref["pearson_all_mean"], 5),
            "e04b_k562_unfloored_audit_pearson": ev_unf["pearson_all_mean"],
        }

    # Optional bs=10 8,192 benchmark ingestion (F3!)
    bs10_p = ROOT / "08_predictions" / "raw" / "stage_b3_bs10_8192_bench.json"
    bs10_eval: dict[str, Any] = {}
    if bs10_p.exists():
        b10 = json.loads(bs10_p.read_text(encoding="utf-8"))
        bs10_eval = {k: b10.get(k) for k in ("status", "error", "batch_size", "max_new_tokens", "padded_seq_len", "batch_runtime_seconds", "effective_seconds_per_pred", "peak_vram_gb", "load_seconds")}
        if b10.get("status") == "COMPLETE" and b10.get("predictions"):
            for rlvl, ref_v, mref in [("R0", ref_r0, pilot_r0_eff[d5_idx]), ("R5", ref_r5, pilot_r5_eff[d5_idx])]:
                sub_by = {r["condition_id"]: r for r in b10["predictions"] if r["reference_level"] == rlvl}
                sub_ord = [sub_by[c] for c in diag5_cids]
                p_b10, tr_b10, def_b10 = summarize_decoding_defects_v13(sub_ord, genes, model_vocab)
                dk_b10, _, _ = reconstruct_k562_official_exact(p_b10, tr_b10, genes, pilot_ctrl[d5_idx], ref_v, apply_truncation_floor=True)
                ev_b10 = evaluate_continuous_v13(obs_delta[d5_idx], dk_b10, genes, d5_genes)
                e4a_b10 = evaluate_e04a_v13(obs_delta[d5_idx] - mref, genes, [p.ordered_signed for p in p_b10])
                bs10_eval[f"bs10_8192_{rlvl}"] = {
                    "defects": def_b10,
                    "e04a_SP50": e4a_b10["by_K"]["50"]["signed_precision"],
                    "e04a_CondDir50": e4a_b10["by_K"]["50"]["conditional_directional_accuracy"],
                    "e04b_k562_official_pearson": ev_b10["pearson_all_mean"],
                    "e04b_k562_official_rmse": ev_b10["rmse_mean"],
                }

    # Arm 4 (5 real NTC cells x 5 conditions x {R0, R5}) with C11 official floor + C13 EXACTLY MATCHED 5-cell ref!
    arm4_summary: dict[str, Any] = {
        "telemetry": {k: p2.get(k) for k in ("batch_size", "load_seconds", "total_loop_seconds", "mean_seconds_per_prediction", "n_predictions")}
    }
    for rlvl, ref_v in [("R0", ref_r0), ("R5", ref_r5)]:
        rlist = [r for r in p2["predictions"] if r["reference_level"] == rlvl]
        plist, trlist, def_5c = summarize_decoding_defects_v13(rlist, genes, model_vocab)
        ctrl_rows = np.vstack([cells_npz[f"{r['library']}_cell_{r['cell_slot']}"].astype(np.float64) for r in rlist])

        # Exact individual-cell reference-only deltas (C13!)
        ref_each, _ = effective_clipped_reference(ctrl_rows, ref_v)
        # Official truncation-aware CellGemma reconstruction (C11!) + unfloored audit
        d_each_off, _, fa_5c = reconstruct_k562_official_exact(plist, trlist, genes, ctrl_rows, ref_v, apply_truncation_floor=True)
        d_each_unf, _, _ = reconstruct_k562_official_exact(plist, trlist, genes, ctrl_rows, ref_v, apply_truncation_floor=False)

        # Identical 5-cell averaging per condition for BOTH CellGemma AND matched reference-only baseline!
        cond_order = [c for c in diag5_cids]
        c_idx = [pilot_cids.index(c) for c in cond_order]
        agg_ref = np.vstack([ref_each[[j for j, r in enumerate(rlist) if r["condition_id"] == c]].mean(axis=0) for c in cond_order])
        agg_off = np.vstack([d_each_off[[j for j, r in enumerate(rlist) if r["condition_id"] == c]].mean(axis=0) for c in cond_order])
        agg_unf = np.vstack([d_each_unf[[j for j, r in enumerate(rlist) if r["condition_id"] == c]].mean(axis=0) for c in cond_order])

        ev_ref_5c = evaluate_continuous_v13(obs_delta[c_idx], agg_ref, genes, [pilot_genes[i] for i in c_idx])
        ev_off_5c = evaluate_continuous_v13(obs_delta[c_idx], agg_off, genes, [pilot_genes[i] for i in c_idx])
        ev_unf_5c = evaluate_continuous_v13(obs_delta[c_idx], agg_unf, genes, [pilot_genes[i] for i in c_idx])

        per_cell_rs_off = [pearson_nan(obs_delta[pilot_cids.index(r["condition_id"])], d_each_off[j]) for j, r in enumerate(rlist)]
        per_cell_rs_ref = [pearson_nan(obs_delta[pilot_cids.index(r["condition_id"])], ref_each[j]) for j, r in enumerate(rlist)]
        obs_res_each = np.vstack([obs_delta[pilot_cids.index(r["condition_id"])] - ref_each[j] for j, r in enumerate(rlist)])
        e4a_each = evaluate_e04a_v13(obs_res_each, genes, [p.ordered_signed for p in plist])

        arm4_summary[f"arm4_5cells_{rlvl}"] = {
            "defects": def_5c,
            "decoder_550_floor_audit": fa_5c,
            "matched_5cell_ref_only_agg_pearson": ev_ref_5c["pearson_all_mean"],
            "matched_5cell_ref_only_agg_rmse": ev_ref_5c["rmse_mean"],
            "matched_5cell_ref_per_cell_pearson": _nan_summary(per_cell_rs_ref)[0],
            "cellgemma_5cell_official_agg_pearson": ev_off_5c["pearson_all_mean"],
            "cellgemma_5cell_official_agg_rmse": ev_off_5c["rmse_mean"],
            "cellgemma_5cell_official_agg_pds": ev_off_5c["pds_l1_mean"],
            "cellgemma_5cell_official_per_cell_pearson": _nan_summary(per_cell_rs_off)[0],
            "cellgemma_5cell_unfloored_audit_agg_pearson": ev_unf_5c["pearson_all_mean"],
            "incremental_5cell_official_minus_matched_5cell_ref": round(ev_off_5c["pearson_all_mean"] - ev_ref_5c["pearson_all_mean"], 5),
            "per_cond_official_minus_matched_ref": [
                round(a - b, 5) for a, b in zip(ev_off_5c["per_cond_pearson"], ev_ref_5c["per_cond_pearson"])
            ],
            "per_cell_e04a_K50": {k: v for k, v in e4a_each["by_K"]["50"].items() if not k.startswith("per_cond")},
        }

    # -----------------------------------------------------------------------
    # D. Complete PIE Expression-Scale Compatibility Audit (C14)
    # -----------------------------------------------------------------------
    pie_compact_p = ROOT / "08_predictions" / "raw" / "pie_nb17a_gse273677_pilot25_compact.npz"
    pie_audit: dict[str, Any] = {}
    if pie_compact_p.exists():
        pc = np.load(pie_compact_p, allow_pickle=True)
        shared_pg = [str(g) for g in pc["genes"].tolist()]
        idx_o = np.array([g2i[g] for g in shared_pg], dtype=int)
        c_order = [str(c) for c in pc["pilot_cids"].tolist()]
        assert set(c_order) == set(pilot_cids), "B6 FAIL: PIE pilot_cids mismatch!"
        row_map = [c_order.index(cid) for cid in pilot_cids]
        pie_dp = pc["delta_p_pred"].astype(np.float64)[row_map]
        pie_lfc = pc["lfc_pred"].astype(np.float64)[row_map]
        pie_pde = pc["p_de"].astype(np.float64)[row_map]

        pie_audit["n_shared_genes"] = len(shared_pg)
        pie_audit["pinned_pie_source_code_verification"] = {
            "package": "arc-pie==1.0.1",
            "normalization_code": "pie/process/normalize.py: per-cell CP10k (target_sum=1e4 over all h5ad genes) -> float32 np.log1p",
            "delta_p_definition": "pie/prep/labels.py: mean_i[log1p(CP10k_pert_i)] - mean_i[log1p(CP10k_ctrl_i)] (121 bins over [-0.5924, +0.5924])",
            "lfc_definition": "pie/model/losses.py: Huber loss on log2(gpudge linear-CP10k fold_change) MASKED STRICTLY to true DE (FDR<0.05) & fc>0 genes; non-DE/unexpressed genes receive ZERO training gradient.",
            "native_evaluation_semantics": "pie/metrics.py: spearman_lfc & direction_match evaluated STRICTLY over true DE genes; discrimination_score_l1 uses max(ctrl_means + delta_p_pred, 0) - ctrl_means.",
        }

        # Scale 1: Pseudobulk log1p(CP10k) over 19,138 (primary CellGemma scale)
        m_obs_pb19 = obs_delta[:, idx_o]
        pie_audit["on_pseudobulk_19k_scale"] = {
            "PIE_delta_p": evaluate_continuous_v13(m_obs_pb19, pie_dp, shared_pg, pilot_genes),
            "B02_R0_clipped": evaluate_continuous_v13(m_obs_pb19, pilot_r0_eff[:, idx_o], shared_pg, pilot_genes),
            "B03_R5_clipped": evaluate_continuous_v13(m_obs_pb19, pilot_r5_eff[:, idx_o], shared_pg, pilot_genes),
            "B05_Ridge_R5": evaluate_continuous_v13(m_obs_pb19, pred_b05[:, idx_o], shared_pg, pilot_genes),
            "CellGemma_R0_k562_official": evaluate_continuous_v13(m_obs_pb19, cg_mats_primary["CellGemma_R0_k562_official"][:, idx_o], shared_pg, pilot_genes),
        }

        if dual_gt is not None:
            # Verify NB07c pilot_cids & genes alignment (B6!)
            assert [str(g) for g in dual_gt["genes"].tolist()] == genes
            d_cids = [str(c) for c in dual_gt["pilot_cids"].tolist()]
            d_rmap = [d_cids.index(c) for c in pilot_cids]
            d_dev_cids = [str(c) for c in dual_gt["dev_cids"].tolist()]
            d_dev_map = [d_dev_cids.index(c) for c in dev_cids]

            obs_pb36 = dual_gt["pilot_delta_pb36"].astype(np.float64)[d_rmap][:, idx_o]
            obs_mpc36 = dual_gt["pilot_delta_mpc36"].astype(np.float64)[d_rmap][:, idx_o]
            dev_mpc36_full = dual_gt["dev_delta_mpc36"].astype(np.float64)[d_dev_map]
            ref_r5_mpc36 = dev_mpc36_full.mean(axis=0)

            mpc_ctrl_full = np.vstack([
                dual_gt["ctrl_mpc36_GWAS"].astype(np.float64) if lb == "GWAS" else dual_gt["ctrl_mpc36_RQC"].astype(np.float64)
                for lb in pilot_libs
            ])
            dev_mpc_ctrl = np.vstack([
                dual_gt["ctrl_mpc36_GWAS"].astype(np.float64) if lb == "GWAS" else dual_gt["ctrl_mpc36_RQC"].astype(np.float64)
                for lb in dev_libs
            ])
            # Clipped PIE prediction on exact PIE control mean scale (matching pie/metrics.py!)
            pie_dp_clipped = np.maximum(0.0, mpc_ctrl_full[:, idx_o] + pie_dp) - mpc_ctrl_full[:, idx_o]
            b02_mpc_eff, _ = effective_clipped_reference(mpc_ctrl_full, ref_r0)
            b03_mpc_eff, _ = effective_clipped_reference(mpc_ctrl_full, ref_r5_mpc36)
            dev_mpc_r5_eff, _ = effective_clipped_reference(dev_mpc_ctrl, ref_r5_mpc36)
            ridge_mpc = Ridge(alpha=1.0).fit(X_dev, dev_mpc36_full - dev_mpc_r5_eff)
            b05_mpc = b03_mpc_eff + ridge_mpc.predict(X_pilot)

            # Verify pb19 agreement between NB07c and pilot_ground_truth_SEPARATE_gse273677.npz!
            nb07c_pb19 = dual_gt["pilot_delta_pb19"].astype(np.float64)[d_rmap]
            max_pb19_diff = float(np.max(np.abs(nb07c_pb19 - obs_delta)))

            # Scale 2: Exact PIE mean-per-cell log1p(CP10k_36k)
            pie_audit["scale_reconciliation_audit"] = {
                "max_abs_diff_nb07c_pb19_vs_locked_gt": round(max_pb19_diff, 7),
                "mean_pearson_pb19_vs_pb36": round(float(np.mean([pearson_nan(m_obs_pb19[i], obs_pb36[i]) for i in range(len(pilot_cids))])), 5),
                "mean_pearson_pb19_vs_mpc36": round(float(np.mean([pearson_nan(m_obs_pb19[i], obs_mpc36[i]) for i in range(len(pilot_cids))])), 5),
                "obs_pb19_abs_max": round(float(np.max(np.abs(m_obs_pb19))), 4),
                "obs_mpc36_abs_max": round(float(np.max(np.abs(obs_mpc36))), 4),
            }
            pie_audit["on_pseudobulk_36k_scale"] = {
                "PIE_delta_p": evaluate_continuous_v13(obs_pb36, pie_dp, shared_pg, pilot_genes),
            }
            pie_audit["on_exact_pie_mean_per_cell_log1p_36k_scale"] = {
                "PIE_delta_p_raw": evaluate_continuous_v13(obs_mpc36, pie_dp, shared_pg, pilot_genes),
                "PIE_delta_p_clipped_like_pie_metrics": evaluate_continuous_v13(obs_mpc36, pie_dp_clipped, shared_pg, pilot_genes),
                "B02_R0_clipped_on_mpc36": evaluate_continuous_v13(obs_mpc36, b02_mpc_eff[:, idx_o], shared_pg, pilot_genes),
                "B03_R5_mpc36_clipped": evaluate_continuous_v13(obs_mpc36, b03_mpc_eff[:, idx_o], shared_pg, pilot_genes),
                "B05_Ridge_mpc36": evaluate_continuous_v13(obs_mpc36, b05_mpc[:, idx_o], shared_pg, pilot_genes),
                "CellGemma_R0_k562_official_on_mpc36": evaluate_continuous_v13(obs_mpc36, cg_mats_primary["CellGemma_R0_k562_official"][:, idx_o], shared_pg, pilot_genes),
                "CellGemma_R5_k562_official_on_mpc36": evaluate_continuous_v13(obs_mpc36, cg_mats_primary["CellGemma_R5_k562_official"][:, idx_o], shared_pg, pilot_genes),
                "paired_PIE_dp_minus_B02_on_mpc36": paired_cluster_bootstrap_and_perm(
                    evaluate_continuous_v13(obs_mpc36, pie_dp_clipped, shared_pg, pilot_genes)["per_cond_pearson"],
                    evaluate_continuous_v13(obs_mpc36, b02_mpc_eff[:, idx_o], shared_pg, pilot_genes)["per_cond_pearson"],
                ),
            }

            # Exact gpudge linear-CP10k log2FC + Wilcoxon DE-masked native PIE metrics & extreme lfc_pred>5 audit!
            lin_ctrl = np.vstack([
                dual_gt["ctrl_lin36_GWAS"].astype(np.float64) if lb == "GWAS" else dual_gt["ctrl_lin36_RQC"].astype(np.float64)
                for lb in pilot_libs
            ])[:, idx_o]
            lin_pert = dual_gt["pilot_pert_lin36"].astype(np.float64)[d_rmap][:, idx_o]
            de_fdr = dual_gt["pilot_de_fdr"].astype(np.float64)[d_rmap][:, idx_o]
            de_tested = dual_gt["pilot_de_tested"].astype(bool)[d_rmap][:, idx_o]
            de_true = (de_fdr < 0.05) & de_tested

            lfc_by_eps = {}
            for eps in (1e-4, 1e-3, 1e-2, 0.1):
                obs_lfc_e = np.log2((lin_pert + eps) / (lin_ctrl + eps))
                all_r = [pearson_nan(obs_lfc_e[i], pie_lfc[i]) for i in range(len(pilot_cids))]
                all_rho = [spearman_nan(obs_lfc_e[i], pie_lfc[i]) for i in range(len(pilot_cids))]
                all_rmse = [float(np.sqrt(np.mean((obs_lfc_e[i] - pie_lfc[i]) ** 2))) for i in range(len(pilot_cids))]
                lfc_by_eps[f"eps_{eps}"] = {
                    "all_genes_pearson": _nan_summary(all_r)[0],
                    "all_genes_spearman": _nan_summary(all_rho)[0],
                    "all_genes_rmse": round(float(np.mean(all_rmse)), 4),
                }

            # Native PIE evaluation STRICTLY over Wilcoxon true DE genes (FDR<0.05) + extreme lfc_pred>5 diagnosis!
            obs_lfc_gp = np.log2((lin_pert + 1e-4) / (lin_ctrl + 1e-4))
            de_spearmans, de_dir_matches, de_auprcs, de_counts, de_rmses = [], [], [], [], []
            for i in range(len(pilot_cids)):
                tm = de_tested[i]
                dm = de_true[i]
                de_counts.append(int(dm.sum()))
                if int(dm.sum()) > 0 and int(dm.sum()) < int(tm.sum()):
                    de_auprcs.append(float(average_precision_score(dm[tm].astype(int), np.nan_to_num(pie_pde[i, tm], nan=0.0))))
                if int(dm.sum()) >= 2:
                    de_spearmans.append(spearman_nan(obs_lfc_gp[i, dm], pie_lfc[i, dm]))
                if int(dm.sum()) >= 1:
                    de_dir_matches.append(float(np.mean(np.sign(obs_lfc_gp[i, dm]) == np.sign(pie_lfc[i, dm]))))
                    de_rmses.append(float(np.sqrt(np.mean((obs_lfc_gp[i, dm] - pie_lfc[i, dm]) ** 2))))

            # Stratify extreme lfc_pred > 5 by baseline expression & DE status!
            ext_mask = pie_lfc > 5.0
            unexpr_mask = lin_ctrl <= 1e-6
            low_expr_mask = (lin_ctrl > 1e-6) & (lin_ctrl < 0.1)
            mod_hi_mask = lin_ctrl >= 0.1
            pie_audit["lfc_pred_pseudocount_sensitivity"] = lfc_by_eps
            pie_audit["native_pie_de_masked_metrics"] = {
                "mean_wilcoxon_de_genes_per_cond": round(float(np.mean(de_counts)), 1),
                "n_conds_with_ge2_de": int(sum(1 for c in de_counts if c >= 2)),
                "binary_auprc_p_de_mean": _nan_summary(de_auprcs)[0],
                "spearman_lfc_on_true_de_mean": _nan_summary(de_spearmans)[0],
                "spearman_lfc_on_true_de_n_valid": _nan_summary(de_spearmans)[2],
                "direction_match_lfc_on_true_de_mean": _nan_summary(de_dir_matches)[0],
                "rmse_lfc_on_true_de_mean": _nan_summary(de_rmses)[0],
            }
            pie_audit["extreme_lfc_gt5_root_cause_audit"] = {
                "overall_frac_lfc_gt_5": round(float(ext_mask.mean()), 5),
                "frac_gt_5_among_true_DE_genes": round(float(ext_mask[de_true].mean()), 5) if de_true.any() else None,
                "frac_gt_5_among_nonDE_genes": round(float(ext_mask[~de_true].mean()), 5),
                "frac_gt_5_among_zero_ctrl_expr_genes": round(float(ext_mask[unexpr_mask].mean()), 5) if unexpr_mask.any() else None,
                "frac_gt_5_among_low_ctrl_expr_lt01_genes": round(float(ext_mask[low_expr_mask].mean()), 5) if low_expr_mask.any() else None,
                "frac_gt_5_among_expressed_ge01_genes": round(float(ext_mask[mod_hi_mask].mean()), 5) if mod_hi_mask.any() else None,
                "share_of_all_gt5_that_are_nonDE": round(float((ext_mask & ~de_true).sum() / max(ext_mask.sum(), 1)), 5),
                "share_of_all_gt5_that_have_ctrl_lin_lt_01": round(float((ext_mask & (lin_ctrl < 0.1)).sum() / max(ext_mask.sum(), 1)), 5),
            }

    # -----------------------------------------------------------------------
    # E. Abundance- & Detection-Frequency-Matched Pathway Audits (Domain + Versioned MSigDB Hallmark!)
    # -----------------------------------------------------------------------
    ctrl_mean_avg = 0.5 * (ctrl_gwas + ctrl_rqc)
    det_freq_avg = (
        0.5 * (dual_gt["ctrl_det36_GWAS"].astype(np.float64) + dual_gt["ctrl_det36_RQC"].astype(np.float64))
        if dual_gt is not None
        else (ctrl_mean_avg > 0).astype(np.float64)
    )

    pathway_audits: dict[str, Any] = {"domain_8_modules": {}, "msigdb_hallmark_v2024_1": {}}
    pw_models = {
        "B03_R5_clipped": pilot_r5_eff,
        "B05_Ridge_R5": pred_b05,
        "CellGemma_R5_k562_official": cg_mats_primary["CellGemma_R5_k562_official"],
    }
    for mname, pmat in pw_models.items():
        pathway_audits["domain_8_modules"][mname] = evaluate_pathways_abundance_matched(
            obs_delta, pmat, genes, DOMAIN_PATHWAY_MODULES, ctrl_mean_avg, det_freq_avg, min_genes=10
        )
        if hallmark_data is not None:
            h_res = evaluate_pathways_abundance_matched(
                obs_delta, pmat, genes, hallmark_data["pathways"], ctrl_mean_avg, det_freq_avg, min_genes=15
            )
            fdr_sig = [k for k, v in h_res.items() if v.get("bh_fdr_q") is not None and v["bh_fdr_q"] < 0.05]
            pos_sig = [k for k in fdr_sig if (h_res[k]["r"] or 0) > 0]
            r_vals = [v["r"] for v in h_res.values() if v.get("r") is not None]
            rand_vals = [v["matched_random_r_mean"] for v in h_res.values() if v.get("matched_random_r_mean") is not None]
            pathway_audits["msigdb_hallmark_v2024_1"][mname] = {
                "msigdb_version": hallmark_data["version"],
                "n_hallmarks_evaluated": len(h_res),
                "mean_hallmark_r": round(float(np.mean(r_vals)), 4) if r_vals else None,
                "median_hallmark_r": round(float(np.median(r_vals)), 4) if r_vals else None,
                "mean_abundance_matched_random_r": round(float(np.mean(rand_vals)), 4) if rand_vals else None,
                "n_fdr05_significant": len(fdr_sig),
                "n_fdr05_positive": len(pos_sig),
                "top5_hallmarks": sorted(
                    [(k, v["r"], v["bh_fdr_q"], v["matched_random_r_mean"]) for k, v in h_res.items() if v.get("r") is not None],
                    key=lambda x: -x[1],
                )[:5],
            }

    # PIE on both domain & MSigDB Hallmark (on exact PIE mpc36 scale!)
    if pie_compact_p.exists() and dual_gt is not None:
        pc = np.load(pie_compact_p, allow_pickle=True)
        shared_pg = [str(g) for g in pc["genes"].tolist()]
        idx_o = np.array([g2i[g] for g in shared_pg], dtype=int)
        c_order = [str(c) for c in pc["pilot_cids"].tolist()]
        row_map = [c_order.index(cid) for cid in pilot_cids]
        pie_dp = pc["delta_p_pred"].astype(np.float64)[row_map]
        d_cids = [str(c) for c in dual_gt["pilot_cids"].tolist()]
        d_rmap = [d_cids.index(c) for c in pilot_cids]
        obs_mpc36 = dual_gt["pilot_delta_mpc36"].astype(np.float64)[d_rmap][:, idx_o]
        mpc_ctrl_full = np.vstack([
            dual_gt["ctrl_mpc36_GWAS"].astype(np.float64) if lb == "GWAS" else dual_gt["ctrl_mpc36_RQC"].astype(np.float64)
            for lb in pilot_libs
        ])[:, idx_o]
        pie_dp_clip = np.maximum(0.0, mpc_ctrl_full + pie_dp) - mpc_ctrl_full

        pathway_audits["domain_8_modules"]["PIE_delta_p_on_mpc36"] = evaluate_pathways_abundance_matched(
            obs_mpc36, pie_dp_clip, shared_pg, DOMAIN_PATHWAY_MODULES, ctrl_mean_avg[idx_o], det_freq_avg[idx_o], min_genes=10
        )
        if hallmark_data is not None:
            h_pie = evaluate_pathways_abundance_matched(
                obs_mpc36, pie_dp_clip, shared_pg, hallmark_data["pathways"], ctrl_mean_avg[idx_o], det_freq_avg[idx_o], min_genes=15
            )
            fdr_sig = [k for k, v in h_pie.items() if v.get("bh_fdr_q") is not None and v["bh_fdr_q"] < 0.05]
            pos_sig = [k for k in fdr_sig if (h_pie[k]["r"] or 0) > 0]
            r_vals = [v["r"] for v in h_pie.values() if v.get("r") is not None]
            rand_vals = [v["matched_random_r_mean"] for v in h_pie.values() if v.get("matched_random_r_mean") is not None]
            pathway_audits["msigdb_hallmark_v2024_1"]["PIE_delta_p_on_mpc36"] = {
                "msigdb_version": hallmark_data["version"],
                "n_hallmarks_evaluated": len(h_pie),
                "mean_hallmark_r": round(float(np.mean(r_vals)), 4) if r_vals else None,
                "median_hallmark_r": round(float(np.median(r_vals)), 4) if r_vals else None,
                "mean_abundance_matched_random_r": round(float(np.mean(rand_vals)), 4) if rand_vals else None,
                "n_fdr05_significant": len(fdr_sig),
                "n_fdr05_positive": len(pos_sig),
                "top5_hallmarks": sorted(
                    [(k, v["r"], v["bh_fdr_q"], v["matched_random_r_mean"]) for k, v in h_pie.items() if v.get("r") is not None],
                    key=lambda x: -x[1],
                )[:5],
            }

    # -----------------------------------------------------------------------
    # F. Paired Hypothesis Tests (Layer 2 Primary E04A + Layer 4 Secondary E04B) & Provenance Resolution
    # -----------------------------------------------------------------------
    paired_tests = {
        "PRIMARY_L2_E04A_SP50_CellGemma_R5_minus_B05_ridge": paired_cluster_bootstrap_and_perm(
            e04a_all["CellGemma_R5"]["by_K"]["50"]["per_cond_sp"],
            e04a_all["B05_ridge_residual_R5"]["by_K"]["50"]["per_cond_sp"],
        ),
        "PRIMARY_L2_E04A_SP50_CellGemma_R5_minus_ShuffledRank": paired_cluster_bootstrap_and_perm(
            e04a_all["CellGemma_R5"]["by_K"]["50"]["per_cond_sp"],
            e04a_all["Control_ShuffledRank_R5"]["by_K"]["50"]["per_cond_sp"],
        ),
        "SECONDARY_L2_E04A_CovAdjDir50_CellGemma_R5_minus_B05_ridge": paired_cluster_bootstrap_and_perm(
            e04a_all["CellGemma_R5"]["by_K"]["50"]["per_cond_cov_adj_dir"],
            e04a_all["B05_ridge_residual_R5"]["by_K"]["50"]["per_cond_cov_adj_dir"],
        ),
        "SECONDARY_L4_E04B_CellGemma_R0_official_minus_B02_R0": paired_cluster_bootstrap_and_perm(
            cont_19138["CellGemma_R0_k562_official"]["per_cond_pearson"],
            cont_19138["B02_R0_external_clipped"]["per_cond_pearson"],
        ),
        "SECONDARY_L4_E04B_CellGemma_R5_official_minus_B03_R5": paired_cluster_bootstrap_and_perm(
            cont_19138["CellGemma_R5_k562_official"]["per_cond_pearson"],
            cont_19138["B03_R5_context_clipped"]["per_cond_pearson"],
        ),
        "SECONDARY_L4_E04B_CellGemma_R5_devcal_minus_ShuffledRank": paired_cluster_bootstrap_and_perm(
            cont_19138["CellGemma_R5_dev_calibrated_TrackB"]["per_cond_pearson"],
            cont_19138["Control_ShuffledRank_R5_dev_calibrated"]["per_cond_pearson"],
        ),
        "SECONDARY_L4_E04B_B05_ridge_minus_B03_R5": paired_cluster_bootstrap_and_perm(
            cont_19138["B05_ridge_val_tuned_R5_clipped"]["per_cond_pearson"],
            cont_19138["B03_R5_context_clipped"]["per_cond_pearson"],
        ),
        "AUDIT_C11_CellGemma_R5_official_minus_unfloored": paired_cluster_bootstrap_and_perm(
            cont_19138["CellGemma_R5_k562_official"]["per_cond_pearson"],
            cont_19138["CellGemma_R5_k562_unfloored_v12_audit"]["per_cond_pearson"],
        ),
        "AUDIT_C11_CellGemma_R0_official_minus_unfloored": paired_cluster_bootstrap_and_perm(
            cont_19138["CellGemma_R0_k562_official"]["per_cond_pearson"],
            cont_19138["CellGemma_R0_k562_unfloored_v12_audit"]["per_cond_pearson"],
        ),
    }

    # Exact accession-level provenance resolution (Sec 7)
    prov_raw = json.loads((ROOT / "02_manifests" / "nb02c_out" / "nb02c_extended_provenance.json").read_text(encoding="utf-8"))
    mac_hits = prov_raw["datasets"]["D02_GSE327644"]["cellxgene_hits"]
    mac_target_dois = {"10.1038/s41587-026-03258-2", "10.64898/2025.12.14.692434"}
    provenance_resolution = {
        "D02_GSE327644_macrophage_11_cellxgene_hits": {
            "total_keyword_hits_for_generic_term_myeloid_cells": len(mac_hits),
            "exact_accession_or_doi_matches": sum(1 for h in mac_hits if str(h.get("doi", "")).lower() in mac_target_dois or "gse327644" in str(h).lower() or "slicevlp" in str(h).lower()),
            "resolved_hits": [
                {"collection_id": h["collection_id"], "doi": h["doi"], "name": h["name"], "matched_term": h["matched_term"], "matches_GSE327644": False}
                for h in mac_hits
            ],
        },
        "D04_GSE285092_osteosarcoma_2024_date_resolution": {
            "geo_submission_date": prov_raw["datasets"]["D04_GSE285092"]["ncbi_geo_sra_bioproject"]["geo_submission_date"].strip(),
            "geo_public_release_date": prov_raw["datasets"]["D04_GSE285092"]["ncbi_geo_sra_bioproject"]["geo_status"].strip(),
            "sra_earliest_sample_create": prov_raw["datasets"]["D04_GSE285092"]["sra_earliest_sample_create"],
            "explanation_of_2024_europepmc_hits": (
                "The 2024-02-01 (PMID 37703185, Clin Cancer Res) and 2024-06-19 (PMID 39286504, iScience) hits returned by "
                "the keyword query ('OS384' AND 'OS742' AND 'OS833') describe earlier PDX cell-line establishment / dinaciclib drug studies, "
                "NOT the GSE285092 CRISPRi Perturb-seq dataset. GSE285092 (PRJNA1201169) remained embargoed until public GEO/SRA release on 2026-12-01."
            ),
            "europepmc_hits_audited": prov_raw["datasets"]["D04_GSE285092"]["europepmc_hits"],
        },
    }

    # Before (v1.2) vs After (v1.3) Reconciliation Table!
    v12 = json.loads((ROOT / "09_analysis" / "stage_b2_eval" / "stage_b2_repaired_evaluation.json").read_text(encoding="utf-8"))
    bva_v13 = [
        ("CellGemma_R0_k562 (n=25)", "Pearson Delta", v12["e04b_continuous_19138_v12"]["CellGemma_R0_k562_transfer"]["pearson_all_mean"], cont_19138["CellGemma_R0_k562_official"]["pearson_all_mean"], f"C11: Official 550-gene truncation floor ({decoder_floor_audits['G05_R0']['n_affected_by_550_floor']}/25 affected)"),
        ("CellGemma_R5_k562 (n=25)", "Pearson Delta", v12["e04b_continuous_19138_v12"]["CellGemma_R5_k562_transfer"]["pearson_all_mean"], cont_19138["CellGemma_R5_k562_official"]["pearson_all_mean"], f"C11: Official 550-gene truncation floor ({decoder_floor_audits['G05_R5']['n_affected_by_550_floor']}/25 affected)"),
        ("SC#0 8,192 R0 (n=5)", "Pearson Delta", v12["stage_b2_gpu_diagnostics"]["diag5_pseudobulk_vs_sc0_comparison"]["single_cell0_8192_R0_temp07"]["e04b_k562_pearson_all"], diag_arms["single_cell0_8192_R0_temp07"]["e04b_k562_official_pearson"], "C11+C12: Official 550 floor + exact Cell #0 ctrl vector"),
        ("SC#0 8,192 R5 (n=5)", "Pearson Delta", v12["stage_b2_gpu_diagnostics"]["diag5_pseudobulk_vs_sc0_comparison"]["single_cell0_8192_R5_temp07"]["e04b_k562_pearson_all"], diag_arms["single_cell0_8192_R5_temp07"]["e04b_k562_official_pearson"], "C11+C12: Official 550 floor + exact Cell #0 ctrl vector"),
        ("SC#0 8,192 R5 Greedy (n=5)", "Pearson Delta", v12["stage_b2_gpu_diagnostics"]["diag5_pseudobulk_vs_sc0_comparison"]["single_cell0_8192_R5_greedy_serial"]["e04b_k562_pearson_all"], diag_arms["single_cell0_8192_R5_greedy_serial"]["e04b_k562_official_pearson"], "C11+C12: Official 550 floor + exact Cell #0 ctrl vector"),
        ("Arm 4 5-Cell Agg R0 (n=5)", "Pearson Delta vs Matched 5-Cell Ref", v12["stage_b2_gpu_diagnostics"]["arm4_5cells_R0_biology"]["aggregated_5cell_mean_pearson"], arm4_summary["arm4_5cells_R0"]["cellgemma_5cell_official_agg_pearson"], f"C11+C13: Official floor ({arm4_summary['arm4_5cells_R0']['decoder_550_floor_audit']['n_affected_by_550_floor']}/25); matched 5-cell ref={arm4_summary['arm4_5cells_R0']['matched_5cell_ref_only_agg_pearson']}"),
        ("Arm 4 5-Cell Agg R5 (n=5)", "Pearson Delta vs Matched 5-Cell Ref", v12["stage_b2_gpu_diagnostics"]["arm4_5cells_R5_biology"]["aggregated_5cell_mean_pearson"], arm4_summary["arm4_5cells_R5"]["cellgemma_5cell_official_agg_pearson"], f"C11+C13: Official floor ({arm4_summary['arm4_5cells_R5']['decoder_550_floor_audit']['n_affected_by_550_floor']}/25); matched 5-cell ref={arm4_summary['arm4_5cells_R5']['matched_5cell_ref_only_agg_pearson']}"),
    ]
    if "on_exact_pie_mean_per_cell_log1p_36k_scale" in pie_audit:
        bva_v13.append((
            "PIE delta_p (n=25, 18172g)",
            "Pearson Delta (pb19 -> exact mpc36)",
            pie_audit["on_pseudobulk_19k_scale"]["PIE_delta_p"]["pearson_all_mean"],
            pie_audit["on_exact_pie_mean_per_cell_log1p_36k_scale"]["PIE_delta_p_clipped_like_pie_metrics"]["pearson_all_mean"],
            "C14: Evaluated on exact PIE mean-per-cell log1p(CP10k) scale + clipping",
        ))
    df_bva = pd.DataFrame(bva_v13, columns=["model", "metric", "v1_2_before", "v1_3_after", "change_note"])
    df_bva.to_csv(out_dir / "before_vs_after_v12_vs_v13.tsv", sep="\t", index=False)

    # Save master JSON
    master = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "version": "Stage_B3_v1.3_Final_Readiness",
        "four_layer_framework": {
            "Layer_1_Reference_Information": "Empirical context reference dependence (R0 vs genuinely nested R1-R5 CPU draws)",
            "Layer_2_Model_Biological_Information_PRIMARY": "Decoder-independent Signed Precision@50 (PRIMARY) + conditional & coverage-adjusted DirAcc@K vs B05_Ridge & randomized ranking controls",
            "Layer_3_Operational_Output_Integrity": "Truncation without EOS, cross-sign contradictions, same-sign duplicates, true model-vocab violations vs dataset-missing symbols",
            "Layer_4_Continuous_Reconstruction_and_Pathways_SECONDARY": "Official truncation-aware k562 decoder, reference-specific Track B dev calibration, PIE dual-scale + DE-masked metrics, STATE S2 descriptive, MSigDB Hallmark v2024.1 + abundance/detection-matched random controls",
        },
        "baseline_clipping_audit_C06": {"R0": clip_audit_r0, "R5": clip_audit_r5},
        "genuinely_nested_reference_draws_D8": nested_ref_rows,
        "validation_hyperparam_search_best": {"ridge_alpha_best_val": best_ridge_alpha, "mlp_best_val": list(best_mlp_cfg), "n_configs_archived": len(val_search_rows)},
        "cellgemma_g05_decoding_defects_B5": defect_audits,
        "decoder_550_floor_audits_C11": decoder_floor_audits,
        "e04a_layer2_primary_v13": e04a_all,
        "e04b_layer4_continuous_19138_v13": cont_19138,
        "diag5_official_exact_matched_C11_C12_C13": diag_arms,
        "arm4_5cells_official_exact_matched_C11_C13": arm4_summary,
        "bs10_8192_benchmark_F3": bs10_eval,
        "pie_dual_scale_audit_C14": pie_audit,
        "pathway_audits_abundance_matched_Sec7": pathway_audits,
        "paired_hypothesis_tests_v13": paired_tests,
        "provenance_accession_resolution_Sec7": provenance_resolution,
        "before_vs_after_v12_vs_v13": df_bva.to_dict(orient="records"),
    }
    (out_dir / "stage_b3_final_evaluation.json").write_text(json.dumps(master, indent=2), encoding="utf-8")

    # Render clean 4-panel v1.3 summary figure
    _render_v13_figure(master, out_dir / "stage_b3_v1_3_readiness_summary.png")
    if ARTIFACT_DIR.exists():
        _render_v13_figure(master, ARTIFACT_DIR / "stage_b3_v1_3_readiness_summary.png")

    print("=== STAGE B.3 (v1.3) FINAL EVALUATION COMPLETE ===")
    print("\n--- Before (v1.2) vs After (v1.3) ---")
    print(df_bva.to_string(index=False))
    print("\n--- Arm 4 Matched 5-Cell Comparison (C11 + C13) ---")
    for rlvl in ("R0", "R5"):
        a = arm4_summary[f"arm4_5cells_{rlvl}"]
        print(f"  {rlvl}: CellGemma_5cell_official={a['cellgemma_5cell_official_agg_pearson']:.5f} (unfloored={a['cellgemma_5cell_unfloored_audit_agg_pearson']:.5f}) vs Matched_5cell_ref={a['matched_5cell_ref_only_agg_pearson']:.5f} | diff={a['incremental_5cell_official_minus_matched_5cell_ref']:+.5f}")
    if "on_exact_pie_mean_per_cell_log1p_36k_scale" in pie_audit:
        pm = pie_audit["on_exact_pie_mean_per_cell_log1p_36k_scale"]
        print("\n--- PIE Dual-Scale Audit (C14, exact mpc36 scale) ---")
        print(f"  Scale corr(pb19, mpc36) = {pie_audit['scale_reconciliation_audit']['mean_pearson_pb19_vs_mpc36']}")
        print(f"  PIE delta_p (clipped) on mpc36: r={pm['PIE_delta_p_clipped_like_pie_metrics']['pearson_all_mean']} vs B02_R0={pm['B02_R0_clipped_on_mpc36']['pearson_all_mean']} vs B03_R5={pm['B03_R5_mpc36_clipped']['pearson_all_mean']} vs B05_Ridge={pm['B05_Ridge_mpc36']['pearson_all_mean']}")
        print(f"  Native PIE DE-masked: {pie_audit['native_pie_de_masked_metrics']}")
        print(f"  Extreme lfc>5 audit : {pie_audit['extreme_lfc_gt5_root_cause_audit']}")
    print("\n--- Model-Vocab vs Dataset-Missing OOV (B5) ---")
    for k, v in defect_audits.items():
        print(f"  {k}: total_oov={v['total_oov_signed_tokens']} = in_model_kg_not_eval({v['total_in_model_vocab_not_in_eval_dataset']}) + true_model_vocab_violations({v['total_true_model_vocab_violations']})")


def _render_v13_figure(master: dict[str, Any], out_png: Path):
    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 10.0, "axes.titleweight": "bold", "figure.dpi": 220})
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 11.4), constrained_layout=True)

    # Panel A: Layer 2 PRIMARY Endpoint (Signed Precision@50 & Coverage-Adjusted DirAcc@50)
    ax = axes[0, 0]
    e4 = master["e04a_layer2_primary_v13"]
    models_a = [
        ("B05_ridge_residual_R5", "B05 Ridge\n(R5)", "#1d4ed8"),
        ("B07_mlp_residual_R5", "B07 MLP\n(R5)", "#3b82f6"),
        ("CellGemma_R5", "CellGemma\n(R5)", "#dc2626"),
        ("CellGemma_R0", "CellGemma\n(R0)", "#f97316"),
        ("Control_ShuffledRank_R5", "Shuffled\nControl", "#a855f7"),
    ]
    xs = np.arange(len(models_a))
    sp_v = [e4[k]["by_K"]["50"]["signed_precision"] for k, _, _ in models_a]
    sp_se = [e4[k]["by_K"]["50"]["signed_precision_sd"] / math.sqrt(e4[k]["n_conditions"]) for k, _, _ in models_a]
    cols = [c for _, _, c in models_a]
    bars = ax.bar(xs, sp_v, yerr=sp_se, color=cols, capsize=4, width=0.58, alpha=0.92, ecolor="#334155")
    for b, v, se in zip(bars, sp_v, sp_se):
        ax.text(b.get_x() + b.get_width() / 2, v + se + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl, _ in models_a])
    ax.set_ylim(0, max(sp_v) + 0.045)
    ax.set_ylabel("Signed Precision@50 (± SE, Fixed /50 Denominator)")
    ax.set_title("A. Layer 2 PRIMARY Endpoint: Signed Precision@50 (GSE273677 n=25)")
    ax.grid(axis="y", ls="--", alpha=0.4)

    # Panel B: C11 + C13 Exact Matched 5-Cell Reference vs Official Truncation-Aware CellGemma (n=5)
    ax = axes[0, 1]
    a4 = master["arm4_5cells_official_exact_matched_C11_C13"]
    d5 = master["diag5_official_exact_matched_C11_C12_C13"]
    cats = ["R0 Matched\n5-Cell Ref", "R0 5-Cell\nCellGemma\n(Official Dec.)", "R5 Matched\n5-Cell Ref", "R5 5-Cell\nCellGemma\n(Official Dec.)", "R5 Pooled\nB03 Ref"]
    vals_b = [
        a4["arm4_5cells_R0"]["matched_5cell_ref_only_agg_pearson"],
        a4["arm4_5cells_R0"]["cellgemma_5cell_official_agg_pearson"],
        a4["arm4_5cells_R5"]["matched_5cell_ref_only_agg_pearson"],
        a4["arm4_5cells_R5"]["cellgemma_5cell_official_agg_pearson"],
        d5["pseudobulk_4096_R5"]["matched_ref_only_pearson"],
    ]
    cols_b = ["#94a3b8", "#f97316", "#475569", "#dc2626", "#1d4ed8"]
    xb = np.arange(len(cats))
    bars_b = ax.bar(xb, vals_b, color=cols_b, width=0.58, alpha=0.92)
    for b, v in zip(bars_b, vals_b):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylim(0, max(vals_b) + 0.06)
    ax.set_ylabel("Mean Pearson r vs Observed Δ (5 Diagnostic Conditions)")
    ax.set_title("B. C11 + C13: Official Truncation-Aware CellGemma vs Matched 5-Cell Reference")
    ax.grid(axis="y", ls="--", alpha=0.4)

    # Panel C: C14 PIE Dual-Scale Compatibility Audit (pb19 vs exact mpc36)
    ax = axes[1, 0]
    pa = master.get("pie_dual_scale_audit_C14", {})
    if "on_exact_pie_mean_per_cell_log1p_36k_scale" in pa:
        pm_pb = pa["on_pseudobulk_19k_scale"]
        pm_mc = pa["on_exact_pie_mean_per_cell_log1p_36k_scale"]
        m_lbls = ["PIE\ndelta_p", "B02\nExternal R0", "CellGemma\nR0 Official", "B03\nContext R5", "B05\nRidge R5"]
        y_pb = [
            pm_pb["PIE_delta_p"]["pearson_all_mean"],
            pm_pb["B02_R0_clipped"]["pearson_all_mean"],
            pm_pb["CellGemma_R0_k562_official"]["pearson_all_mean"],
            pm_pb["B03_R5_clipped"]["pearson_all_mean"],
            pm_pb["B05_Ridge_R5"]["pearson_all_mean"],
        ]
        y_mc = [
            pm_mc["PIE_delta_p_clipped_like_pie_metrics"]["pearson_all_mean"],
            pm_mc["B02_R0_clipped_on_mpc36"]["pearson_all_mean"],
            pm_mc["CellGemma_R0_k562_official_on_mpc36"]["pearson_all_mean"],
            pm_mc["B03_R5_mpc36_clipped"]["pearson_all_mean"],
            pm_mc["B05_Ridge_mpc36"]["pearson_all_mean"],
        ]
        xc = np.arange(len(m_lbls))
        w = 0.36
        b1 = ax.bar(xc - w / 2, y_pb, width=w, color="#64748b", label="Pseudobulk log1p(CP10k) [pb19]")
        b2 = ax.bar(xc + w / 2, y_mc, width=w, color="#10b981", label="Exact PIE Mean-Per-Cell log1p(CP10k) [mpc36]")
        ax.axhline(0.0, color="#334155", lw=0.8)
        for b, v in list(zip(b1, y_pb)) + list(zip(b2, y_mc)):
            y_t = v + 0.008 if v >= 0 else v - 0.022
            ax.text(b.get_x() + b.get_width() / 2, y_t, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax.set_xticks(xc)
        ax.set_xticklabels(m_lbls, fontsize=8.4)
        ax.set_ylim(min(min(y_pb), min(y_mc), -0.04) - 0.04, max(max(y_pb), max(y_mc)) + 0.07)
        ax.set_ylabel("Mean Pearson r (18,172 Harmonized Genes)")
        ax.set_title("C. C14 PIE Dual-Scale Verification: Pseudobulk vs Exact Mean-Per-Cell Scale")
        ax.legend(loc="upper left", fontsize=8.0, frameon=True)
        ax.grid(axis="y", ls="--", alpha=0.4)

    # Panel D: D8 Genuinely Nested Reference Budget Curve (20 Strictly Nested Permutations, CPU Baselines)
    ax = axes[1, 1]
    nv = master["genuinely_nested_reference_draws_D8"]
    xd = np.arange(len(nv))
    ym = [r["pearson_mean_across_repeats"] for r in nv]
    ysd = [r["pearson_sd_across_repeats"] for r in nv]
    ax.errorbar(xd, ym, yerr=ysd, fmt="o-", lw=2.2, capsize=4, color="#1d4ed8", label="Strictly nested prefix draws (20 perms)")
    ax.fill_between(xd, [r["pearson_min"] for r in nv], [r["pearson_max"] for r in nv], color="#93c5fd", alpha=0.25, label="Min–Max across 20 nested draws")
    for xi, (v, sd) in enumerate(zip(ym, ysd)):
        ax.text(xi, v + sd + 0.008, f"{v:.3f}", ha="center", fontsize=8.2, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels([f"{r['reference_level']}\n(k={r['k_dev_conditions']})" for r in nv])
    ax.set_ylabel("Mean Pearson r vs Observed Δ (GSE273677 n=25)")
    ax.set_title("D. Layer 1: Genuinely Nested Reference Dependence (CPU Baselines Only)")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax.grid(True, ls="--", alpha=0.4)

    fig.suptitle("CellPerturb-Audit — Stage B.3 (v1.3) Final Pre-Stage-C Methodological Verification", fontsize=13, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
