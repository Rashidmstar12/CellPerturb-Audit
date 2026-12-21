"""CellPerturb-Audit Stage B.2 — Fully Repaired Production Evaluation Pipeline (v1.2).

Resolves ALL Stage B.1 evaluation defects (C03-C07, C09-C10, M01-M10, D1-D8):
  - C03: Single canonical signed-gene parser (`canonical_parser.py`) preserving exact emission order
         and applying one explicit conflict policy (`first_emitted_sign_wins` primary;
         `exclude_contradictory` sensitivity).
  - C04: Identical directional-accuracy denominators at K in {20, 50, 100, 500} across ALL models,
         paired with sign-preserving gene-label permutation null baselines (never assuming 50%).
  - C05: Identical Signed Precision@K denominator (`hits / K`) across ALL models + explicit
         `output_coverage_at_K` reporting.
  - C06: Effective clipped baseline `delta_ref_eff = max(0, ctrl + mu) - ctrl` used identically
         across reference baselines, Ridge, MLP, Arm E04A observed residuals, and Arm E04B.
  - C07: Reference-specific dev calibration (`dev_res_R5` for R5, `dev_res_R0` strictly in Track B
         ablation only; ZERO target calibration in Track A) + calibrated shuffled-rank controls.
  - C10: Mathematically undefined correlations (constant vectors) return `NaN` with explicit
         `n_valid` counts — zero silent `0.0` imputation.
  - M03-M09 & D8: Pathway bootstrap CIs + Monte Carlo p + BH-FDR + size-matched random gene-set
         controls; observed-sign knockdown match + trivial target-KD prior (`B08`); Top-100
         response-gene recovery naming; scale-matched PIE `lfc_pred` vs observed `log2FC` check;
         20-repeat nested `R1-R4` reference variability; SA01 excluding directly targeted gene;
         Monte Carlo sign-flip permutation terminology; endpoint- & cohort-specific power tables.
"""
from __future__ import annotations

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
from scipy.stats import norm, pearsonr, spearmanr, t as student_t
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "07_src" / "evaluation"))
from canonical_parser import ConflictPolicy, ParsedCellGemmaOutput, parse_cellgemma_output

ARTIFACT_DIR = ROOT / "09_analysis" / "phase0_artifacts"
CELLGEMMA_ID = "google/cellgemma-e4b"
CELLGEMMA_REV = "6212145e0131d3744171739ea5232afc6aaa7c76"

PATHWAY_MODULES: dict[str, list[str]] = {
    "BETA_CELL_INSULIN": [
        "INS", "IAPP", "PCSK1", "PCSK2", "SLC30A8", "ABCC8", "KCNJ11", "GCK", "PDX1",
        "NKX6-1", "MAFA", "NEUROD1", "PAX6", "CHGA", "CHGB", "SCG2", "CPE", "GLP1R",
        "SYT4", "VAMP2", "SNAP25", "SYP", "SCGN", "GAD2", "G6PC2",
    ],
    "RIBOSOME_RQC_TRANSLATION": [
        "RPL3", "RPL4", "RPL5", "RPL6", "RPL7", "RPL8", "RPL10", "RPL11", "RPL13", "RPL19",
        "RPL23", "RPLP0", "RPS2", "RPS3", "RPS6", "RPS8", "RPS12", "RPS18", "RPS27A",
        "EEF1A1", "EEF2", "EIF4A1", "EIF4E", "ABCE1", "NEMF", "LTN1", "HBS1L", "PELO", "EDF1", "ZNF598",
    ],
    "ER_STRESS_UPR": [
        "HSPA5", "DDIT3", "ATF4", "ATF6", "XBP1", "ERN1", "EIF2AK3", "HERPUD1", "DNAJB9",
        "PDIA4", "PDIA6", "CALR", "CANX", "HSP90B1", "SDF2L1", "MANF", "CRELD2", "EDEM1",
        "SEC61A1", "PPP1R15A", "TRIB3", "ASNS", "HYOU1",
    ],
    "OXPHOS_MITO": [
        "MT-CO1", "MT-CO2", "MT-CO3", "MT-ND1", "MT-ND2", "MT-ND4", "MT-ATP6", "MT-CYB",
        "NDUFA4", "NDUFB8", "COX4I1", "COX5A", "COX6C", "UQCRC1", "UQCRC2", "ATP5F1A",
        "ATP5F1B", "ATP5MC1", "CYCS", "SDHB", "VDAC1", "TOMM20",
    ],
    "GLYCOLYSIS_METAB": [
        "HK1", "HK2", "GPI", "PFKM", "PFKP", "ALDOA", "TPI1", "GAPDH", "PGK1", "PGAM1",
        "ENO1", "PKM", "LDHA", "SLC2A1", "SLC2A2", "PDK1", "PFKFB3", "G6PD", "TKT", "ALDOC",
    ],
    "MYC_CELL_CYCLE": [
        "MYC", "CDK1", "CDK2", "CDK4", "CCNA2", "CCNB1", "CCND1", "CCND3", "MKI67", "TOP2A",
        "PCNA", "MCM2", "MCM3", "MCM4", "MCM6", "BIRC5", "AURKA", "AURKB", "E2F1", "TYMS", "RRM2", "UBE2C",
    ],
    "IFN_INFLAMMATORY": [
        "STAT1", "STAT2", "IRF1", "IRF7", "ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1",
        "B2M", "HLA-A", "HLA-B", "HLA-C", "PSMB8", "PSMB9", "TAP1", "GBP1", "CXCL10", "NFKBIA", "TNFAIP3",
    ],
    "APOPTOSIS_P53": [
        "TP53", "CDKN1A", "MDM2", "BAX", "BBC3", "PMAIP1", "BCL2", "BCL2L1", "MCL1", "CASP3",
        "CASP8", "CASP9", "FAS", "GADD45A", "GADD45B", "BTG2", "SESN1", "SESN2", "TNFRSF10B", "BID", "APAF1",
    ],
}


# ---------------------------------------------------------------------------
# C10: Strictly NaN-preserving correlations (ZERO silent 0.0 imputation!)
# ---------------------------------------------------------------------------
def pearson_nan(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    r = float(pearsonr(a, b)[0])
    return r if np.isfinite(r) else float("nan")


def spearman_nan(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    r = float(spearmanr(a, b)[0])
    return r if np.isfinite(r) else float("nan")


def _nan_summary(vals: list[float]) -> tuple[float | None, float | None, int]:
    arr = np.asarray(vals, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    n_v = int(valid.size)
    if n_v == 0:
        return None, None, 0
    mean_v = round(float(np.mean(valid)), 5)
    sd_v = round(float(np.std(valid, ddof=1)), 5) if n_v > 1 else 0.0
    return mean_v, sd_v, n_v


def effective_clipped_reference(ctrl_mat: np.ndarray, ref_vec: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """C06: Effective reference shift accounting for non-negativity clipping B = max(0, C + mu)."""
    raw_sum = ctrl_mat + ref_vec[None, :]
    clipped_mask = raw_sum < 0.0
    base = np.maximum(0.0, raw_sum)
    delta_ref_eff = base - ctrl_mat
    diff = delta_ref_eff - ref_vec[None, :]
    audit = {
        "n_conditions": int(ctrl_mat.shape[0]),
        "n_genes": int(ctrl_mat.shape[1]),
        "mean_clipped_genes_per_condition": round(float(clipped_mask.sum(axis=1).mean()), 1),
        "frac_genes_clipped": round(float(clipped_mask.mean()), 5),
        "conditions_with_any_clipping": int((clipped_mask.sum(axis=1) > 0).sum()),
        "max_abs_clipping_shift": round(float(np.max(np.abs(diff))), 5),
        "mean_l2_clipping_shift": round(float(np.mean(np.linalg.norm(diff, axis=1))), 5),
    }
    return delta_ref_eff, audit


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.ones(m, dtype=np.float64)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = min(prev, pvals[idx] * m / (rank_rev + 1))
        q[idx] = val
        prev = val
    return [round(float(x), 5) for x in q]


def paired_mc_bootstrap_and_perm(
    a: list[float], b: list[float], n_boot: int = 5000, seed: int = 20261203
) -> dict[str, Any]:
    """Paired bootstrap 95% CI & Monte Carlo sign-flip permutation test (B=5,000), strictly dropping NaN pairs."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    valid = np.isfinite(aa) & np.isfinite(bb)
    n_total = int(len(aa))
    n_valid = int(valid.sum())
    if n_valid < 2:
        return {
            "n_total": n_total, "n_valid_pairs": n_valid, "test_type": "monte_carlo_sign_flip_permutation",
            "n_permutations": n_boot, "mean_a": None, "mean_b": None, "mean_diff": None,
            "paired_sd": None, "ci95_low": None, "ci95_high": None, "mc_perm_p_two_sided": None,
        }
    av, bv = aa[valid], bb[valid]
    d = av - bv
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_valid, size=(n_boot, n_valid))
    boot_means = d[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n_valid))
    perm_means = (signs * d[None, :]).mean(axis=1)
    p_val = float((np.sum(np.abs(perm_means) >= abs(mean_d) - 1e-15) + 1) / (n_boot + 1))
    return {
        "n_total": n_total,
        "n_valid_pairs": n_valid,
        "test_type": "monte_carlo_sign_flip_permutation",
        "n_permutations": int(n_boot),
        "mean_a": round(float(np.mean(av)), 5),
        "mean_b": round(float(np.mean(bv)), 5),
        "mean_diff": round(mean_d, 5),
        "paired_sd": round(sd_d, 5),
        "ci95_low": round(ci_lo, 5),
        "ci95_high": round(ci_hi, 5),
        "mc_perm_p_two_sided": round(p_val, 5),
    }


def compute_pds_l1(obs_mat: np.ndarray, pred_mat: np.ndarray) -> np.ndarray:
    n = obs_mat.shape[0]
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        dists = np.sum(np.abs(obs_mat - pred_mat[i : i + 1, :]), axis=1)
        d_self = dists[i]
        others = np.delete(dists, i)
        better = np.sum(others > d_self + 1e-12)
        ties = np.sum(np.abs(others - d_self) <= 1e-12)
        scores[i] = (better + 0.5 * ties) / max(n - 1, 1)
    return scores


# ---------------------------------------------------------------------------
# C04 & C05: Unified Arm E04A Residual Ranking Evaluation (Identical Denominators!)
# ---------------------------------------------------------------------------
def evaluate_e04a_unified(
    obs_res: np.ndarray,
    genes: list[str],
    ranked_signed_lists: list[list[tuple[str, int]]],
    ks: tuple[int, ...] = (20, 50, 100, 500),
    n_null_perms: int = 100,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Evaluate ANY model's residual ranking using IDENTICAL denominators (hits/K) and
    sign-preserving gene-label permutation nulls across K in {20, 50, 100, 500}.
    """
    g2i = {g: i for i, g in enumerate(genes)}
    n, G = obs_res.shape
    rng = np.random.default_rng(seed)

    by_k: dict[int, dict[str, list[float]]] = {
        K: {"sp": [], "ov": [], "cov": [], "dir": [], "dir_null": [], "dir_excess": []}
        for K in ks
    }
    dir_full_all: list[float] = []
    dir_full_null: list[float] = []
    rank_r_all: list[float] = []

    for i in range(n):
        r = obs_res[i]
        r_sgn = np.where(r > 0, 1, np.where(r < 0, -1, 0))
        seq = [(g, sgn) for g, sgn in ranked_signed_lists[i] if g in g2i]

        # Precompute observed top-K indices by |obs_res|
        obs_abs_ord = np.argsort(np.abs(r))[::-1]
        for K in ks:
            obs_topK = set(obs_abs_ord[:K].tolist())
            sub = seq[:K]
            # C05: ALWAYS divide Signed Precision@K and Unsigned Overlap@K by K!
            hits_signed = sum(1 for g, sgn in sub if g2i[g] in obs_topK and r_sgn[g2i[g]] == sgn)
            hits_unsigned = len(obs_topK & {g2i[g] for g, _ in sub})
            by_k[K]["sp"].append(hits_signed / float(K))
            by_k[K]["ov"].append(hits_unsigned / float(K))
            by_k[K]["cov"].append(len(sub) / float(K))

            # C04: Directional accuracy on top-K predicted residual genes (NaN if 0 predicted; sign-preserving null!)
            if len(sub) == 0:
                by_k[K]["dir"].append(float("nan"))
                by_k[K]["dir_null"].append(float("nan"))
                by_k[K]["dir_excess"].append(float("nan"))
            else:
                pred_idxs = np.array([g2i[g] for g, _ in sub], dtype=int)
                pred_sgns = np.array([sgn for _, sgn in sub], dtype=int)
                d_acc = float(np.mean(r_sgn[pred_idxs] == pred_sgns))
                # Sign-preserving permutation null: keep EXACT pred_sgns vector, sample random genes!
                rand_idx = rng.integers(0, G, size=(n_null_perms, len(sub)))
                null_acc = float(np.mean(r_sgn[rand_idx] == pred_sgns[None, :]))
                by_k[K]["dir"].append(d_acc)
                by_k[K]["dir_null"].append(null_acc)
                by_k[K]["dir_excess"].append(d_acc - null_acc)

        # Full predicted set directional accuracy (also paired with exact sign-preserving null!)
        if len(seq) == 0:
            dir_full_all.append(float("nan"))
            dir_full_null.append(float("nan"))
            rank_r_all.append(float("nan"))
        else:
            p_idx_all = np.array([g2i[g] for g, _ in seq], dtype=int)
            p_sgn_all = np.array([sgn for _, sgn in seq], dtype=int)
            dir_full_all.append(float(np.mean(r_sgn[p_idx_all] == p_sgn_all)))
            rand_all = rng.integers(0, G, size=(50, len(seq)))
            dir_full_null.append(float(np.mean(r_sgn[rand_all] == p_sgn_all[None, :])))

            score_vec = np.zeros(G, dtype=np.float64)
            for pos, (g, sgn) in enumerate(seq):
                score_vec[g2i[g]] = float(sgn) / math.log2(pos + 2.0)
            rank_r_all.append(pearson_nan(r, score_vec))

    out: dict[str, Any] = {"n_conditions": int(n), "by_K": {}}
    for K in ks:
        d_m, d_sd, d_nv = _nan_summary(by_k[K]["dir"])
        dn_m, _, _ = _nan_summary(by_k[K]["dir_null"])
        de_m, _, _ = _nan_summary(by_k[K]["dir_excess"])
        out["by_K"][str(K)] = {
            "signed_precision": round(float(np.mean(by_k[K]["sp"])), 5),
            "unsigned_overlap": round(float(np.mean(by_k[K]["ov"])), 5),
            "output_coverage": round(float(np.mean(by_k[K]["cov"])), 5),
            "directional_accuracy": d_m,
            "directional_accuracy_sd": d_sd,
            "sign_preserving_null_dir_acc": dn_m,
            "dir_acc_excess_over_null": de_m,
            "n_valid_dir": d_nv,
            "per_cond_sp": [round(x, 6) for x in by_k[K]["sp"]],
            "per_cond_dir": [round(x, 6) if np.isfinite(x) else None for x in by_k[K]["dir"]],
            "per_cond_dir_excess": [round(x, 6) if np.isfinite(x) else None for x in by_k[K]["dir_excess"]],
        }
    df_m, _, _ = _nan_summary(dir_full_all)
    dfn_m, _, _ = _nan_summary(dir_full_null)
    rr_m, _, rr_nv = _nan_summary(rank_r_all)
    out["full_predicted_dir_acc"] = df_m
    out["full_predicted_sign_preserving_null"] = dfn_m
    out["rank_score_pearson_all_genes"] = rr_m
    out["rank_score_n_valid"] = rr_nv
    return out


def continuous_residual_to_ranked_signed(pred_res: np.ndarray, genes: list[str], top_m: int = 1000) -> list[list[tuple[str, int]]]:
    """Convert continuous residual predictions into emission-ordered [(GENE, +1/-1), ...] for matched E04A."""
    out = []
    for i in range(pred_res.shape[0]):
        row = pred_res[i]
        ord_i = np.argsort(np.abs(row))[::-1][:top_m]
        seq = [(genes[int(j)], (+1 if row[int(j)] >= 0 else -1)) for j in ord_i if abs(row[int(j)]) > 1e-12]
        out.append(seq)
    return out


# ---------------------------------------------------------------------------
# Continuous Matrix Evaluation (C10 NaN, M03 Pathway FDR/Null, M04 KD Sign Match, M06 Naming, D8 SA01)
# ---------------------------------------------------------------------------
def evaluate_continuous_v12(
    obs_mat: np.ndarray,
    pred_mat: np.ndarray,
    genes: list[str],
    target_genes: list[str],
    compute_pathway_fdr: bool = True,
    seed: int = 20261203,
) -> dict[str, Any]:
    n, G = obs_mat.shape
    g2i = {g: i for i, g in enumerate(genes)}
    rng = np.random.default_rng(seed)

    r_all, r_sa01, rho_all, r_top500, rmse_all, auprc_top100, dir_top100 = [], [], [], [], [], [], []
    kd_obs_neg, kd_pred_neg, kd_sign_match, kd_total = 0, 0, 0, 0

    for i in range(n):
        o = obs_mat[i]
        p = pred_mat[i]
        r_all.append(pearson_nan(o, p))
        rho_all.append(spearman_nan(o, p))
        rmse_all.append(float(np.sqrt(np.mean((o - p) ** 2))))

        # D8 / SA01: exclude directly targeted gene!
        tg = target_genes[i].upper()
        if tg in g2i:
            ti = g2i[tg]
            mask_nt = np.ones(G, dtype=bool)
            mask_nt[ti] = False
            r_sa01.append(pearson_nan(o[mask_nt], p[mask_nt]))
            kd_total += 1
            if o[ti] < 0:
                kd_obs_neg += 1
            if p[ti] < 0:
                kd_pred_neg += 1
            if np.sign(p[ti]) == np.sign(o[ti]) and abs(o[ti]) > 1e-12:
                kd_sign_match += 1
        else:
            r_sa01.append(r_all[-1])

        t500 = np.argsort(np.abs(o))[::-1][: min(500, G)]
        r_top500.append(pearson_nan(o[t500], p[t500]))

        t100 = np.argsort(np.abs(o))[::-1][: min(100, G)]
        y_bin = np.zeros(G, dtype=np.int32)
        y_bin[t100] = 1
        if np.std(np.abs(p)) < 1e-12:
            auprc_top100.append(float(100.0 / G))
        else:
            auprc_top100.append(float(average_precision_score(y_bin, np.abs(p))))
        dir_top100.append(float(np.mean(np.sign(p[t100]) == np.sign(o[t100]))))

    pds = compute_pds_l1(obs_mat, pred_mat)

    # Pathway-level fidelity with M03: Bootstrap CIs, MC permutation p, BH-FDR, & size-matched random controls!
    mod_idxs = {m: [g2i[x] for x in gl if x in g2i] for m, gl in PATHWAY_MODULES.items()}
    mod_names = [m for m, idxs in mod_idxs.items() if len(idxs) >= 5]
    obs_pw = np.zeros((n, len(mod_names)), dtype=np.float64)
    pred_pw = np.zeros((n, len(mod_names)), dtype=np.float64)
    for j, m in enumerate(mod_names):
        obs_pw[:, j] = obs_mat[:, mod_idxs[m]].mean(axis=1)
        pred_pw[:, j] = pred_mat[:, mod_idxs[m]].mean(axis=1)

    pw_r_cond = [pearson_nan(obs_pw[i], pred_pw[i]) for i in range(n)]
    pw_dir_cond = [float(np.mean(np.sign(pred_pw[i]) == np.sign(obs_pw[i]))) for i in range(n)]

    mod_stats: dict[str, Any] = {}
    raw_pvals: list[float] = []
    valid_mod_keys: list[str] = []
    if compute_pathway_fdr and n >= 5:
        for j, m in enumerate(mod_names):
            ox, px = obs_pw[:, j], pred_pw[:, j]
            r_mod = pearson_nan(ox, px)
            if not np.isfinite(r_mod):
                mod_stats[m] = {"n_genes": len(mod_idxs[m]), "r": None, "ci95": None, "mc_p": None, "bh_fdr_q": None, "random_size_matched_r_mean": None}
                continue
            # Bootstrap CI across conditions
            b_rs = []
            for _ in range(1000):
                bi = rng.integers(0, n, size=n)
                br = pearson_nan(ox[bi], px[bi])
                if np.isfinite(br):
                    b_rs.append(br)
            ci = [round(float(np.percentile(b_rs, 2.5)), 4), round(float(np.percentile(b_rs, 97.5)), 4)] if len(b_rs) >= 20 else None
            # MC permutation p-value across condition order
            ge = 0
            for _ in range(2000):
                pr = pearson_nan(ox, px[rng.permutation(n)])
                if np.isfinite(pr) and abs(pr) >= abs(r_mod) - 1e-12:
                    ge += 1
            p_mc = float((ge + 1) / 2001)
            # Size-matched random gene-set control (50 random sets of identical gene count!)
            sz = len(mod_idxs[m])
            rnd_rs = []
            for _ in range(50):
                ri = rng.choice(G, size=sz, replace=False)
                rr = pearson_nan(obs_mat[:, ri].mean(axis=1), pred_mat[:, ri].mean(axis=1))
                if np.isfinite(rr):
                    rnd_rs.append(rr)
            mod_stats[m] = {
                "n_genes": sz,
                "r": round(r_mod, 4),
                "ci95": ci,
                "mc_p": round(p_mc, 5),
                "random_size_matched_r_mean": round(float(np.mean(rnd_rs)), 4) if rnd_rs else None,
                "random_size_matched_r_p95": round(float(np.percentile(rnd_rs, 95)), 4) if rnd_rs else None,
            }
            raw_pvals.append(p_mc)
            valid_mod_keys.append(m)
        qs = bh_fdr(raw_pvals)
        for mk, qv in zip(valid_mod_keys, qs):
            mod_stats[mk]["bh_fdr_q"] = qv

    rm, rsd, rnv = _nan_summary(r_all)
    rsa_m, _, _ = _nan_summary(r_sa01)
    rhom, _, rhonv = _nan_summary(rho_all)
    rt5m, _, _ = _nan_summary(r_top500)
    pwm, _, pwnv = _nan_summary(pw_r_cond)

    return {
        "n_conditions": int(n),
        "n_genes": int(G),
        "pearson_all_mean": rm,
        "pearson_all_sd": rsd,
        "pearson_n_valid": rnv,
        "pearson_sa01_excl_target_mean": rsa_m,
        "spearman_all_mean": rhom,
        "spearman_n_valid": rhonv,
        "pearson_top500_mean": rt5m,
        "rmse_mean": round(float(np.mean(rmse_all)), 5),
        "top100_response_recovery_auprc_mean": round(float(np.mean(auprc_top100)), 5),
        "top100_response_dir_acc_mean": round(float(np.mean(dir_top100)), 5),
        "pds_l1_mean": round(float(np.mean(pds)), 5),
        "target_obs_neg_rate": round(kd_obs_neg / max(kd_total, 1), 4),
        "target_pred_neg_rate": round(kd_pred_neg / max(kd_total, 1), 4),
        "target_obs_vs_pred_sign_match_rate": round(kd_sign_match / max(kd_total, 1), 4),
        "pathway_pearson_per_cond_mean": pwm,
        "pathway_n_valid": pwnv,
        "pathway_dir_acc_per_cond_mean": round(float(np.mean(pw_dir_cond)), 5),
        "pathway_module_fdr_audit": mod_stats,
        "per_cond_pearson": [round(x, 6) if np.isfinite(x) else None for x in r_all],
        "per_cond_sa01_pearson": [round(x, 6) if np.isfinite(x) else None for x in r_sa01],
        "per_cond_rmse": [round(x, 6) for x in rmse_all],
        "per_cond_pds": [round(float(x), 6) for x in pds],
    }


# ---------------------------------------------------------------------------
# Arm E04B Reconstructors Using Canonical Parser (C03, C06, C07)
# ---------------------------------------------------------------------------
def reconstruct_k562_canonical(
    parsed_list: list[ParsedCellGemmaOutput],
    genes: list[str],
    ctrl_mat: np.ndarray,
    ref_delta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Arm E04B Uncalibrated Transfer using canonical emission-order parsed output + clipped baseline."""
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

    cfg = json.loads(Path(hf_hub_download(CELLGEMMA_ID, "decoders/k562/config.json", revision=CELLGEMMA_REV)).read_text(encoding="utf-8"))
    dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    dec.load_state_dict(safetensors.torch.load_file(hf_hub_download(CELLGEMMA_ID, "decoders/k562/model.safetensors", revision=CELLGEMMA_REV)))
    dec.eval()

    g2i = {g: i for i, g in enumerate(genes)}
    n, G = ctrl_mat.shape
    pred_delta = np.zeros((n, G), dtype=np.float64)
    pred_res = np.zeros((n, G), dtype=np.float64)
    task_oh = [0.0] * 7 + [1.0]

    for i, parsed in enumerate(parsed_list):
        base = np.maximum(0.0, ctrl_mat[i] + ref_delta)
        up = [g for g in parsed.pred_up if g in g2i]
        dn = [g for g in parsed.pred_down if g in g2i]
        res = np.zeros(G, dtype=np.float64)
        if up or dn:
            feats, cvals, idxs = [], [], []
            for is_up, glist in ((1.0, up), (0.0, dn)):
                for rank, g in enumerate(glist):
                    idx = g2i[g]
                    feats.append([is_up, float(rank), float(len(up)), float(len(dn))] + task_oh)
                    cvals.append(float(base[idx]))
                    idxs.append(idx)
            with torch.no_grad():
                d_out = dec(torch.tensor(feats, dtype=torch.float32), torch.tensor(cvals, dtype=torch.float32)).numpy().flatten()
            res[idxs] = d_out
        pred_res[i] = res
        pred_delta[i] = (base + res) - ctrl_mat[i]
    return pred_delta, pred_res


def reconstruct_dev_calibrated_canonical(
    parsed_list: list[ParsedCellGemmaOutput],
    genes: list[str],
    delta_ref_eff: np.ndarray,
    dev_res_matched: np.ndarray,
    shuffle_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """C06 & C07: Reference-specific dev calibration using canonical parsed output (optionally shuffled-rank control)."""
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
            # Shuffled-rank control preserving exact (len(up), len(dn)) budget!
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
    pred_delta = delta_ref_eff + pred_res
    return pred_delta, pred_res


def paired_power_endpoint(sigma_d: float, endpoint_name: str, comparison: str, deltas: tuple[float, ...]) -> list[dict[str, Any]]:
    rows = []
    # Include both unadjusted alpha=0.05 and Bonferroni-adjusted alpha=0.0167 (3 primary contrasts) & 0.01!
    for alpha, alpha_lbl in [(0.05, "nominal_0.05"), (0.01667, "bonferroni_3_0.0167"), (0.01, "strict_0.01")]:
        for power in (0.80, 0.90):
            z_a = float(norm.ppf(1.0 - alpha / 2.0))
            z_b = float(norm.ppf(power))
            for delta in deltas:
                n_t = max(4, int(math.ceil(((z_a + z_b) * sigma_d / delta) ** 2)))
                for _ in range(10):
                    t_a = float(student_t.ppf(1.0 - alpha / 2.0, df=max(n_t - 1, 1)))
                    t_b = float(student_t.ppf(power, df=max(n_t - 1, 1)))
                    n_new = max(4, int(math.ceil(((t_a + t_b) * sigma_d / delta) ** 2)))
                    if n_new == n_t:
                        break
                    n_t = n_new
                for deff in (1.0, 1.25, 1.5):
                    rows.append({
                        "endpoint": endpoint_name,
                        "comparison": comparison,
                        "empirical_paired_sd_gse273677": round(sigma_d, 5),
                        "alpha_label": alpha_lbl,
                        "alpha_two_sided": alpha,
                        "target_power": power,
                        "min_effect_delta": delta,
                        "assumed_deff": deff,
                        "required_n": int(math.ceil(n_t * deff)),
                    })
    return rows


def summarize_decoding_defects(recs: list[dict[str, Any]], valid_genes: list[str], policy: ConflictPolicy = "first_emitted_sign_wins") -> tuple[list[ParsedCellGemmaOutput], dict[str, Any]]:
    parsed = [parse_cellgemma_output(r.get("raw_text", ""), valid_genes, conflict_policy=policy) for r in recs]
    n = max(len(recs), 1)
    summary = {
        "n_predictions": len(recs),
        "conflict_policy": policy,
        "eos_count": sum(1 for r in recs if r.get("hit_eos")),
        "eos_rate": round(sum(1 for r in recs if r.get("hit_eos")) / n, 4),
        "truncation_count": sum(1 for r in recs if r.get("truncated")),
        "truncation_rate": round(sum(1 for r in recs if r.get("truncated")) / n, 4),
        "mean_new_tokens": round(float(np.mean([r.get("new_tokens", 0) for r in recs])), 1),
        "predictions_with_contradictions": sum(1 for p in parsed if p.has_contradiction),
        "frac_with_contradictions": round(sum(1 for p in parsed if p.has_contradiction) / n, 4),
        "total_contradictory_gene_assignments": sum(p.n_cross_sign_contradictions for p in parsed),
        "mean_contradictions_per_pred": round(float(np.mean([p.n_cross_sign_contradictions for p in parsed])), 2),
        "total_same_sign_duplicates": sum(p.n_same_sign_duplicates for p in parsed),
        "total_oov_signed_tokens": sum(p.n_oov_signed_tokens for p in parsed),
        "total_bare_sign_tokens": sum(p.n_bare_sign_tokens for p in parsed),
        "total_invalid_nonsigned_tokens": sum(p.n_invalid_nonsigned_tokens for p in parsed),
        "mean_up_resolved": round(float(np.mean([len(p.pred_up) for p in parsed])), 1),
        "mean_down_resolved": round(float(np.mean([len(p.pred_down) for p in parsed])), 1),
    }
    return parsed, summary


def main():
    out_dir = ROOT / "09_analysis" / "stage_b2_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load GSE273677 ground truth & leakage-free references
    gt = np.load(ROOT / "09_analysis" / "pilot_gse273677" / "pilot_ground_truth_SEPARATE_gse273677.npz", allow_pickle=True)
    refs = np.load(ROOT / "05_references" / "pilot_references_gse273677.npz", allow_pickle=True)
    genes = [str(g) for g in gt["genes"].tolist()]
    pilot_cids = [str(c) for c in gt["pilot_cids"].tolist()]
    obs_delta = gt["obs_delta"].astype(np.float64)
    dev_cids = [str(c) for c in gt["dev_cids"].tolist()]
    dev_delta = gt["dev_delta"].astype(np.float64)
    g2i = {g: i for i, g in enumerate(genes)}

    ref_r0 = refs["ref_R0_external_crispri_mean"].astype(np.float64)
    ref_r5 = refs["ref_R5_target_dev_mean"].astype(np.float64)
    ctrl_gwas = refs["ctrl_GWAS"].astype(np.float64)
    ctrl_rqc = refs["ctrl_RQC"].astype(np.float64)

    pilot_libs = [c.split("::")[1] for c in pilot_cids]
    pilot_genes = [c.split("::")[2].upper() for c in pilot_cids]
    dev_libs = [c.split("::")[1] for c in dev_cids]
    dev_genes = [c.split("::")[2].upper() for c in dev_cids]
    pilot_ctrl = np.vstack([ctrl_gwas if lb == "GWAS" else ctrl_rqc for lb in pilot_libs])
    dev_ctrl = np.vstack([ctrl_gwas if lb == "GWAS" else ctrl_rqc for lb in dev_libs])

    # C06: Effective clipped baselines used IDENTICALLY across ALL models & arms!
    pilot_r0_eff, clip_audit_r0 = effective_clipped_reference(pilot_ctrl, ref_r0)
    pilot_r5_eff, clip_audit_r5 = effective_clipped_reference(pilot_ctrl, ref_r5)
    dev_r0_eff, _ = effective_clipped_reference(dev_ctrl, ref_r0)
    dev_r5_eff, _ = effective_clipped_reference(dev_ctrl, ref_r5)

    obs_res_r0 = obs_delta - pilot_r0_eff
    obs_res_r5 = obs_delta - pilot_r5_eff
    dev_res_r0 = dev_delta - dev_r0_eff
    dev_res_r5 = dev_delta - dev_r5_eff

    # 2. Fit strictly pre-perturbation 7-feature Ridge & MLP on clipped dev_res_r5 + trivial B08 target-KD prior (M05)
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

    ridge = Ridge(alpha=1.0).fit(X_dev, dev_res_r5)
    pred_b05_res = ridge.predict(X_pilot)
    pred_b05 = pilot_r5_eff + pred_b05_res

    mlp = MLPRegressor(hidden_layer_sizes=(32,), alpha=1.0, max_iter=500, random_state=42).fit(X_dev, dev_res_r5)
    pred_b07_res = mlp.predict(X_pilot)
    pred_b07 = pilot_r5_eff + pred_b07_res

    # M05: Trivial CRISPRi target-knockdown prior (median dev knockdown magnitude on perturbed gene only!)
    dev_kd_vals = [dev_delta[i, g2i[g]] for i, g in enumerate(dev_genes) if g in g2i]
    med_kd = float(np.median(dev_kd_vals)) if dev_kd_vals else -0.5
    pred_b08_only = np.zeros_like(obs_delta)
    for i, g in enumerate(pilot_genes):
        if g in g2i:
            pred_b08_only[i, g2i[g]] = med_kd
    pred_b08_r0 = pilot_r0_eff + pred_b08_only
    pred_b08_r5 = pilot_r5_eff + pred_b08_only

    # M09: 20-repeat nested reference sampling variability (R1..R4 from dev n=42)
    rng_m09 = np.random.default_rng(20261203)
    nested_ref_var = []
    for lvl, frac in [("R1", 0.05), ("R2", 0.10), ("R3", 0.25), ("R4", 0.50), ("R5", 1.00)]:
        k = max(1, int(round(frac * len(dev_cids))))
        n_rep = 1 if frac >= 1.0 else 20
        rep_means = []
        for _ in range(n_rep):
            sub_idx = np.arange(len(dev_cids)) if frac >= 1.0 else rng_m09.choice(len(dev_cids), size=k, replace=False)
            mu_sub = dev_delta[sub_idx].mean(axis=0)
            eff_sub, _ = effective_clipped_reference(pilot_ctrl, mu_sub)
            rs = [pearson_nan(obs_delta[i], eff_sub[i]) for i in range(len(pilot_cids))]
            rep_means.append(float(np.nanmean(rs)))
        nested_ref_var.append({
            "reference_level": lvl, "fraction_dev": frac, "k_dev_conditions": k, "n_repeats": n_rep,
            "pearson_mean_across_repeats": round(float(np.mean(rep_means)), 5),
            "pearson_sd_across_repeats": round(float(np.std(rep_means, ddof=1)), 5) if n_rep > 1 else 0.0,
            "pearson_min": round(float(np.min(rep_means)), 5), "pearson_max": round(float(np.max(rep_means)), 5),
        })

    # 3. Evaluate all baselines on identical 19,138-gene universe with C10 NaN & C06 clipped refs!
    cont_19138: dict[str, Any] = {
        "B01_zero_shift": evaluate_continuous_v12(obs_delta, np.zeros_like(obs_delta), genes, pilot_genes),
        "B02_R0_external_clipped": evaluate_continuous_v12(obs_delta, pilot_r0_eff, genes, pilot_genes),
        "B02_R0_external_unclipped_audit": evaluate_continuous_v12(obs_delta, np.tile(ref_r0, (len(pilot_cids), 1)), genes, pilot_genes, compute_pathway_fdr=False),
        "B08_target_kd_prior_only": evaluate_continuous_v12(obs_delta, pred_b08_only, genes, pilot_genes),
        "B08_R0_plus_target_kd_prior": evaluate_continuous_v12(obs_delta, pred_b08_r0, genes, pilot_genes),
        "B03_R5_context_clipped": evaluate_continuous_v12(obs_delta, pilot_r5_eff, genes, pilot_genes),
        "B03_R5_context_unclipped_audit": evaluate_continuous_v12(obs_delta, np.tile(ref_r5, (len(pilot_cids), 1)), genes, pilot_genes, compute_pathway_fdr=False),
        "B08_R5_plus_target_kd_prior": evaluate_continuous_v12(obs_delta, pred_b08_r5, genes, pilot_genes),
        "B05_ridge_val_tuned_R5_clipped": evaluate_continuous_v12(obs_delta, pred_b05, genes, pilot_genes),
        "B07_mlp_val_tuned_R5_clipped": evaluate_continuous_v12(obs_delta, pred_b07, genes, pilot_genes),
    }

    e04a_all: dict[str, Any] = {
        "B05_ridge_residual_R5": evaluate_e04a_unified(obs_res_r5, genes, continuous_residual_to_ranked_signed(pred_b05_res, genes)),
        "B07_mlp_residual_R5": evaluate_e04a_unified(obs_res_r5, genes, continuous_residual_to_ranked_signed(pred_b07_res, genes)),
    }

    # 4. Recalculate CellGemma G05 (n=25 x {R0, R5}) with Canonical Parser (BOTH conflict policies!)
    cg_raw = json.loads((ROOT / "08_predictions" / "raw" / "modal_cellgemma_g05_pilot25_raw.json").read_text(encoding="utf-8"))
    by_ref = {"R0_external_crispri_mean": {}, "R5_target_dev_mean": {}}
    for rec in cg_raw["predictions"]:
        by_ref[rec["reference_type"]][rec["condition_id"]] = rec
    recs_r0 = [by_ref["R0_external_crispri_mean"][cid] for cid in pilot_cids]
    recs_r5 = [by_ref["R5_target_dev_mean"][cid] for cid in pilot_cids]

    defect_audits = {}
    cg_mats_primary = {}
    for policy in ("first_emitted_sign_wins", "exclude_contradictory"):
        p_r0, aud_r0 = summarize_decoding_defects(recs_r0, genes, policy=policy)
        p_r5, aud_r5 = summarize_decoding_defects(recs_r5, genes, policy=policy)
        if policy == "first_emitted_sign_wins":
            defect_audits["G05_pilot25_R0_4096"] = aud_r0
            defect_audits["G05_pilot25_R5_4096"] = aud_r5
            suf = ""
        else:
            suf = "_excl_contra"

        e04a_all[f"CellGemma_R0{suf}"] = evaluate_e04a_unified(obs_res_r0, genes, [p.ordered_signed for p in p_r0])
        e04a_all[f"CellGemma_R5{suf}"] = evaluate_e04a_unified(obs_res_r5, genes, [p.ordered_signed for p in p_r5])

        # Arm E04B Uncalibrated k562 transfer (Track A R0 & Track B R5)
        d_r0_k, _ = reconstruct_k562_canonical(p_r0, genes, pilot_ctrl, ref_r0)
        d_r5_k, _ = reconstruct_k562_canonical(p_r5, genes, pilot_ctrl, ref_r5)
        cont_19138[f"CellGemma_R0_k562_transfer{suf}"] = evaluate_continuous_v12(obs_delta, d_r0_k, genes, pilot_genes)
        cont_19138[f"CellGemma_R5_k562_transfer{suf}"] = evaluate_continuous_v12(obs_delta, d_r5_k, genes, pilot_genes)

        # C07: Reference-specific dev calibration (Track B ONLY!) + Shuffled-Rank Controls!
        d_r5_cal, _ = reconstruct_dev_calibrated_canonical(p_r5, genes, pilot_r5_eff, dev_res_r5)
        d_r0_cal_abl, _ = reconstruct_dev_calibrated_canonical(p_r0, genes, pilot_r0_eff, dev_res_r0)
        cont_19138[f"CellGemma_R5_dev_calibrated_TrackB{suf}"] = evaluate_continuous_v12(obs_delta, d_r5_cal, genes, pilot_genes)
        cont_19138[f"CellGemma_R0_dev_calibrated_TrackB_ablation{suf}"] = evaluate_continuous_v12(obs_delta, d_r0_cal_abl, genes, pilot_genes)

        if policy == "first_emitted_sign_wins":
            cg_mats_primary["CellGemma_R0_k562"] = d_r0_k
            cg_mats_primary["CellGemma_R5_k562"] = d_r5_k
            cg_mats_primary["CellGemma_R5_devcal"] = d_r5_cal
            # Shuffled-rank control matching exact (n_up, n_down) budgets of CellGemma R5 & R0!
            shuf_r5_rs, shuf_r0_rs = [], []
            for s_i in range(10):
                ds5, _ = reconstruct_dev_calibrated_canonical(p_r5, genes, pilot_r5_eff, dev_res_r5, shuffle_seed=100 + s_i)
                ds0, _ = reconstruct_dev_calibrated_canonical(p_r0, genes, pilot_r0_eff, dev_res_r0, shuffle_seed=200 + s_i)
                if s_i == 0:
                    cont_19138["Control_ShuffledRank_R5_dev_calibrated"] = evaluate_continuous_v12(obs_delta, ds5, genes, pilot_genes)
                    cont_19138["Control_ShuffledRank_R0_dev_calibrated"] = evaluate_continuous_v12(obs_delta, ds0, genes, pilot_genes)
                    e04a_all["Control_ShuffledRank_R5"] = evaluate_e04a_unified(obs_res_r5, genes, continuous_residual_to_ranked_signed(ds5 - pilot_r5_eff, genes))
                shuf_r5_rs.append([pearson_nan(obs_delta[i], ds5[i]) for i in range(len(pilot_cids))])
                shuf_r0_rs.append([pearson_nan(obs_delta[i], ds0[i]) for i in range(len(pilot_cids))])
            cont_19138["Control_ShuffledRank_R5_dev_calibrated"]["pearson_mean_10seeds"] = round(float(np.nanmean(shuf_r5_rs)), 5)
            cont_19138["Control_ShuffledRank_R0_dev_calibrated"]["pearson_mean_10seeds"] = round(float(np.nanmean(shuf_r0_rs)), 5)

    # 5. PIE (NB17a) with M08 Scale Verification (delta_p_pred vs log1p shift AND lfc_pred vs true log2FC!)
    pie_path = ROOT / "08_predictions" / "raw" / "pie_nb17a_gse273677_pilot25.json"
    pie_compact_path = ROOT / "08_predictions" / "raw" / "pie_nb17a_gse273677_pilot25_compact.npz"
    pie_eval: dict[str, Any] = {}
    if pie_path.exists() or pie_compact_path.exists():
        if pie_path.exists():
            pie_raw = json.loads(pie_path.read_text(encoding="utf-8"))
            raw_pg = pie_raw["pie_genes"]
            if isinstance(raw_pg, dict):
                raw_pg = next(iter(raw_pg.values()))
            pie_genes = [str(g).upper() for g in raw_pg]
            p_g2i = {g: i for i, g in enumerate(pie_genes)}
            shared_pg = [g for g in genes if g in p_g2i]
            idx_o = np.array([g2i[g] for g in shared_pg], dtype=int)
            idx_p = np.array([p_g2i[g] for g in shared_pg], dtype=int)

            by_key = {}
            for rec in pie_raw["predictions"]:
                pert = str(rec["perturbation"]).upper()
                lib = "GWAS" if "GWAS" in str(rec["context"]).upper() else "RQC"
                by_key[(lib, pert)] = rec

            pie_dp = np.vstack([np.asarray(by_key[(lb, tg)]["delta_p_pred"], dtype=np.float64)[idx_p] for lb, tg in zip(pilot_libs, pilot_genes)])
            pie_lfc = np.vstack([np.asarray(by_key[(lb, tg)]["lfc_pred"], dtype=np.float64)[idx_p] for lb, tg in zip(pilot_libs, pilot_genes)])
            pie_pde = np.vstack([np.asarray(by_key[(lb, tg)]["p_de"], dtype=np.float64)[idx_p] for lb, tg in zip(pilot_libs, pilot_genes)])

            # Save compact float32 compressed .npz for Review Package v1.2 (enables full independent reproduction in ~3 MB!)
            np.savez_compressed(
                pie_compact_path,
                genes=np.array(shared_pg),
                pilot_cids=np.array(pilot_cids),
                delta_p_pred=pie_dp.astype(np.float32),
                lfc_pred=pie_lfc.astype(np.float32),
                p_de=pie_pde.astype(np.float32),
            )
        else:
            pc = np.load(pie_compact_path, allow_pickle=True)
            shared_pg = [str(g) for g in pc["genes"].tolist()]
            idx_o = np.array([g2i[g] for g in shared_pg], dtype=int)
            c_order = [str(c) for c in pc["pilot_cids"].tolist()]
            row_map = [c_order.index(cid) for cid in pilot_cids]
            pie_dp = pc["delta_p_pred"].astype(np.float64)[row_map]
            pie_lfc = pc["lfc_pred"].astype(np.float64)[row_map]
            pie_pde = pc["p_de"].astype(np.float64)[row_map]

        m_obs = obs_delta[:, idx_o]
        m_ctrl = pilot_ctrl[:, idx_o]
        # M08: Compute true experimental log2 fold change on CP10k linear scale for scale-matched lfc_pred check!
        eps_lfc = 1e-3
        lin_ctrl = np.maximum(np.expm1(m_ctrl), 0.0)
        lin_pert = np.maximum(np.expm1(np.maximum(m_ctrl + m_obs, 0.0)), 0.0)
        obs_log2fc = np.log2((lin_pert + eps_lfc) / (lin_ctrl + eps_lfc))

        pie_eval["n_shared_genes"] = len(shared_pg)
        pie_eval["scale_compatibility_audit_M08"] = {
            "delta_p_pred_scale": "mean change in log1p(CP10k) expression — DIRECTLY matches obs_delta",
            "lfc_pred_scale": "log2 fold change — NOT interchangeable with natural-log log1p(CP10k) obs_delta; evaluated separately against obs_log2fc",
            "obs_delta_range": [round(float(m_obs.min()), 4), round(float(m_obs.max()), 4)],
            "pie_delta_p_range": [round(float(pie_dp.min()), 4), round(float(pie_dp.max()), 4)],
            "obs_log2fc_range": [round(float(obs_log2fc.min()), 4), round(float(obs_log2fc.max()), 4)],
            "pie_lfc_pred_range": [round(float(pie_lfc.min()), 4), round(float(pie_lfc.max()), 4)],
            "pie_lfc_pred_frac_gt_5": round(float((pie_lfc > 5.0).mean()), 5),
        }
        pie_eval["PIE_delta_p_vs_obs_delta"] = evaluate_continuous_v12(m_obs, pie_dp, shared_pg, pilot_genes)
        pie_eval["PIE_lfc_vs_obs_log2fc_scale_matched"] = evaluate_continuous_v12(obs_log2fc, pie_lfc, shared_pg, pilot_genes)
        pie_eval["matched_B02_R0_clipped"] = evaluate_continuous_v12(m_obs, pilot_r0_eff[:, idx_o], shared_pg, pilot_genes)
        pie_eval["matched_B03_R5_clipped"] = evaluate_continuous_v12(m_obs, pilot_r5_eff[:, idx_o], shared_pg, pilot_genes)
        pie_eval["matched_CellGemma_R0_k562"] = evaluate_continuous_v12(m_obs, cg_mats_primary["CellGemma_R0_k562"][:, idx_o], shared_pg, pilot_genes)
        pie_eval["PIE_e04a_residual_vs_R0"] = evaluate_e04a_unified(obs_res_r0[:, idx_o], shared_pg, continuous_residual_to_ranked_signed(pie_dp - pilot_r0_eff[:, idx_o], shared_pg))
        pie_eval["paired_PIE_dp_minus_B02_R0"] = paired_mc_bootstrap_and_perm(
            pie_eval["PIE_delta_p_vs_obs_delta"]["per_cond_pearson"], pie_eval["matched_B02_R0_clipped"]["per_cond_pearson"]
        )

    # 6. STATE (NB18a) — explicitly labeled DESCRIPTIVE ONLY (n=3/25 supported, 22 UNSUPPORTED — M01/M02)
    state_path = ROOT / "08_predictions" / "raw" / "state_nb18a_gse273677_pilot.json"
    state_eval: dict[str, Any] = {"descriptive_caveat_M01_M02": "Only 3/25 GSE273677 pilot conditions supported (22 UNSUPPORTED); all STATE metrics are strictly descriptive, not inferential."}
    if state_path.exists():
        st_raw = json.loads(state_path.read_text(encoding="utf-8"))
        state_eval["vocabulary_audit"] = st_raw["vocabulary_audit"]
        for vk in ("st_se_replogle", "st_hvg_replogle"):
            v = st_raw[vk]
            v_genes = [str(g).upper() for g in v["var_names"]]
            vg2i = {g: i for i, g in enumerate(v_genes)}
            sh = [g for g in genes if g in vg2i]
            io, iv = np.array([g2i[g] for g in sh]), np.array([vg2i[g] for g in sh])
            mi = [i for i, tg in enumerate(pilot_genes) if tg in v["predicted_deltas"]]
            mp = np.vstack([np.asarray(v["predicted_deltas"][pilot_genes[i]]["delta"], dtype=np.float64)[iv] for i in mi])
            state_eval[vk] = {
                "n_supported": len(mi), "n_shared_genes": len(sh),
                "metrics": evaluate_continuous_v12(obs_delta[mi][:, io], mp, sh, [pilot_genes[i] for i in mi], compute_pathway_fdr=False),
                "matched_B02_R0_clipped": evaluate_continuous_v12(obs_delta[mi][:, io], pilot_r0_eff[mi][:, io], sh, [pilot_genes[i] for i in mi], compute_pathway_fdr=False),
                "matched_B03_R5_clipped": evaluate_continuous_v12(obs_delta[mi][:, io], pilot_r5_eff[mi][:, io], sh, [pilot_genes[i] for i in mi], compute_pathway_fdr=False),
            }

    # 7. Evaluate Stage B.2 Diagnostics (Part 1: Official 8192, Parity, Pseudobulk 8192, SC0 8192; Part 2: Arm 4 5-Cell 8192)
    b2_diag_eval: dict[str, Any] = {}
    p1_path = ROOT / "08_predictions" / "raw" / "stage_b2_part1_diag.json"
    if p1_path.exists():
        p1 = json.loads(p1_path.read_text(encoding="utf-8"))
        b2_diag_eval["part1_present"] = True
        b2_diag_eval["hardware"] = p1.get("hardware")
        b2_diag_eval["tokenizer_and_generation_audit"] = p1.get("tokenizer_and_generation_audit")
        b2_diag_eval["source_representation_audit"] = p1.get("source_representation_audit")
        b2_diag_eval["arm1_official_8192_summary"] = [
            {k: v for k, v in r.items() if k != "raw_text"} for r in p1.get("arm1_official_8192_serial", [])
        ]
        b2_diag_eval["arm2_serial_vs_batched_parity"] = [
            {k: v for k, v in r.items() if k not in ("serial_raw_text", "batched_raw_text")} for r in p1.get("arm2_serial_vs_batched_parity", [])
        ]
        # Score Arm 3 (Pseudobulk 8192) vs Stage B.1 (Pseudobulk 4096) vs Arm 5 (Single-Cell #0 8192) on the exact 5 diagnostic conditions!
        diag5_cids = [r["condition_id"] for r in p1["arm3_pseudobulk_8192"] if r["reference_level"] == "R5"]
        d5_idx = [pilot_cids.index(cid) for cid in diag5_cids]
        pb4096_r5 = [by_ref["R5_target_dev_mean"][cid] for cid in diag5_cids]
        pb4096_r0 = [by_ref["R0_external_crispri_mean"][cid] for cid in diag5_cids]
        pb8192_r5 = [r for r in p1["arm3_pseudobulk_8192"] if r["reference_level"] == "R5"]
        pb8192_r0 = [r for r in p1["arm3_pseudobulk_8192"] if r["reference_level"] == "R0"]
        sc0_r5_gr = [r for r in p1["arm5_single_cell_0_8192"] if str(r.get("arm", "")).startswith("single_cell_0_R5_greedy_8192")]
        sc0_r5_sp = [r for r in p1["arm5_single_cell_0_8192"] if str(r.get("arm", "")).startswith("single_cell_0_R5_temp07_8192")]
        sc0_r0_sp = [r for r in p1["arm5_single_cell_0_8192"] if str(r.get("arm", "")).startswith("single_cell_0_R0_temp07_8192")]

        diag_arms = {}
        for lbl, rlist, ref_lvl in [
            ("pseudobulk_4096_R0", pb4096_r0, "R0"),
            ("pseudobulk_4096_R5", pb4096_r5, "R5"),
            ("pseudobulk_8192_R0", pb8192_r0, "R0"),
            ("pseudobulk_8192_R5", pb8192_r5, "R5"),
            ("single_cell0_8192_R0_temp07", sc0_r0_sp, "R0"),
            ("single_cell0_8192_R5_temp07", sc0_r5_sp, "R5"),
            ("single_cell0_8192_R5_greedy_serial", sc0_r5_gr, "R5"),
        ]:
            if len(rlist) != len(d5_idx):
                continue
            parsed_d, def_d = summarize_decoding_defects(rlist, genes)
            ref_v = ref_r0 if ref_lvl == "R0" else ref_r5
            obs_r = obs_res_r0[d5_idx] if ref_lvl == "R0" else obs_res_r5[d5_idx]
            e4a_d = evaluate_e04a_unified(obs_r, genes, [p.ordered_signed for p in parsed_d])
            dk, _ = reconstruct_k562_canonical(parsed_d, genes, pilot_ctrl[d5_idx], ref_v)
            ck = evaluate_continuous_v12(obs_delta[d5_idx], dk, genes, [pilot_genes[i] for i in d5_idx], compute_pathway_fdr=False)
            diag_arms[lbl] = {
                "defects": def_d,
                "e04a_K50": {k: v for k, v in e4a_d["by_K"]["50"].items() if not k.startswith("per_cond")},
                "e04b_k562_pearson_all": ck["pearson_all_mean"],
                "e04b_k562_rmse": ck["rmse_mean"],
                "e04b_k562_pds": ck["pds_l1_mean"],
            }
        b2_diag_eval["diag5_pseudobulk_vs_sc0_comparison"] = diag_arms
        b2_diag_eval["diag5_matched_baselines"] = {
            "B02_R0_clipped_pearson": round(float(np.nanmean([cont_19138["B02_R0_external_clipped"]["per_cond_pearson"][i] for i in d5_idx])), 5),
            "B03_R5_clipped_pearson": round(float(np.nanmean([cont_19138["B03_R5_context_clipped"]["per_cond_pearson"][i] for i in d5_idx])), 5),
            "B05_ridge_clipped_pearson": round(float(np.nanmean([cont_19138["B05_ridge_val_tuned_R5_clipped"]["per_cond_pearson"][i] for i in d5_idx])), 5),
        }

    p2_path = ROOT / "08_predictions" / "raw" / "stage_b2_arm4_5cells_8192.json"
    cells_npz_path = ROOT / "08_predictions" / "raw" / "stage_b2_10_real_ntc_cells.npz"
    if p2_path.exists():
        p2 = json.loads(p2_path.read_text(encoding="utf-8"))
        b2_diag_eval["arm4_5cells_present"] = True
        b2_diag_eval["arm4_telemetry"] = {k: p2.get(k) for k in ("batch_size", "load_seconds", "total_loop_seconds", "mean_seconds_per_prediction", "n_predictions")}
        p2_r0 = [r for r in p2["predictions"] if r["reference_level"] == "R0"]
        p2_r5 = [r for r in p2["predictions"] if r["reference_level"] == "R5"]
        parsed_5c_r0, def_5c_r0 = summarize_decoding_defects(p2_r0, genes)
        parsed_5c_r5, def_5c_r5 = summarize_decoding_defects(p2_r5, genes)
        b2_diag_eval["arm4_5cells_R0_defects"] = def_5c_r0
        b2_diag_eval["arm4_5cells_R5_defects"] = def_5c_r5

        # Aggregate 5 single-cell predictions per condition -> mean reconstructed delta & compare against pseudobulk!
        cells_npz = np.load(cells_npz_path, allow_pickle=True) if cells_npz_path.exists() else None
        for rlvl, rlist, plist, ref_v in [("R0", p2_r0, parsed_5c_r0, ref_r0), ("R5", p2_r5, parsed_5c_r5, ref_r5)]:
            ctrl_rows = []
            for r in rlist:
                ck = f"{r['library']}_cell_{r['cell_slot']}"
                if cells_npz is not None and ck in cells_npz:
                    ctrl_rows.append(cells_npz[ck].astype(np.float64))
                else:
                    ctrl_rows.append(ctrl_gwas if r["library"] == "GWAS" else ctrl_rqc)
            d_each, _ = reconstruct_k562_canonical(plist, genes, np.vstack(ctrl_rows), ref_v)
            # Average the 5 individual-cell predicted deltas per condition (true pseudobulk-of-single-cell-predictions!)
            cond_order = sorted({r["condition_id"] for r in rlist})
            c_idx = [pilot_cids.index(c) for c in cond_order]
            agg_d = np.vstack([d_each[[j for j, r in enumerate(rlist) if r["condition_id"] == c]].mean(axis=0) for c in cond_order])
            ev_agg = evaluate_continuous_v12(obs_delta[c_idx], agg_d, genes, [pilot_genes[i] for i in c_idx], compute_pathway_fdr=False)
            # Also per-cell mean Pearson & Arm E04A
            per_cell_rs = [pearson_nan(obs_delta[pilot_cids.index(r["condition_id"])], d_each[j]) for j, r in enumerate(rlist)]
            obs_res_each = np.vstack([obs_delta[pilot_cids.index(r["condition_id"])] - (np.maximum(0.0, ctrl_rows[j] + ref_v) - ctrl_rows[j]) for j, r in enumerate(rlist)])
            e4a_each = evaluate_e04a_unified(obs_res_each, genes, [p.ordered_signed for p in plist])
            b2_diag_eval[f"arm4_5cells_{rlvl}_biology"] = {
                "mean_per_cell_pearson": _nan_summary(per_cell_rs)[0],
                "aggregated_5cell_mean_pearson": ev_agg["pearson_all_mean"],
                "aggregated_5cell_rmse": ev_agg["rmse_mean"],
                "aggregated_5cell_pds": ev_agg["pds_l1_mean"],
                "per_cell_e04a_K50": {k: v for k, v in e4a_each["by_K"]["50"].items() if not k.startswith("per_cond")},
            }

    # 8. Paired Hypothesis Tests (Both Arm E04B Continuous & Arm E04A Residual Ranking!) & Endpoint-Specific Power!
    paired_tests = {
        "E04B_B03_R5_minus_B02_R0_clipped": paired_mc_bootstrap_and_perm(
            cont_19138["B03_R5_context_clipped"]["per_cond_pearson"], cont_19138["B02_R0_external_clipped"]["per_cond_pearson"]
        ),
        "E04B_B05_ridge_minus_B03_R5_clipped": paired_mc_bootstrap_and_perm(
            cont_19138["B05_ridge_val_tuned_R5_clipped"]["per_cond_pearson"], cont_19138["B03_R5_context_clipped"]["per_cond_pearson"]
        ),
        "E04B_CellGemma_R0_k562_minus_B02_R0": paired_mc_bootstrap_and_perm(
            cont_19138["CellGemma_R0_k562_transfer"]["per_cond_pearson"], cont_19138["B02_R0_external_clipped"]["per_cond_pearson"]
        ),
        "E04B_CellGemma_R5_k562_minus_B03_R5": paired_mc_bootstrap_and_perm(
            cont_19138["CellGemma_R5_k562_transfer"]["per_cond_pearson"], cont_19138["B03_R5_context_clipped"]["per_cond_pearson"]
        ),
        "E04B_CellGemma_R5_devcal_minus_B03_R5": paired_mc_bootstrap_and_perm(
            cont_19138["CellGemma_R5_dev_calibrated_TrackB"]["per_cond_pearson"], cont_19138["B03_R5_context_clipped"]["per_cond_pearson"]
        ),
        "E04B_CellGemma_R5_devcal_minus_ShuffledRank": paired_mc_bootstrap_and_perm(
            cont_19138["CellGemma_R5_dev_calibrated_TrackB"]["per_cond_pearson"], cont_19138["Control_ShuffledRank_R5_dev_calibrated"]["per_cond_pearson"]
        ),
        "E04B_CellGemma_R5_devcal_minus_B05_ridge": paired_mc_bootstrap_and_perm(
            cont_19138["CellGemma_R5_dev_calibrated_TrackB"]["per_cond_pearson"], cont_19138["B05_ridge_val_tuned_R5_clipped"]["per_cond_pearson"]
        ),
        "E04A_SP50_CellGemma_R5_minus_B05_ridge": paired_mc_bootstrap_and_perm(
            e04a_all["CellGemma_R5"]["by_K"]["50"]["per_cond_sp"], e04a_all["B05_ridge_residual_R5"]["by_K"]["50"]["per_cond_sp"]
        ),
        "E04A_Dir50_CellGemma_R5_minus_B05_ridge": paired_mc_bootstrap_and_perm(
            e04a_all["CellGemma_R5"]["by_K"]["50"]["per_cond_dir"], e04a_all["B05_ridge_residual_R5"]["by_K"]["50"]["per_cond_dir"]
        ),
        "E04A_Dir50_CellGemma_R5_excess_over_null": paired_mc_bootstrap_and_perm(
            e04a_all["CellGemma_R5"]["by_K"]["50"]["per_cond_dir"], [x - e for x, e in zip(e04a_all["CellGemma_R5"]["by_K"]["50"]["per_cond_dir"], e04a_all["CellGemma_R5"]["by_K"]["50"]["per_cond_dir_excess"])]
        ),
    }

    # C09: Endpoint-specific power tables (BOTH Arm E04A SP@50 / Dir@50 AND Arm E04B Pearson Δ, with Bonferroni!)
    power_rows = []
    power_rows.extend(paired_power_endpoint(paired_tests["E04B_CellGemma_R0_k562_minus_B02_R0"]["paired_sd"], "Arm_E04B_Pearson_Delta", "CellGemma_R0 - B02_R0", (0.02, 0.03, 0.05)))
    power_rows.extend(paired_power_endpoint(paired_tests["E04B_CellGemma_R5_k562_minus_B03_R5"]["paired_sd"], "Arm_E04B_Pearson_Delta", "CellGemma_R5 - B03_R5", (0.02, 0.03, 0.05)))
    power_rows.extend(paired_power_endpoint(paired_tests["E04B_B05_ridge_minus_B03_R5_clipped"]["paired_sd"], "Arm_E04B_Pearson_Delta", "B05_ridge - B03_R5", (0.02, 0.03, 0.05)))
    if "paired_PIE_dp_minus_B02_R0" in pie_eval:
        power_rows.extend(paired_power_endpoint(pie_eval["paired_PIE_dp_minus_B02_R0"]["paired_sd"], "Arm_E04B_Pearson_Delta", "PIE_delta_p - B02_R0", (0.02, 0.03, 0.05)))
    power_rows.extend(paired_power_endpoint(paired_tests["E04A_SP50_CellGemma_R5_minus_B05_ridge"]["paired_sd"], "Arm_E04A_SignedPrec50", "CellGemma_R5 - B05_ridge", (0.02, 0.03, 0.05)))
    power_rows.extend(paired_power_endpoint(paired_tests["E04A_Dir50_CellGemma_R5_minus_B05_ridge"]["paired_sd"], "Arm_E04A_DirAcc50", "CellGemma_R5 - B05_ridge", (0.03, 0.05, 0.10)))

    # 9. Before-vs-After Metric Comparison Table (v1.1 vs v1.2!)
    v11_path = ROOT / "09_analysis" / "stage_b_eval" / "stage_b_multi_model_evaluation.json"
    bva_rows = []
    if v11_path.exists():
        v11 = json.loads(v11_path.read_text(encoding="utf-8"))
        v11_c = v11["gse273677_continuous_models_19138"]
        v11_e = v11["e04a_residual_ranking"]
        pairs_bva = [
            ("B01_zero_shift", "Pearson Delta", v11_c["B01_zero_shift"]["pearson_all_mean"], cont_19138["B01_zero_shift"]["pearson_all_mean"], "C10: NaN instead of silent 0.0"),
            ("B02_external_R0", "Pearson Delta", v11_c["B02_external_R0_crispri_mean"]["pearson_all_mean"], cont_19138["B02_R0_external_clipped"]["pearson_all_mean"], "C06: Clipped effective baseline"),
            ("B03_context_R5", "Pearson Delta", v11_c["B03_context_mean_R5"]["pearson_all_mean"], cont_19138["B03_R5_context_clipped"]["pearson_all_mean"], "C06: Clipped effective baseline"),
            ("B05_ridge_R5", "Pearson Delta", v11_c["B05_ridge_val_tuned_R5"]["pearson_all_mean"], cont_19138["B05_ridge_val_tuned_R5_clipped"]["pearson_all_mean"], "C06: Fit on clipped dev residuals"),
            ("CellGemma_R0_k562", "Pearson Delta", v11_c["CellGemma_R0_k562_transfer"]["pearson_all_mean"], cont_19138["CellGemma_R0_k562_transfer"]["pearson_all_mean"], "C03: Canonical emission-order parser"),
            ("CellGemma_R5_k562", "Pearson Delta", v11_c["CellGemma_R5_k562_transfer"]["pearson_all_mean"], cont_19138["CellGemma_R5_k562_transfer"]["pearson_all_mean"], "C03: Canonical emission-order parser"),
            ("CellGemma_R5_devcal", "Pearson Delta", v11_c["CellGemma_R5_dev_calibrated"]["pearson_all_mean"], cont_19138["CellGemma_R5_dev_calibrated_TrackB"]["pearson_all_mean"], "C03+C06+C07: Canonical + clipped R5 dev"),
            ("CellGemma_R0_devcal", "Pearson Delta", v11_c["CellGemma_R0_dev_calibrated"]["pearson_all_mean"], cont_19138["CellGemma_R0_dev_calibrated_TrackB_ablation"]["pearson_all_mean"], "C07: R0-specific dev res (Track B ablation)"),
            ("CellGemma_R5", "E04A DirAcc@50 vs v1.1 All-Genes", v11_e["CellGemma_R5"]["directional_accuracy_predicted_genes"], e04a_all["CellGemma_R5"]["by_K"]["50"]["directional_accuracy"], "C04: Matched top-50 denominator + null"),
            ("CellGemma_R5", "E04A SignedPrec@50", v11_e["CellGemma_R5"]["signed_precision_at_50"], e04a_all["CellGemma_R5"]["by_K"]["50"]["signed_precision"], "C03+C05+C06: hits/50 on clipped obs_res"),
            ("B05_ridge_R5", "E04A SignedPrec@50", v11_e["B05_ridge_residual_R5"]["signed_precision_at_50"], e04a_all["B05_ridge_residual_R5"]["by_K"]["50"]["signed_precision"], "C06: Clipped obs_res"),
            ("B05_ridge_R5", "E04A DirAcc@50", v11_e["B05_ridge_residual_R5"]["directional_accuracy_top50_pred"], e04a_all["B05_ridge_residual_R5"]["by_K"]["50"]["directional_accuracy"], "C04+C06: Clipped obs_res + null"),
        ]
        for mdl, met, old_v, new_v, note in pairs_bva:
            bva_rows.append({"model": mdl, "metric": met, "v1_1_before": old_v, "v1_2_after": new_v, "change_note": note})

    df_bva = pd.DataFrame(bva_rows)
    df_bva.to_csv(out_dir / "before_vs_after_v11_vs_v12.tsv", sep="\t", index=False)
    pd.DataFrame(power_rows).to_csv(out_dir / "endpoint_specific_power_table_v12.tsv", sep="\t", index=False)

    # 10. Save master JSON & render Figure v1.2
    master = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "version": "Stage_B2_v1.2_Repaired",
        "baseline_clipping_audit_C06": {"R0": clip_audit_r0, "R5": clip_audit_r5},
        "nested_reference_variability_M09": nested_ref_var,
        "cellgemma_g05_decoding_defects_C03": defect_audits,
        "e04a_unified_residual_ranking": e04a_all,
        "e04b_continuous_19138_v12": cont_19138,
        "pie_harmonized_v12": pie_eval,
        "state_descriptive_v12": state_eval,
        "stage_b2_gpu_diagnostics": b2_diag_eval,
        "paired_hypothesis_tests_v12": paired_tests,
        "before_vs_after_summary": bva_rows,
    }
    (out_dir / "stage_b2_repaired_evaluation.json").write_text(json.dumps(master, indent=2), encoding="utf-8")

    # Render clean 4-panel v1.2 diagnostic figure
    _render_v12_figure(master, out_dir / "phase0_v1_2_diagnostic_summary.png")
    if ARTIFACT_DIR.exists():
        _render_v12_figure(master, ARTIFACT_DIR / "phase0_v1_2_diagnostic_summary.png")

    print("=== STAGE B.2 REPAIRED EVALUATION v1.2 COMPLETE ===")
    print(f"Clipping Audit (C06): R0={clip_audit_r0['mean_clipped_genes_per_condition']} genes/cond ({clip_audit_r0['frac_genes_clipped']*100:.2f}%), R5={clip_audit_r5['mean_clipped_genes_per_condition']} genes/cond ({clip_audit_r5['frac_genes_clipped']*100:.2f}%)")
    print("\n--- Before vs After (v1.1 -> v1.2) ---")
    print(df_bva.to_string(index=False))
    print("\n--- Matched E04A at K=50 (Identical Denominator + Sign-Preserving Null!) ---")
    for k, v in e04a_all.items():
        k50 = v["by_K"]["50"]
        print(f"  {k:30s}: SP@50={k50['signed_precision']:.4f} | Cov@50={k50['output_coverage']:.2f} | Dir@50={k50['directional_accuracy']} (null={k50['sign_preserving_null_dir_acc']}, excess={k50['dir_acc_excess_over_null']})")
    print("\n--- Shuffled-Rank & Target-KD Controls (19,138g) ---")
    for k in ("B02_R0_external_clipped", "B08_R0_plus_target_kd_prior", "B03_R5_context_clipped", "B08_R5_plus_target_kd_prior", "CellGemma_R5_dev_calibrated_TrackB", "Control_ShuffledRank_R5_dev_calibrated", "CellGemma_R5_k562_transfer", "CellGemma_R5_k562_transfer_excl_contra", "B05_ridge_val_tuned_R5_clipped"):
        if k in cont_19138:
            c = cont_19138[k]
            print(f"  {k:40s}: r={c['pearson_all_mean']} (SA01={c['pearson_sa01_excl_target_mean']}) | RMSE={c['rmse_mean']:.4f} | KD_match={c['target_obs_vs_pred_sign_match_rate']:.2f}")
    if "PIE_lfc_vs_obs_log2fc_scale_matched" in pie_eval:
        pl = pie_eval["PIE_lfc_vs_obs_log2fc_scale_matched"]
        pd_m = pie_eval["PIE_delta_p_vs_obs_delta"]
        print(f"\n--- PIE Scale-Matched Audit (M08, {pie_eval['n_shared_genes']}g) ---")
        print(f"  PIE delta_p vs obs_delta : r={pd_m['pearson_all_mean']} | SA01={pd_m['pearson_sa01_excl_target_mean']} | KD_match={pd_m['target_obs_vs_pred_sign_match_rate']:.2f}")
        print(f"  PIE lfc_pred vs obs_log2FC: r={pl['pearson_all_mean']} | rho={pl['spearman_all_mean']} | RMSE={pl['rmse_mean']:.4f}")


def _render_v12_figure(master: dict[str, Any], out_png: Path):
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.2, "axes.titleweight": "bold", "figure.dpi": 220})
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.4), constrained_layout=True)

    # Panel A: Repaired v1.2 Continuous Models + Shuffled-Rank & Target-KD Controls (GSE273677 n=25)
    ax = axes[0, 0]
    cm = master["e04b_continuous_19138_v12"]
    items = [
        ("B02_R0_external_clipped", "B02 External R0 (clipped)", "#94a3b8"),
        ("B08_R0_plus_target_kd_prior", "B08 R0 + Target-KD Prior", "#64748b"),
        ("CellGemma_R0_k562_transfer", "CellGemma R0 (k562 dec.)", "#f97316"),
        ("B03_R5_context_clipped", "B03 Context R5 (clipped)", "#475569"),
        ("Control_ShuffledRank_R5_dev_calibrated", "Shuffled-Rank R5 Control", "#a855f7"),
        ("CellGemma_R5_k562_transfer", "CellGemma R5 (k562 dec.)", "#ea580c"),
        ("CellGemma_R5_dev_calibrated_TrackB", "CellGemma R5 (dev cal.)", "#dc2626"),
        ("B07_mlp_val_tuned_R5_clipped", "B07 Residual MLP (R5)", "#3b82f6"),
        ("B05_ridge_val_tuned_R5_clipped", "B05 Ridge Regression (R5)", "#1d4ed8"),
    ]
    lbls, vals, ses, cols = [], [], [], []
    for k, lbl, col in items:
        if k in cm and cm[k]["pearson_all_mean"] is not None:
            lbls.append(lbl)
            vals.append(cm[k]["pearson_all_mean"])
            ses.append((cm[k]["pearson_all_sd"] or 0.0) / math.sqrt(max(cm[k]["pearson_n_valid"], 1)))
            cols.append(col)
    if "PIE_delta_p_vs_obs_delta" in master.get("pie_harmonized_v12", {}):
        pm = master["pie_harmonized_v12"]["PIE_delta_p_vs_obs_delta"]
        lbls.insert(3, f"PIE Zero-Shot ({master['pie_harmonized_v12']['n_shared_genes']}g)")
        vals.insert(3, pm["pearson_all_mean"])
        ses.insert(3, (pm["pearson_all_sd"] or 0.0) / math.sqrt(max(pm["pearson_n_valid"], 1)))
        cols.insert(3, "#10b981")

    yp = np.arange(len(lbls))
    bars = ax.barh(yp, vals, xerr=ses, color=cols, alpha=0.9, height=0.65, capsize=3, ecolor="#334155")
    ax.set_yticks(yp)
    ax.set_yticklabels(lbls)
    ax.invert_yaxis()
    ax.axvline(0.0, color="#334155", lw=0.8)
    for b, v, se in zip(bars, vals, ses):
        x_t = (v + se + 0.010) if v >= 0 else (v + se + 0.025)
        ax.text(x_t, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=8.3, fontweight="bold")
    ax.set_xlim(min(-0.06, min(vals) - 0.05), max(v + s for v, s in zip(vals, ses)) + 0.09)
    ax.set_xlabel("Mean Pearson r vs Observed Δ (± SE, C06 Clipped Baseline)")
    ax.set_title("A. Repaired v1.2 Pilot Comparison (with Shuffled-Rank & KD Controls)")
    ax.grid(axis="x", ls="--", alpha=0.4)

    # Panel B: Matched-Denominator Arm E04A Residual Ranking (K=20, 50, 100, 500) + Sign-Preserving Null (C04/C05)
    ax = axes[0, 1]
    e4a = master["e04a_unified_residual_ranking"]
    ks_s = ["20", "50", "100", "500"]
    xs = np.arange(len(ks_s))
    for kname, lbl, col, mk in [
        ("B05_ridge_residual_R5", "B05 Ridge Residual (R5)", "#1d4ed8", "o-"),
        ("B07_mlp_residual_R5", "B07 MLP Residual (R5)", "#3b82f6", "s-"),
        ("CellGemma_R5", "CellGemma R5 (canonical)", "#dc2626", "^-"),
        ("CellGemma_R0", "CellGemma R0 (canonical)", "#f97316", "v-"),
    ]:
        if kname in e4a:
            ys = [e4a[kname]["by_K"][k]["directional_accuracy"] for k in ks_s]
            ax.plot(xs, ys, mk, lw=2, color=col, label=lbl)
    # Plot CellGemma R5 sign-preserving null
    null_ys = [e4a["CellGemma_R5"]["by_K"][k]["sign_preserving_null_dir_acc"] for k in ks_s]
    ax.plot(xs, null_ys, "--", lw=1.6, color="#64748b", label="Sign-preserving permutation null")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"Top-{k}" for k in ks_s])
    ax.set_ylim(0.35, 0.80)
    ax.set_ylabel("Matched-Denominator Directional Accuracy")
    ax.set_xlabel("Top-K Predicted Residual Genes (Identical Denominators)")
    ax.set_title("B. Arm E04A Matched Directional Accuracy vs Sign-Preserving Null")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax.grid(True, ls="--", alpha=0.4)

    # Panel C: Stage B.2 GPU Diagnostic (Pseudobulk 4096 vs 8192 vs Real Single-Cell 8192) OR M09 Nested Reference Curve
    ax = axes[1, 0]
    d5 = master.get("stage_b2_gpu_diagnostics", {}).get("diag5_pseudobulk_vs_sc0_comparison", {})
    if d5:
        d_keys = [
            ("pseudobulk_4096_R5", "Pseudobulk\n4,096 (R5)"),
            ("pseudobulk_8192_R5", "Pseudobulk\n8,192 (R5)"),
            ("single_cell0_8192_R5_temp07", "Real SC #0\n8,192 (t=0.7)"),
            ("single_cell0_8192_R5_greedy_serial", "Real SC #0\n8,192 (greedy)"),
        ]
        x_lbls, eos_v, contra_v, pear_v = [], [], [], []
        for dk, dl in d_keys:
            if dk in d5:
                x_lbls.append(dl)
                eos_v.append(d5[dk]["defects"]["eos_rate"] * 100.0)
                contra_v.append(d5[dk]["defects"]["frac_with_contradictions"] * 100.0)
                pear_v.append(d5[dk]["e04b_k562_pearson_all"] or 0.0)
        arm4_r5_def = master.get("stage_b2_gpu_diagnostics", {}).get("arm4_5cells_R5_defects")
        if arm4_r5_def:
            x_lbls.append("5-Cell Pool\n8,192 (n=25)")
            eos_v.append(arm4_r5_def["eos_rate"] * 100.0)
            contra_v.append(arm4_r5_def["frac_with_contradictions"] * 100.0)
        x = np.arange(len(x_lbls))
        w = 0.34
        ax.bar(x - w / 2, eos_v, width=w, color="#10b981", label="Clean EOS Termination (%)")
        ax.bar(x + w / 2, contra_v, width=w, color="#ef4444", label="Outputs w/ Contradictions (%)")
        ax.set_xticks(x)
        ax.set_xticklabels(x_lbls, fontsize=8.2)
        ax.set_ylim(0, 128)
        ax.set_ylabel("Percentage of Diagnostic Prompts (%)")
        ax.set_title("C. Stage B.2 CellGemma Diagnostic: Token Cap & Single-Cell vs Pseudobulk")
        ax.legend(loc="upper center", ncol=2, fontsize=8.0, frameon=True)
        ax.grid(axis="y", ls="--", alpha=0.4)
        for xi, (ev, cv) in enumerate(zip(eos_v, contra_v)):
            ax.text(xi - w / 2, ev + 2.5, f"{ev:.0f}%", ha="center", fontsize=8.0, fontweight="bold")
            ax.text(xi + w / 2, cv + 2.5, f"{cv:.0f}%", ha="center", fontsize=8.0, fontweight="bold")
    else:
        nv = master["nested_reference_variability_M09"]
        xs = np.arange(len(nv))
        ax.errorbar(xs, [r["pearson_mean_across_repeats"] for r in nv], yerr=[r["pearson_sd_across_repeats"] for r in nv], fmt="o-", lw=2, capsize=4, color="#2563eb")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{r['reference_level']}\n(k={r['k_dev_conditions']})" for r in nv])
        ax.set_ylabel("Mean Pearson r (± SD across 20 subsamples)")
        ax.set_title("C. Nested Reference Budget Variability (M09, 20 Repeats)")
        ax.grid(True, ls="--", alpha=0.4)

    # Panel D: Multi-Donor LODO T-Cell Validation (NB05e) OR Multi-Metric Control Convergence
    ax = axes[1, 1]
    lodo_p = ROOT / "09_analysis" / "cohort_gse314342_v12" / "gse314342_v12_lodo_4donor_val_baselines.tsv"
    if lodo_p.exists():
        ldf = pd.read_csv(lodo_p, sep="\t")
        donors = ["D1", "D2", "D3", "D4"]
        x = np.arange(len(donors))
        w = 0.26
        for off, mkey, mlbl, col in [
            (-w, "B02_R0_external_clipped", "B02 External R0", "#94a3b8"),
            (0.0, "B03_R5_train3donors_clipped", "B03 3-Donor Context R5", "#2563eb"),
            (w, "B04_same_pert_train3donors_to_heldout", "B04 Same-Pert 3-Donor->Heldout", "#0d9488"),
        ]:
            ys = [float(ldf[(ldf["held_out_donor"] == d) & (ldf["model_name"] == mkey)]["pearson_mean"].iloc[0]) for d in donors]
            ax.bar(x + off, ys, width=w, color=col, label=mlbl)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Held-Out {d}" for d in donors])
        ax.axhline(0.0, color="#334155", lw=0.8)
        ax.set_ylabel("Mean Validation Pearson r (10 Val Targets)")
        ax.set_title("D. GSE314342 32-Lane Multi-Donor LODO Baselines (All 4 Donors)")
        ax.legend(loc="upper right", fontsize=8.0)
        ax.grid(axis="y", ls="--", alpha=0.4)
    else:
        nv = master["nested_reference_variability_M09"]
        xs = np.arange(len(nv))
        ax.errorbar(xs, [r["pearson_mean_across_repeats"] for r in nv], yerr=[r["pearson_sd_across_repeats"] for r in nv], fmt="o-", lw=2, capsize=4, color="#2563eb")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{r['reference_level']}\n(k={r['k_dev_conditions']})" for r in nv])
        ax.set_ylabel("Mean Pearson r (± SD across 20 subsamples)")
        ax.set_title("D. Nested Reference Variability (GSE273677, 20 Repeats)")
        ax.grid(True, ls="--", alpha=0.4)

    fig.suptitle("CellPerturb-Audit — Stage B.2 (v1.2) Repaired Evaluation & Diagnostic Integrity", fontsize=13, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
