"""Replicate-aware donor-level pseudobulk DE auditing (empirical-Bayes moderated t-test)."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import average_precision_score

from cellperturb_audit.core import bh_fdr, spearman_nan


def donor_moderated_t_de(
    obs_delta_replicates: np.ndarray,
    prior_df: float = 4.0,
    fdr_thresh: float = 0.05,
) -> dict[str, Any]:
    """Compute donor-level empirical-Bayes moderated one-sample t-test (Smyth 2004 approximation).

    Args:
        obs_delta_replicates: Array of shape (R, N, G) where R >= 2 biological replicates (donors).
    """
    arr = np.asarray(obs_delta_replicates, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] < 2:
        raise ValueError("obs_delta_replicates must have shape (R, N, G) with R >= 2")
    r_cnt, n_t, _ = arr.shape
    df_res = r_cnt - 1.0
    mean_d = arr.mean(axis=0)
    var_d = arr.var(axis=0, ddof=1)
    active = np.any(arr != 0.0, axis=0)
    nz_vars = var_d[active & (var_d > 0)]
    s0_sq = float(np.median(nz_vars)) if nz_vars.size > 0 else 0.0
    s_mod = np.sqrt((prior_df * s0_sq + df_res * var_d) / (prior_df + df_res))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_mod = np.where(active & (s_mod > 0), mean_d / (s_mod / np.sqrt(float(r_cnt))), 0.0)
    p_mod = 2.0 * student_t.sf(np.abs(t_mod), df=df_res + prior_df)
    p_mod = np.where(active, p_mod, 1.0)
    fdr_mod = np.ones_like(p_mod)
    for i in range(n_t):
        m = active[i]
        if m.any():
            fdr_mod[i, m] = np.array([1.0 if q is None else float(q) for q in bh_fdr(p_mod[i, m])])
    calls = (fdr_mod < fdr_thresh) & active
    return {
        "n_replicates": int(r_cnt),
        "prior_df": float(prior_df),
        "s0_sq_median_var": s0_sq,
        "p_mod": p_mod,
        "fdr_mod": fdr_mod,
        "calls": calls,
        "active": active,
    }


def audit_replicate_de(
    de_labels: np.ndarray,
    score_dict: dict[str, np.ndarray],
    obs_effect: np.ndarray | None = None,
    pred_effect: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate DE enrichment (AUPRC / prevalence) and conditional directional concordance."""
    y_mat = np.asarray(de_labels, dtype=bool)
    y_flat = y_mat.ravel().astype(int)
    n_pos = int(y_flat.sum())
    prev = float(y_flat.mean()) if y_flat.size else 0.0
    out: dict[str, Any] = {
        "n_positive_pairs": n_pos,
        "n_total_pairs": int(y_flat.size),
        "prevalence_pct": round(prev * 100.0, 4),
        "scores": {},
    }
    if 0 < n_pos < y_flat.size:
        for name, smat in score_dict.items():
            sc = np.nan_to_num(np.asarray(smat, dtype=np.float64).ravel(), nan=0.0)
            ap = float(average_precision_score(y_flat, sc))
            out["scores"][name] = {
                "auprc": round(ap, 6),
                "fold_enrichment": round(ap / max(prev, 1e-12), 2),
            }
    if obs_effect is not None and pred_effect is not None and n_pos >= 2:
        oe = np.asarray(obs_effect, dtype=np.float64).ravel()[y_mat.ravel()]
        pe = np.asarray(pred_effect, dtype=np.float64).ravel()[y_mat.ravel()]
        valid = np.isfinite(oe) & np.isfinite(pe) & (oe != 0.0) & (pe != 0.0)
        out["conditional_spearman_rho"] = round(spearman_nan(oe, pe), 4)
        out["direction_match_rate"] = round(float(np.mean(np.sign(oe[valid]) == np.sign(pe[valid]))), 4) if valid.any() else None
        out["obs_up_frac"] = round(float(np.mean(oe[valid] > 0)), 4) if valid.any() else None
        out["pred_down_frac"] = round(float(np.mean(pe[valid] < 0)), 4) if valid.any() else None
    return out
