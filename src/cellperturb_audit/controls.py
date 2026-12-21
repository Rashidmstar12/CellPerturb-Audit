"""Reusable Stage A2 positive and negative framework validation controls (C1-C6)."""
from __future__ import annotations

from typing import Any

import numpy as np

from cellperturb_audit.core import (
    AuditDataset,
    pearson_nan,
    safe_sp_at_k,
    sp_at_k_from_signed_lists,
    standardize_residuals,
)


def _signed_list_from_vec(vec: np.ndarray, genes: list[str], k: int = 50) -> list[tuple[str, int]]:
    kk = min(k, len(genes))
    idx = np.argpartition(np.abs(vec), -kk)[-kk:]
    idx = idx[np.argsort(np.abs(vec[idx]))[::-1]]
    return [(genes[int(j)], 1 if vec[int(j)] >= 0 else -1) for j in idx]


def run_control_suite(
    dataset: AuditDataset,
    baseline_pred_res: np.ndarray | None = None,
    k: int = 50,
    n_shuffle_perms: int = 100,
    n_hvg_draws: int = 50,
    sd_floor: float = 1e-4,
    seed: int = 20261218,
) -> dict[str, Any]:
    """Run all 6 framework validation controls (C1-C6) on any AuditDataset.

    Controls:
      C1: Reference-only baseline (R_eff -> exact 0.00% residual SP@K)
      C2: Perturbation identity shuffling (tests target-independent SP@K inflation)
      C3: Synthetic residual injection (planted top-K and continuous alpha mixing dose-response)
      C4: Controlled sign reversal (oracle SP@K 1.00 -> 0.00 while unsigned overlap stays 1.00)
      C5: Controlled truncation (linear fixed-denominator SP@K scaling with length L)
      C6: Variance-matched HVG coin-flip random (exposes raw heteroscedastic inflation vs z-scored)
    """
    rng = np.random.default_rng(seed)
    r_eff, _ = dataset.clipped_reference()
    obs_delta = dataset.obs_delta
    obs_res = obs_delta - r_eff
    genes = dataset.genes
    n, g = obs_res.shape
    kk = min(k, g)

    # C1: Reference-only
    c1_r = [pearson_nan(obs_delta[i], r_eff[i]) for i in range(n)]
    c1_sp, _ = safe_sp_at_k(obs_res, np.zeros_like(obs_res), k=kk)

    # Standardized residuals if dev_residual_sd is available, else warn/fallback to dataset SD for synthetic check
    scale_sd = dataset.dev_residual_sd if dataset.dev_residual_sd is not None else np.maximum(obs_res.std(axis=0), sd_floor)
    obs_z, _ = standardize_residuals(obs_res, scale_sd, sd_floor)

    # C2: Identity shuffle (if baseline_pred_res supplied)
    c2: dict[str, Any] = {"skipped": baseline_pred_res is None or n < 2}
    if baseline_pred_res is not None and n >= 2:
        pred_r = np.asarray(baseline_pred_res, dtype=np.float64)
        base_raw, _ = safe_sp_at_k(obs_res, pred_r, k=kk)
        shuf_raw = [safe_sp_at_k(obs_res, pred_r[rng.permutation(n)], k=kk)[0] for _ in range(n_shuffle_perms)]
        c2 = {
            "skipped": False,
            "baseline_raw_sp": base_raw,
            "shuffled_mean_raw_sp": round(float(np.mean(shuf_raw)), 5),
            "pct_retained_under_shuffle": round(100.0 * float(np.mean(shuf_raw)) / max(base_raw, 1e-12), 2),
        }

    # C3: Synthetic residual injection (continuous mixing alpha=0->1 & planted top-M)
    noise = rng.normal(0.0, 1.0, size=obs_res.shape) * (scale_sd[None, :] + 1e-6)
    alpha_curve = []
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        mix = alpha * obs_res + (1.0 - alpha) * noise
        mix_z, _ = standardize_residuals(mix, scale_sd, sd_floor)
        alpha_curve.append({
            "alpha": alpha,
            "raw_sp": safe_sp_at_k(obs_res, mix, k=kk)[0],
            "zscored_sp": safe_sp_at_k(obs_z, mix_z, k=kk)[0],
        })

    # C4: Controlled sign reversal on oracle
    oracle_sp, _ = safe_sp_at_k(obs_res, obs_res, k=kk)
    rev_sp, _ = safe_sp_at_k(obs_res, -obs_res, k=kk)

    # C5: Controlled truncation on oracle signed lists
    oracle_lists = [_signed_list_from_vec(obs_res[i], genes, k=kk) for i in range(n)]
    trunc_curve = []
    for frac in (0.1, 0.2, 0.5, 1.0):
        length = max(1, int(round(kk * frac)))
        sp_l, _ = sp_at_k_from_signed_lists(obs_res, genes, [sl[:length] for sl in oracle_lists], k=kk)
        trunc_curve.append({"length": length, "expected_sp": round(length / float(kk), 5), "observed_sp": sp_l})

    # C6: Variance-matched random (top-K HVG coin-flip signs)
    hvg_idx = np.argsort(scale_sd)[::-1][:kk]
    hvg_raw, hvg_z = [], []
    uniform_chance = float(kk) / float(2 * g)
    for _ in range(n_hvg_draws):
        sgn = rng.choice(np.array([-1.0, 1.0]), size=(n, kk))
        tmp = np.zeros_like(obs_res)
        tmp[:, hvg_idx] = sgn * np.arange(kk, 0, -1, dtype=np.float64)[None, :]
        hvg_raw.append(safe_sp_at_k(obs_res, tmp, k=kk)[0])
        hvg_z.append(safe_sp_at_k(obs_z, tmp, k=kk)[0])

    raw_mean = float(np.mean(hvg_raw))
    z_mean = float(np.mean(hvg_z))

    return {
        "dataset": dataset.name,
        "top_k": kk,
        "used_leakage_free_dev_sd": dataset.dev_residual_sd is not None,
        "C1_reference_only": {
            "mean_pearson_r": round(float(np.nanmean(c1_r)), 5),
            "sp_at_k_raw": c1_sp,
            "passed": bool(c1_sp == 0.0),
        },
        "C2_identity_shuffle": c2,
        "C3_alpha_mixing_dose_response": {
            "curve": alpha_curve,
            "passed_monotonic_raw": bool(all(alpha_curve[i]["raw_sp"] <= alpha_curve[i + 1]["raw_sp"] for i in range(len(alpha_curve) - 1))),
            "passed_monotonic_z": bool(all(alpha_curve[i]["zscored_sp"] <= alpha_curve[i + 1]["zscored_sp"] for i in range(len(alpha_curve) - 1))),
        },
        "C4_sign_reversal": {
            "oracle_sp": oracle_sp,
            "reversed_sp": rev_sp,
            "passed": bool(oracle_sp >= 0.99 and rev_sp == 0.0),
        },
        "C5_truncation": {
            "curve": trunc_curve,
            "passed": bool(all(abs(r["observed_sp"] - r["expected_sp"]) < 1e-3 for r in trunc_curve)),
        },
        "C6_hvg_random_coinflip": {
            "uniform_chance_sp": round(uniform_chance, 6),
            "raw_sp_mean": round(raw_mean, 5),
            "raw_fold_over_uniform": round(raw_mean / max(uniform_chance, 1e-12), 2),
            "zscored_sp_mean": round(z_mean, 5),
            "zscored_fold_over_uniform": round(z_mean / max(uniform_chance, 1e-12), 2),
            "passed_variance_deconfounding": bool(z_mean < raw_mean or raw_mean <= 2.0 * uniform_chance),
        },
    }
