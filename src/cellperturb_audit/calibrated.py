"""Layer 4: Systema-style Centroid Accuracy (CA / PDS), DEG-weighted calibrated metrics, and DRF.

Implements:
  - Systema-style perturbation-centered Centroid Accuracy / Perturbation Discrimination Score
    (Viñas Torné et al., Nature Biotechnology 2026, doi:10.1038/s41587-025-02777-8)
    with exact tie-aware scoring so constant zero-residual baselines score exactly 0.50.
  - DEG-weighted calibrated metrics: Weighted MSE (WMSE), Weighted R^2_delta (wR2_delta),
    and Weighted Residual Cosine / Pearson (Miller, Wang & Camillo, Nature Biotechnology Oct 2026,
    doi:10.1038/s41587-026-03307-w).
  - Dynamic Range Fraction (DRF) and Model Recovery Fraction anchored to either empirical
    biological-replicate positive controls (e.g., cross-donor LODO) or interpolated-duplicate
    positive controls.
"""
from __future__ import annotations

from typing import Any, Literal

import numpy as np

from cellperturb_audit.core import pearson_nan, standardize_residuals

DistanceMetric = Literal["l1", "l2", "cosine"]


def _pairwise_distance(pred: np.ndarray, obs: np.ndarray, metric: DistanceMetric) -> np.ndarray:
    """Compute (N, N) pairwise distance matrix D[i, j] = d(pred[i], obs[j])."""
    n = pred.shape[0]
    if metric == "l2":
        p2 = np.sum(pred * pred, axis=1, keepdims=True)
        o2 = np.sum(obs * obs, axis=1, keepdims=True).T
        d2 = np.maximum(p2 + o2 - 2.0 * (pred @ obs.T), 0.0)
        return np.sqrt(d2)
    elif metric == "l1":
        from scipy.spatial.distance import cdist

        # Fast C-backed cityblock distance (no N*N*G float64 temporary allocations)
        return cdist(pred, obs, metric="cityblock")
    elif metric == "cosine":
        pn = np.linalg.norm(pred, axis=1, keepdims=True)
        on = np.linalg.norm(obs, axis=1, keepdims=True)
        p_zero = (pn[:, 0] <= 1e-12)
        o_zero = (on[:, 0] <= 1e-12)
        p_unit = np.where(pn > 1e-12, pred / np.maximum(pn, 1e-12), 0.0)
        o_unit = np.where(on > 1e-12, obs / np.maximum(on, 1e-12), 0.0)
        sim = np.clip(p_unit @ o_unit.T, -1.0, 1.0)
        dist = 1.0 - sim
        # Constant zero predictions have equal distance (1.0) to every non-zero observed profile
        if np.any(p_zero):
            dist[p_zero, :] = 1.0
        if np.any(o_zero):
            dist[:, o_zero] = 1.0
        return dist
    else:
        raise ValueError(f"Unsupported metric: {metric!r}")


def centroid_accuracy_from_distance(
    dist: np.ndarray,
    is_zero_pred: np.ndarray | None = None,
    tie_tol: float = 1e-12,
) -> tuple[float, np.ndarray]:
    """Compute tie-aware Systema Centroid Accuracy (CA / PDS) directly from a precomputed (N, N) distance matrix.

    Allows O(1)-matvec permutation shuffling via `dist[perm, :]` since D(pred[perm], obs) == D(pred, obs)[perm, :].
    """
    n = dist.shape[0]
    if n < 2:
        return float("nan"), np.full(n, np.nan, dtype=np.float64)
    zero_mask = np.zeros(n, dtype=bool) if is_zero_pred is None else np.asarray(is_zero_pred, dtype=bool)
    diag = np.diag(dist)[:, None]
    diff = dist - diag
    wins = np.sum(diff > tie_tol, axis=1)
    # Exclude diagonal self-tie (|diff_ii| == 0 <= tie_tol)
    ties = np.sum(np.abs(diff) <= tie_tol, axis=1) - 1
    scores = (wins + 0.5 * ties) / float(n - 1)
    if np.any(zero_mask):
        scores[zero_mask] = 0.5
    return float(np.mean(scores)), scores


def centroid_accuracy(
    obs_res: np.ndarray,
    pred_res: np.ndarray,
    metric: DistanceMetric = "l2",
    tie_tol: float = 1e-12,
) -> tuple[float, np.ndarray]:
    """Systema-style tie-aware Centroid Accuracy (CA / PDS) across N perturbations.

    CA_p = (1 / (N - 1)) * sum_{u != p} [ I(d(pred_p, obs_p) < d(pred_p, obs_u))
                                         + 0.5 * I(|d(pred_p, obs_p) - d(pred_p, obs_u)| <= tie_tol) ]

    Guarantees:
      - Oracle (pred == obs with distinct perturbations): CA == 1.0
      - Uninformative constant prediction (e.g., R5 zero residual under cosine): CA == 0.5
    """
    obs = np.asarray(obs_res, dtype=np.float64)
    pred = np.asarray(pred_res, dtype=np.float64)
    n = obs.shape[0]
    if n < 2:
        return float("nan"), np.full(n, np.nan, dtype=np.float64)
    dist = _pairwise_distance(pred, obs, metric=metric)
    # Under constant zero prediction with L1/L2, d(0, obs_p) != d(0, obs_u) strictly by norm
    # (which reflects observed magnitude rather than discrimination). Handle exact zero pred rows explicitly.
    is_zero_pred = np.linalg.norm(pred, axis=1) <= tie_tol
    return centroid_accuracy_from_distance(dist, is_zero_pred=is_zero_pred, tie_tol=tie_tol)


def weighted_mse(
    obs_res: np.ndarray,
    pred_res: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Per-condition and mean gene-weighted MSE on residuals (lower is better)."""
    obs = np.asarray(obs_res, dtype=np.float64)
    pred = np.asarray(pred_res, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim == 1:
        w = np.broadcast_to(w[None, :], obs.shape)
    w_sum = np.maximum(np.sum(w, axis=1), 1e-12)
    per = np.sum(w * ((obs - pred) ** 2), axis=1) / w_sum
    return float(np.mean(per)), per


def weighted_delta_r2(
    obs_res: np.ndarray,
    pred_res: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Weighted R^2_delta relative to the zero-residual reference baseline (R5 = 0.0, oracle = 1.0)."""
    obs = np.asarray(obs_res, dtype=np.float64)
    pred = np.asarray(pred_res, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim == 1:
        w = np.broadcast_to(w[None, :], obs.shape)
    num = np.sum(w * ((obs - pred) ** 2), axis=1)
    den = np.sum(w * (obs ** 2), axis=1)
    per = np.where(den > 1e-12, 1.0 - (num / np.maximum(den, 1e-12)), np.nan)
    return float(np.nanmean(per)), per


def weighted_residual_cosine(
    obs_res: np.ndarray,
    pred_res: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Weighted cosine similarity between observed and predicted residuals."""
    obs = np.asarray(obs_res, dtype=np.float64)
    pred = np.asarray(pred_res, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim == 1:
        w = np.broadcast_to(w[None, :], obs.shape)
    sw = np.sqrt(np.maximum(w, 0.0))
    ow = obs * sw
    pw = pred * sw
    num = np.sum(ow * pw, axis=1)
    den = np.linalg.norm(ow, axis=1) * np.linalg.norm(pw, axis=1)
    per = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
    return float(np.mean(per)), per


def interpolated_duplicate_prediction(
    obs_res: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Construct Miller et al. (Nat Biotechnol Oct 2026) interpolated-duplicate positive control.

    Blends the observed response (weight alpha_pg) with the reference baseline (residual 0)
    using normalized gene-level signal weights alpha_pg in [0, 1].
    """
    obs = np.asarray(obs_res, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim == 1:
        w = np.broadcast_to(w[None, :], obs.shape)
    w_max = np.maximum(np.max(w, axis=1, keepdims=True), 1e-12)
    alpha = np.clip(w / w_max, 0.0, 1.0)
    return alpha * obs


def dynamic_range_fraction(
    score_pos: float,
    score_neg: float,
    score_ideal: float,
) -> float:
    """Compute DRF = (M_pos - M_neg) / (M_ideal - M_neg) measuring metric dynamic range."""
    denom = float(score_ideal) - float(score_neg)
    if abs(denom) <= 1e-12:
        return float("nan")
    return float((float(score_pos) - float(score_neg)) / denom)


def model_recovery_fraction(
    score_model: float,
    score_neg: float,
    score_pos: float,
) -> float:
    """Compute normalized recovery fraction = (M_model - M_neg) / (M_pos - M_neg).

    Returns NaN when the positive control does not exceed the negative baseline
    (score_pos <= score_neg), preventing sign-inverted recovery percentages.
    """
    denom = float(score_pos) - float(score_neg)
    if denom <= 1e-12:
        return float("nan")
    return float((float(score_model) - float(score_neg)) / denom)


def audit_calibrated_metrics(
    obs_res: np.ndarray,
    pred_res: np.ndarray,
    dev_residual_sd: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    pos_control_res: np.ndarray | None = None,
    sd_floor: float = 1e-4,
    n_shuffle_perms: int = 100,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Run Systema Centroid Accuracy (raw & z-scored) and DEG-weighted calibrated metrics + DRF."""
    obs = np.asarray(obs_res, dtype=np.float64)
    pred = np.asarray(pred_res, dtype=np.float64)
    n = obs.shape[0]
    rng = np.random.default_rng(seed)

    out: dict[str, Any] = {"n_conditions": n}
    if n >= 2:
        for m in ("l1", "l2", "cosine"):
            ca_raw, _ = centroid_accuracy(obs, pred, metric=m)
            out[f"ca_{m}_raw"] = round(ca_raw, 5)
        dist_l2 = _pairwise_distance(pred, obs, metric="l2")
        zp_l2 = np.linalg.norm(pred, axis=1) <= 1e-12
        shuf_l2 = [
            centroid_accuracy_from_distance(dist_l2[p], is_zero_pred=zp_l2[p])[0]
            for p in (rng.permutation(n) for _ in range(n_shuffle_perms))
        ]
        out["ca_l2_raw_shuffle_null"] = round(float(np.mean(shuf_l2)), 5)

        if dev_residual_sd is not None:
            obs_z, _ = standardize_residuals(obs, dev_residual_sd, sd_floor)
            pred_z, _ = standardize_residuals(pred, dev_residual_sd, sd_floor)
            for m in ("l1", "l2", "cosine"):
                ca_z, _ = centroid_accuracy(obs_z, pred_z, metric=m)
                out[f"ca_{m}_zscored"] = round(ca_z, 5)
            dist_lz = _pairwise_distance(pred_z, obs_z, metric="l2")
            zp_lz = np.linalg.norm(pred_z, axis=1) <= 1e-12
            shuf_lz = [
                centroid_accuracy_from_distance(dist_lz[p], is_zero_pred=zp_lz[p])[0]
                for p in (rng.permutation(n) for _ in range(n_shuffle_perms))
            ]
            out["ca_l2_zscored_shuffle_null"] = round(float(np.mean(shuf_lz)), 5)

    # Default magnitude-derived weights when external weights are not supplied
    w = weights if weights is not None else np.abs(obs)
    zero = np.zeros_like(obs)
    wmse_mod, _ = weighted_mse(obs, pred, w)
    wmse_neg, _ = weighted_mse(obs, zero, w)
    wr2_mod, _ = weighted_delta_r2(obs, pred, w)
    wcos_mod, _ = weighted_residual_cosine(obs, pred, w)
    wpea_vals = [pearson_nan(obs[i] * np.sqrt(np.maximum(w[i] if w.ndim == 2 else w, 0.0)),
                             pred[i] * np.sqrt(np.maximum(w[i] if w.ndim == 2 else w, 0.0))) for i in range(n)]

    pos_res = pos_control_res if pos_control_res is not None else interpolated_duplicate_prediction(obs, w)
    wr2_pos, _ = weighted_delta_r2(obs, pos_res, w)
    wcos_pos, _ = weighted_residual_cosine(obs, pos_res, w)
    wmse_pos, _ = weighted_mse(obs, pos_res, w)

    out.update({
        "wmse_model": round(wmse_mod, 6),
        "wmse_ref_zero": round(wmse_neg, 6),
        "wmse_pos_control": round(wmse_pos, 6),
        "w_delta_r2_model": round(wr2_mod, 5),
        "w_delta_r2_pos_control": round(wr2_pos, 5),
        "w_res_cosine_model": round(wcos_mod, 5),
        "w_res_cosine_pos_control": round(wcos_pos, 5),
        "w_res_pearson_model": round(float(np.nanmean(wpea_vals)), 5),
        "drf_w_delta_r2": round(dynamic_range_fraction(wr2_pos, 0.0, 1.0), 5),
        "drf_w_res_cosine": round(dynamic_range_fraction(wcos_pos, 0.0, 1.0), 5),
        "recovery_frac_w_delta_r2": round(model_recovery_fraction(wr2_mod, 0.0, wr2_pos), 5),
        "recovery_frac_w_res_cosine": round(model_recovery_fraction(wcos_mod, 0.0, wcos_pos), 5),
    })
    return out
