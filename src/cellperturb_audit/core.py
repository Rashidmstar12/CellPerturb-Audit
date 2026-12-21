"""Core model-agnostic data structures, Layer 1-2 metrics, and cluster-aware statistical inference."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
from scipy.stats import spearmanr, t as student_t

EstimandType = Literal["observation_weighted", "cluster_equal_weighted"]


def pearson_nan(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation returning NaN explicitly for degenerate/constant vectors."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    if int(valid.sum()) < 2:
        return float("nan")
    av, bv = a[valid], b[valid]
    if float(np.std(av)) <= 1e-12 or float(np.std(bv)) <= 1e-12:
        return float("nan")
    r = float(np.corrcoef(av, bv)[0, 1])
    return r if np.isfinite(r) else float("nan")


def spearman_nan(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation returning NaN explicitly for degenerate/constant vectors."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    if int(valid.sum()) < 2:
        return float("nan")
    av, bv = a[valid], b[valid]
    if float(np.std(av)) <= 1e-12 or float(np.std(bv)) <= 1e-12:
        return float("nan")
    rho, _ = spearmanr(av, bv)
    return float(rho) if np.isfinite(rho) else float("nan")


def bh_fdr(pvals: Sequence[float | None]) -> list[float | None]:
    """Benjamini-Hochberg false discovery rate adjustment preserving None/NaN positions."""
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


def effective_clipped_reference(
    ctrl_mat: np.ndarray,
    ref_delta: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute non-negativity-clipped effective reference shift: max(0, C + mu_ref) - C."""
    ctrl = np.asarray(ctrl_mat, dtype=np.float64)
    mu = np.asarray(ref_delta, dtype=np.float64)
    if mu.ndim == 1:
        mu = np.broadcast_to(mu[None, :], ctrl.shape)
    eff = np.maximum(0.0, ctrl + mu) - ctrl
    diff = eff - mu
    clipped = np.abs(diff) > 1e-12
    return eff, {
        "n_conditions": int(ctrl.shape[0]),
        "n_genes": int(ctrl.shape[1]),
        "mean_clipped_genes_per_condition": round(float(clipped.sum(axis=1).mean()), 2),
        "frac_genes_clipped": round(float(clipped.mean()), 5),
        "max_abs_clipping_shift": round(float(np.max(np.abs(diff))), 5),
    }


def standardize_residuals(
    mat: np.ndarray,
    scale_sd: np.ndarray,
    sd_floor: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Standardize gene-wise residuals using leakage-free development residual SD."""
    arr = np.asarray(mat, dtype=np.float64)
    sd = np.asarray(scale_sd, dtype=np.float64)
    active = sd > sd_floor
    denom = np.maximum(sd, sd_floor)
    z = np.where(active[None, :], arr / denom[None, :], 0.0)
    return z, active


def safe_sp_at_k(
    obs_res: np.ndarray,
    pred_res: np.ndarray,
    k: int = 50,
) -> tuple[float, list[float]]:
    """Compute signed precision@K between observed and predicted continuous residual matrices."""
    obs = np.asarray(obs_res, dtype=np.float64)
    pred = np.asarray(pred_res, dtype=np.float64)
    n, g = obs.shape
    kk = min(int(k), g)
    sps: list[float] = []
    for i in range(n):
        oi = obs[i]
        pi = pred[i]
        if np.max(np.abs(pi)) <= 1e-12:
            sps.append(0.0)
            continue
        o_idx = np.argpartition(np.abs(oi), -kk)[-kk:]
        o_set = {(int(j), 1 if oi[j] >= 0 else -1) for j in o_idx if oi[j] != 0.0}
        p_idx = np.argpartition(np.abs(pi), -kk)[-kk:]
        hits = sum(1 for j in p_idx if (int(j), 1 if pi[j] >= 0 else -1) in o_set)
        sps.append(hits / float(kk))
    return round(float(np.mean(sps)), 5), sps


def sp_at_k_from_signed_lists(
    obs_res: np.ndarray,
    genes: Sequence[str],
    signed_lists: Sequence[Sequence[tuple[str, int]]],
    k: int = 50,
) -> tuple[float, list[float]]:
    """Compute fixed-denominator signed precision@K from ranked signed gene lists."""
    obs = np.asarray(obs_res, dtype=np.float64)
    g2i = {str(g).upper(): idx for idx, g in enumerate(genes)}
    kk = min(int(k), obs.shape[1])
    sps: list[float] = []
    for i, sl in enumerate(signed_lists):
        oi = obs[i]
        o_idx = np.argpartition(np.abs(oi), -kk)[-kk:]
        o_set = {(int(j), 1 if oi[j] >= 0 else -1) for j in o_idx if oi[j] != 0.0}
        hits = 0
        for g, s in sl[:kk]:
            j = g2i.get(str(g).upper())
            if j is not None and (int(j), int(s)) in o_set:
                hits += 1
        sps.append(hits / float(kk))
    return round(float(np.mean(sps)), 5), sps


def paired_cluster_inference(
    vals_a: Sequence[float | None],
    vals_b: Sequence[float | None],
    cluster_ids: Sequence[Any] | None = None,
    estimand: EstimandType = "cluster_equal_weighted",
    n_resamples: int = 5000,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Exact cluster-aware paired bootstrap 95% CI and Monte Carlo sign-flip permutation test.

    Matches CellPerturb-Audit `paired_cluster_inference_v14` identically to floating-point precision.
    """
    if estimand not in ("observation_weighted", "cluster_equal_weighted"):
        raise ValueError(f"Unsupported estimand: {estimand!r}")
    a = np.array([np.nan if v is None else float(v) for v in vals_a], dtype=np.float64)
    b = np.array([np.nan if v is None else float(v) for v in vals_b], dtype=np.float64)
    if len(a) != len(b):
        raise ValueError("Paired input length mismatch")
    cids = list(range(len(a))) if cluster_ids is None else list(cluster_ids)
    if len(cids) != len(a):
        raise ValueError("cluster_ids length mismatch")

    mask = np.isfinite(a) & np.isfinite(b)
    n_valid = int(mask.sum())
    if n_valid == 0:
        return {
            "n_total": len(a),
            "n_valid_pairs": 0,
            "n_clusters": 0,
            "estimand": estimand,
            "mean_diff": None,
            "mc_perm_p_two_sided": None,
        }

    av, bv = a[mask], b[mask]
    dv = av - bv
    cv = [cids[i] for i in range(len(a)) if mask[i]]

    uniq_cl: list[Any] = []
    cl_rows: dict[Any, list[int]] = {}
    for row_i, cid in enumerate(cv):
        if cid not in cl_rows:
            cl_rows[cid] = []
            uniq_cl.append(cid)
        cl_rows[cid].append(row_i)

    c_cnt = len(uniq_cl)
    cl_counts = np.array([len(cl_rows[c]) for c in uniq_cl], dtype=np.float64)
    cl_sums_d = np.array([float(dv[cl_rows[c]].sum()) for c in uniq_cl], dtype=np.float64)
    cl_means_d = cl_sums_d / cl_counts
    cl_sums_a = np.array([float(av[cl_rows[c]].sum()) for c in uniq_cl], dtype=np.float64)
    cl_sums_b = np.array([float(bv[cl_rows[c]].sum()) for c in uniq_cl], dtype=np.float64)
    cl_means_a = cl_sums_a / cl_counts
    cl_means_b = cl_sums_b / cl_counts
    unequal_clusters = bool(np.min(cl_counts) != np.max(cl_counts))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, c_cnt, size=(n_resamples, c_cnt))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, c_cnt))

    if estimand == "cluster_equal_weighted":
        obs_a = float(np.mean(cl_means_a))
        obs_b = float(np.mean(cl_means_b))
        obs_diff = float(np.mean(cl_means_d))
        se = float(np.std(cl_means_d, ddof=1) / math.sqrt(c_cnt)) if c_cnt > 1 else 0.0
        boot_vals = cl_means_d[idx].mean(axis=1)
        perm_vals = (signs * cl_means_d[None, :]).mean(axis=1)
        se_method = "cluster_mean_sd_over_sqrt_C"
    else:
        tot_n = float(cl_counts.sum())
        obs_a = float(cl_sums_a.sum() / tot_n)
        obs_b = float(cl_sums_b.sum() / tot_n)
        obs_diff = float(cl_sums_d.sum() / tot_n)
        if c_cnt > 1:
            resid_cl = cl_sums_d - obs_diff * cl_counts
            var_ratio = (c_cnt / float(c_cnt - 1)) * float(np.sum(resid_cl ** 2)) / (tot_n ** 2)
            se = math.sqrt(max(var_ratio, 0.0))
        else:
            se = 0.0
        boot_vals = cl_sums_d[idx].sum(axis=1) / np.maximum(cl_counts[idx].sum(axis=1), 1.0)
        perm_vals = (signs * cl_sums_d[None, :]).sum(axis=1) / tot_n
        se_method = "exact_linearized_ratio_cluster_SE"

    ci_lo, ci_hi = np.percentile(boot_vals, [2.5, 97.5])
    p_mc = float((np.sum(np.abs(perm_vals) >= abs(obs_diff) - 1e-12) + 1) / (n_resamples + 1))
    t_crit = float(student_t.ppf(0.975, df=max(c_cnt - 1, 1))) if c_cnt > 1 else float("nan")
    t_hw = t_crit * se if c_cnt > 1 else float("nan")

    return {
        "n_total": int(len(a)),
        "n_valid_pairs": n_valid,
        "n_clusters": c_cnt,
        "is_clustered": bool(c_cnt < n_valid),
        "unequal_cluster_sizes": unequal_clusters,
        "cluster_size_min_max": [int(np.min(cl_counts)), int(np.max(cl_counts))],
        "estimand": estimand,
        "se_method": se_method,
        "test_type": "monte_carlo_cluster_sign_flip_permutation" if c_cnt < n_valid else "monte_carlo_sign_flip_permutation",
        "symmetry_assumption": "Valid under exchangeability/symmetry of cluster-level paired differences around zero under H0.",
        "n_resamples": int(n_resamples),
        "mean_a": round(obs_a, 5),
        "mean_b": round(obs_b, 5),
        "mean_diff": round(obs_diff, 5),
        "se_matched_to_estimand": round(se, 5),
        "approx_t_ci95_halfwidth": round(t_hw, 5) if np.isfinite(t_hw) else None,
        "ci95_low": round(float(ci_lo), 5),
        "ci95_high": round(float(ci_hi), 5),
        "mc_perm_p_two_sided": round(p_mc, 5),
    }


@dataclass(frozen=True)
class AuditConfig:
    """Configuration parameters for a standardized CellPerturb-Audit run."""

    top_k: int = 50
    sd_floor: float = 1e-4
    n_shuffle_perms: int = 100
    n_hvg_draws: int = 50
    n_resamples: int = 5000
    seed: int = 20261219


@dataclass
class AuditDataset:
    """Model-agnostic dataset bundle representing one external evaluation cohort."""

    name: str
    obs_delta: np.ndarray
    ctrl_expr: np.ndarray
    ref_delta: np.ndarray
    genes: list[str]
    condition_ids: list[str] | None = None
    cluster_ids: list[str] | None = None
    dev_residual_sd: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.obs_delta = np.asarray(self.obs_delta, dtype=np.float64)
        self.ctrl_expr = np.asarray(self.ctrl_expr, dtype=np.float64)
        ref = np.asarray(self.ref_delta, dtype=np.float64)
        if ref.ndim == 1:
            ref = np.broadcast_to(ref[None, :], self.obs_delta.shape).copy()
        self.ref_delta = ref
        if self.obs_delta.shape != self.ctrl_expr.shape or self.obs_delta.shape != self.ref_delta.shape:
            raise ValueError("obs_delta, ctrl_expr, and ref_delta must have matching shapes (N, G)")
        if len(self.genes) != self.obs_delta.shape[1]:
            raise ValueError("genes length must match number of columns G")
        n = self.obs_delta.shape[0]
        if self.condition_ids is None:
            self.condition_ids = [f"cond_{i}" for i in range(n)]
        if self.cluster_ids is None:
            self.cluster_ids = list(self.condition_ids)
        if self.dev_residual_sd is not None:
            self.dev_residual_sd = np.asarray(self.dev_residual_sd, dtype=np.float64)
            if self.dev_residual_sd.shape != (self.obs_delta.shape[1],):
                raise ValueError("dev_residual_sd must have shape (G,)")

    @property
    def n_conditions(self) -> int:
        return int(self.obs_delta.shape[0])

    @property
    def n_genes(self) -> int:
        return int(self.obs_delta.shape[1])

    def clipped_reference(self) -> tuple[np.ndarray, dict[str, Any]]:
        return effective_clipped_reference(self.ctrl_expr, self.ref_delta)

    def observed_residuals(self) -> np.ndarray:
        r_eff, _ = self.clipped_reference()
        return self.obs_delta - r_eff

    @classmethod
    def from_npz(cls, path: str, name: str | None = None) -> "AuditDataset":
        """Load a standardized NPZ dataset containing obs_delta, ctrl_expr, ref_delta, genes."""
        z = np.load(path, allow_pickle=True)
        genes = [str(g) for g in z["genes"].tolist()]
        cids = [str(x) for x in z["condition_ids"].tolist()] if "condition_ids" in z.files else None
        clids = [str(x) for x in z["cluster_ids"].tolist()] if "cluster_ids" in z.files else None
        dev_sd = z["dev_residual_sd"].astype(np.float64) if "dev_residual_sd" in z.files else None
        return cls(
            name=name or str(path),
            obs_delta=z["obs_delta"].astype(np.float64),
            ctrl_expr=z["ctrl_expr"].astype(np.float64),
            ref_delta=z["ref_delta"].astype(np.float64),
            genes=genes,
            condition_ids=cids,
            cluster_ids=clids,
            dev_residual_sd=dev_sd,
        )


@dataclass
class PredictionBundle:
    """Model-agnostic prediction container supporting continuous deltas, residuals, or signed gene lists."""

    model_name: str
    pred_delta: np.ndarray | None = None
    pred_residual: np.ndarray | None = None
    signed_lists: list[list[tuple[str, int]]] | None = None
    raw_texts: list[str] | None = None
    truncated_flags: list[bool] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def audit_predictions(
    dataset: AuditDataset,
    predictions: PredictionBundle,
    config: AuditConfig | None = None,
) -> dict[str, Any]:
    """Run the reusable four-layer audit on any model's predictions over an AuditDataset."""
    cfg = config or AuditConfig()
    rng = np.random.default_rng(cfg.seed)
    k = min(cfg.top_k, dataset.n_genes)

    r_eff, clip_audit = dataset.clipped_reference()
    obs_delta = dataset.obs_delta
    obs_res = obs_delta - r_eff
    n, g = obs_delta.shape

    # Layer 1: Empirical reference dependence
    ref_r = [pearson_nan(obs_delta[i], r_eff[i]) for i in range(n)]
    ref_rmse = [float(np.sqrt(np.mean((obs_delta[i] - r_eff[i]) ** 2))) for i in range(n)]
    layer1: dict[str, Any] = {
        "reference_only_mean_pearson_r": round(float(np.nanmean(ref_r)), 5),
        "reference_only_mean_rmse": round(float(np.mean(ref_rmse)), 5),
        "clipping_audit": clip_audit,
    }

    pred_res: np.ndarray | None = None
    if predictions.pred_residual is not None:
        pred_res = np.asarray(predictions.pred_residual, dtype=np.float64)
    elif predictions.pred_delta is not None:
        pd_mat = np.asarray(predictions.pred_delta, dtype=np.float64)
        pred_res = pd_mat - r_eff
        mod_r = [pearson_nan(obs_delta[i], pd_mat[i]) for i in range(n)]
        mod_rmse = [float(np.sqrt(np.mean((obs_delta[i] - pd_mat[i]) ** 2))) for i in range(n)]
        layer1["model_mean_pearson_r"] = round(float(np.nanmean(mod_r)), 5)
        layer1["model_mean_rmse"] = round(float(np.mean(mod_rmse)), 5)
        layer1["pearson_delta_vs_ref"] = paired_cluster_inference(
            mod_r, ref_r, cluster_ids=dataset.cluster_ids, n_resamples=cfg.n_resamples, seed=cfg.seed
        )

    # Layer 2: Raw and variance-standardized signed residual ranking + identity-shuffle & HVG nulls
    layer2: dict[str, Any] = {"top_k": k}
    if pred_res is not None:
        sp_raw, sp_raw_vec = safe_sp_at_k(obs_res, pred_res, k=k)
        layer2["sp_at_k_raw"] = sp_raw
        layer2["per_cond_sp_raw"] = [round(x, 5) for x in sp_raw_vec]

        # Identity-shuffle null (C2)
        if n >= 2:
            shuf_sps = []
            for _ in range(cfg.n_shuffle_perms):
                perm = rng.permutation(n)
                shuf_sps.append(safe_sp_at_k(obs_res, pred_res[perm], k=k)[0])
            shuf_mean = float(np.mean(shuf_sps))
            layer2["identity_shuffle_sp_raw"] = round(shuf_mean, 5)
            layer2["target_specific_gain_pp"] = round((sp_raw - shuf_mean) * 100.0, 3)

        # Variance-standardized residual evaluation
        if dataset.dev_residual_sd is not None:
            obs_z, active = standardize_residuals(obs_res, dataset.dev_residual_sd, cfg.sd_floor)
            pred_z, _ = standardize_residuals(pred_res, dataset.dev_residual_sd, cfg.sd_floor)
            sp_z, sp_z_vec = safe_sp_at_k(obs_z, pred_z, k=k)
            layer2["sp_at_k_zscored"] = sp_z
            layer2["per_cond_sp_zscored"] = [round(x, 5) for x in sp_z_vec]
            layer2["n_active_genes_zscored"] = int(active.sum())
            if n >= 2:
                shuf_z = []
                for _ in range(cfg.n_shuffle_perms):
                    perm = rng.permutation(n)
                    shuf_z.append(safe_sp_at_k(obs_z, pred_z[perm], k=k)[0])
                layer2["identity_shuffle_sp_zscored"] = round(float(np.mean(shuf_z)), 5)

            # Variance-matched HVG coin-flip baseline (C6)
            hvg_idx = np.argsort(dataset.dev_residual_sd)[::-1][:k]
            hvg_raw, hvg_z = [], []
            for _ in range(cfg.n_hvg_draws):
                sgn = rng.choice(np.array([-1.0, 1.0]), size=(n, k))
                tmp = np.zeros_like(obs_res)
                tmp[:, hvg_idx] = sgn * np.arange(k, 0, -1, dtype=np.float64)[None, :]
                hvg_raw.append(safe_sp_at_k(obs_res, tmp, k=k)[0])
                hvg_z.append(safe_sp_at_k(obs_z, tmp, k=k)[0])
            layer2["hvg_random_sp_raw"] = round(float(np.mean(hvg_raw)), 5)
            layer2["hvg_random_sp_zscored"] = round(float(np.mean(hvg_z)), 5)

    elif predictions.signed_lists is not None:
        sp_raw, sp_raw_vec = sp_at_k_from_signed_lists(obs_res, dataset.genes, predictions.signed_lists, k=k)
        layer2["sp_at_k_raw"] = sp_raw
        layer2["per_cond_sp_raw"] = [round(x, 5) for x in sp_raw_vec]
        if dataset.dev_residual_sd is not None:
            obs_z, active = standardize_residuals(obs_res, dataset.dev_residual_sd, cfg.sd_floor)
            sp_z, sp_z_vec = sp_at_k_from_signed_lists(obs_z, dataset.genes, predictions.signed_lists, k=k)
            layer2["sp_at_k_zscored"] = sp_z
            layer2["per_cond_sp_zscored"] = [round(x, 5) for x in sp_z_vec]
            layer2["n_active_genes_zscored"] = int(active.sum())

    # Layer 3: Autoregressive generation integrity (when raw text outputs are provided)
    layer3: dict[str, Any] | None = None
    if predictions.raw_texts is not None:
        from cellperturb_audit.autoregressive import audit_autoregressive_outputs

        layer3 = audit_autoregressive_outputs(
            predictions.raw_texts,
            valid_genes=dataset.genes,
            truncated_flags=predictions.truncated_flags,
            top_k=k,
        )

    # Layer 4: Systema-style centroid accuracy & calibrated metrics (when continuous predictions exist)
    layer4: dict[str, Any] | None = None
    if pred_res is not None and n >= 2:
        from cellperturb_audit.calibrated import audit_calibrated_metrics

        layer4 = audit_calibrated_metrics(
            obs_res=obs_res,
            pred_res=pred_res,
            dev_residual_sd=dataset.dev_residual_sd,
            sd_floor=cfg.sd_floor,
            n_shuffle_perms=cfg.n_shuffle_perms,
            seed=cfg.seed,
        )

    return {
        "toolkit": "cellperturb-audit",
        "version": "2.2.1",
        "dataset": dataset.name,
        "model": predictions.model_name,
        "n_conditions": n,
        "n_genes": g,
        "layer1_reference_dependence": layer1,
        "layer2_residual_ranking": layer2,
        "layer3_autoregressive_integrity": layer3,
        "layer4_calibrated_metrics": layer4,
    }
