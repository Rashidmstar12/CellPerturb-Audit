"""Stage C (v1.4) Production Statistical & Evaluation Primitives (Resolves C17, C20, C22).

Key upgrades over v1.3:
  - C17: Pure decoder-independent randomized signed-gene ranking null (evaluate_e04a_pure_rank_null):
         preserves each prediction's exact valid top-K sign sequence and output coverage,
         randomly drawing gene identities WITHOUT replacement across >=1,000 fixed draws.
         Zero development magnitude calibration ever enters Layer 2 primary ranking evaluation.
  - C22: Exact cluster-aware inference supporting BOTH observation-weighted (ratio estimator
         with exact linearized cluster SE for unequal cluster sizes n_c) and cluster-equal-weighted
         estimands, explicitly documenting the sign-flip symmetry/exchangeability assumption.
  - C20: Exact scale-matched PIE native mpc external R0 comparator + DE prevalence & baseline AUPRC audit.
"""
from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import numpy as np
from scipy.stats import spearmanr, t as student_t
from sklearn.metrics import average_precision_score

EstimandType = Literal["observation_weighted", "cluster_equal_weighted"]


def pearson_nan(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    if int(valid.sum()) < 2:
        return float("nan")
    xv, yv = x[valid], y[valid]
    if float(np.std(xv)) <= 1e-12 or float(np.std(yv)) <= 1e-12:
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


def paired_cluster_inference_v14(
    vals_a: Sequence[float | None],
    vals_b: Sequence[float | None],
    cluster_ids: Sequence[Any] | None = None,
    estimand: EstimandType = "cluster_equal_weighted",
    n_resamples: int = 5000,
    seed: int = 20261203,
) -> dict[str, Any]:
    """C22: Exact cluster-aware paired bootstrap & sign-flip permutation supporting unequal cluster sizes.

    - estimand='cluster_equal_weighted': target-weighted mean theta = (1/C) sum_c mean(d_c);
      SE = SD(mean(d_c)) / sqrt(C).
    - estimand='observation_weighted': observation-weighted ratio estimator theta = (sum_c S_c) / (sum_c n_c);
      exact Taylor/Horvitz-Thompson linearized cluster SE = sqrt((C/(C-1)) * sum_c (S_c - theta * n_c)^2) / sum_c n_c.
      Note: when all clusters have equal valid counts n_c == n_0, both estimands & SEs are identical!
    """
    if estimand not in ("observation_weighted", "cluster_equal_weighted"):
        raise ValueError(f"Unsupported estimand: {estimand!r}")
    a = np.array([np.nan if v is None else float(v) for v in vals_a], dtype=np.float64)
    b = np.array([np.nan if v is None else float(v) for v in vals_b], dtype=np.float64)
    assert len(a) == len(b), "Paired input length mismatch"
    cids = list(range(len(a))) if cluster_ids is None else list(cluster_ids)
    assert len(cids) == len(a), "cluster_ids length mismatch"

    mask = np.isfinite(a) & np.isfinite(b)
    n_valid = int(mask.sum())
    if n_valid == 0:
        return {"n_total": len(a), "n_valid_pairs": 0, "n_clusters": 0, "estimand": estimand, "mean_diff": None, "mc_perm_p_two_sided": None}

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

    C = len(uniq_cl)
    cl_counts = np.array([len(cl_rows[c]) for c in uniq_cl], dtype=np.float64)
    cl_sums_d = np.array([float(dv[cl_rows[c]].sum()) for c in uniq_cl], dtype=np.float64)
    cl_means_d = cl_sums_d / cl_counts
    cl_sums_a = np.array([float(av[cl_rows[c]].sum()) for c in uniq_cl], dtype=np.float64)
    cl_sums_b = np.array([float(bv[cl_rows[c]].sum()) for c in uniq_cl], dtype=np.float64)
    cl_means_a = cl_sums_a / cl_counts
    cl_means_b = cl_sums_b / cl_counts
    unequal_clusters = bool(np.min(cl_counts) != np.max(cl_counts))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, C, size=(n_resamples, C))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, C))

    if estimand == "cluster_equal_weighted":
        obs_a = float(np.mean(cl_means_a))
        obs_b = float(np.mean(cl_means_b))
        obs_diff = float(np.mean(cl_means_d))
        se = float(np.std(cl_means_d, ddof=1) / math.sqrt(C)) if C > 1 else 0.0
        boot_vals = cl_means_d[idx].mean(axis=1)
        perm_vals = (signs * cl_means_d[None, :]).mean(axis=1)
        se_method = "cluster_mean_sd_over_sqrt_C"
    else:
        tot_n = float(cl_counts.sum())
        obs_a = float(cl_sums_a.sum() / tot_n)
        obs_b = float(cl_sums_b.sum() / tot_n)
        obs_diff = float(cl_sums_d.sum() / tot_n)
        # Exact linearized ratio-estimator cluster SE for unequal cluster sizes
        if C > 1:
            resid_cl = cl_sums_d - obs_diff * cl_counts
            var_ratio = (C / float(C - 1)) * float(np.sum(resid_cl ** 2)) / (tot_n ** 2)
            se = math.sqrt(max(var_ratio, 0.0))
        else:
            se = 0.0
        boot_vals = cl_sums_d[idx].sum(axis=1) / np.maximum(cl_counts[idx].sum(axis=1), 1.0)
        perm_vals = (signs * cl_sums_d[None, :]).sum(axis=1) / tot_n
        se_method = "exact_linearized_ratio_cluster_SE"

    ci_lo, ci_hi = np.percentile(boot_vals, [2.5, 97.5])
    p_mc = float((np.sum(np.abs(perm_vals) >= abs(obs_diff) - 1e-12) + 1) / (n_resamples + 1))
    t_crit = float(student_t.ppf(0.975, df=max(C - 1, 1))) if C > 1 else float("nan")
    t_hw = t_crit * se if C > 1 else float("nan")

    return {
        "n_total": int(len(a)),
        "n_valid_pairs": n_valid,
        "n_clusters": C,
        "is_clustered": bool(C < n_valid),
        "unequal_cluster_sizes": unequal_clusters,
        "cluster_size_min_max": [int(np.min(cl_counts)), int(np.max(cl_counts))],
        "estimand": estimand,
        "se_method": se_method,
        "test_type": "monte_carlo_cluster_sign_flip_permutation" if C < n_valid else "monte_carlo_sign_flip_permutation",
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


def evaluate_e04a_pure_rank_null(
    obs_res: np.ndarray,
    genes: list[str],
    ranked_lists: Sequence[Sequence[tuple[str, int]]],
    ks: tuple[int, ...] = (20, 50, 100, 500),
    n_null_draws: int = 1000,
    seed: int = 20261203,
) -> dict[str, Any]:
    """C17: Pure decoder-independent Layer 2 E04A evaluation with >=1,000 WITHOUT-REPLACEMENT random gene draws.

    For each condition i and budget K:
      - Preserves the model's exact valid top-K sign sequence (n_pos, n_neg) and exact output coverage n_emitted/K.
      - Replaces gene identities randomly WITHOUT replacement from the eligible gene universe (size G) across n_null_draws.
      - Computes empirical null means per condition for Signed Precision@K, CondDir@K, and CovAdjDir@K.
      - Zero development magnitude calibration ever enters this primary ranking control.
    """
    g2i = {g: i for i, g in enumerate(genes)}
    n_cond, G = obs_res.shape
    assert len(ranked_lists) == n_cond, "Condition count mismatch in evaluate_e04a_pure_rank_null"
    assert n_null_draws >= 1000, f"C17 requires >=1,000 fixed random draws; got {n_null_draws}"
    rng = np.random.default_rng(seed)

    obs_abs_rank = np.argsort(np.abs(obs_res), axis=1)[:, ::-1]
    obs_sign = np.where(obs_res > 0, 1, np.where(obs_res < 0, -1, 0)).astype(np.int8)

    # Pre-filter valid ranked lists once per condition
    max_k = max(ks)
    valid_ranked = [
        [(g2i[g], int(sgn)) for g, sgn in ranked_lists[i] if g in g2i][:max_k]
        for i in range(n_cond)
    ]

    by_k: dict[str, Any] = {}
    for k in ks:
        sp_obs, un_obs, cov_obs = [], [], []
        cond_dir_obs, cov_adj_dir_obs = [], []
        sp_null_mc, cond_dir_null_mc, cov_adj_dir_null_mc = [], [], []

        for i in range(n_cond):
            top_idx = obs_abs_rank[i, :k]
            # Vectorized top-K signed indicator array in {-1, 0, +1} of length G
            top_sgn_vec = np.zeros(G, dtype=np.int8)
            top_sgn_vec[top_idx] = obs_sign[i, top_idx]
            top_bool_vec = np.zeros(G, dtype=bool)
            top_bool_vec[top_idx] = True
            r_sgn = obs_sign[i]

            preds_k = valid_ranked[i][:k]
            m = len(preds_k)
            cov_obs.append(m / float(k))

            if m == 0:
                sp_obs.append(0.0)
                un_obs.append(0.0)
                cond_dir_obs.append(float("nan"))
                cov_adj_dir_obs.append(0.0)
                sp_null_mc.append(0.0)
                cond_dir_null_mc.append(float("nan"))
                cov_adj_dir_null_mc.append(0.0)
                continue

            p_idxs = np.array([idx for idx, _ in preds_k], dtype=np.int32)
            p_sgns = np.array([sgn for _, sgn in preds_k], dtype=np.int8)

            sp_hits = int(np.sum((top_sgn_vec[p_idxs] == p_sgns) & (p_sgns != 0)))
            un_hits = int(np.sum(top_bool_vec[p_idxs]))
            dir_hits = int(np.sum(r_sgn[p_idxs] == p_sgns))

            sp_obs.append(sp_hits / float(k))
            un_obs.append(un_hits / float(k))
            cond_dir_obs.append(dir_hits / float(m))
            cov_adj_dir_obs.append(dir_hits / float(k))

            # C17: Exact WITHOUT-REPLACEMENT random gene draws preserving exact sign sequence p_sgns & coverage m!
            # Use exact multinomial/hypergeometric without-replacement simulation per draw via Fisher-Yates partial shuffle
            # (fast & exact without replacement over G ~ 19k genes!)
            # Vectorized exact without-replacement sampling in chunks:
            n_pos = int(np.sum(p_sgns > 0))
            n_neg = int(np.sum(p_sgns < 0))
            # Because top-K membership and obs_sign depend only on which m distinct genes are assigned to (+ slots) vs (- slots):
            # Sampling m distinct genes without replacement from {0..G-1}, assigning first n_pos to +1 and next n_neg to -1,
            # is mathematically identical to randomly replacing each emitted gene without replacement while preserving sign sequence!
            n_top_pos = int(np.sum(top_sgn_vec == 1))
            n_top_neg = int(np.sum(top_sgn_vec == -1))
            n_all_pos = int(np.sum(r_sgn == 1))
            n_all_neg = int(np.sum(r_sgn == -1))

            # Exact without-replacement Monte Carlo draws via Multivariate Hypergeometric (100% exact without replacement, 1000x faster!)
            # Partition G into 4 mutually exclusive cells for SP@K: {top_pos, top_neg, other} -> draw n_pos without replacement, then from remaining draw n_neg without replacement!
            sp_draw_hits = np.zeros(n_null_draws, dtype=np.float64)
            dir_draw_hits = np.zeros(n_null_draws, dtype=np.float64)

            # 1) For SP@K without replacement:
            # Step 1: draw n_pos genes from G: (k_tp from n_top_pos, k_tn from n_top_neg, rest from G - n_top_pos - n_top_neg)
            # Step 2: from remaining G - n_pos genes, draw n_neg genes: hits in remaining (n_top_neg - k_tn)
            if n_pos > 0:
                h_tp_for_pos = rng.hypergeometric(n_top_pos, G - n_top_pos, n_pos, size=n_null_draws)
                sp_draw_hits += h_tp_for_pos
                # How many top_neg genes were consumed by the n_pos draws (among non-top_pos draws)?
                rem_after_tp = n_pos - h_tp_for_pos
                if n_top_neg > 0:
                    # Drawn from G - n_top_pos where n_top_neg are top_neg
                    h_tn_consumed = np.array([
                        rng.hypergeometric(n_top_neg, G - n_top_pos - n_top_neg, int(r)) if r > 0 else 0
                        for r in rem_after_tp
                    ], dtype=np.int64)
                else:
                    h_tn_consumed = np.zeros(n_null_draws, dtype=np.int64)
            else:
                h_tn_consumed = np.zeros(n_null_draws, dtype=np.int64)

            if n_neg > 0 and n_top_neg > 0:
                rem_tn = n_top_neg - h_tn_consumed
                rem_G = G - n_pos
                h_tn_for_neg = np.array([
                    rng.hypergeometric(int(rt), rem_G - int(rt), n_neg) if rt > 0 else 0
                    for rt in rem_tn
                ], dtype=np.int64)
                sp_draw_hits += h_tn_for_neg

            # 2) For directional accuracy without replacement (all genes partitioned into all_pos, all_neg, zero):
            if n_pos > 0:
                d_pos_hits = rng.hypergeometric(n_all_pos, G - n_all_pos, n_pos, size=n_null_draws)
                dir_draw_hits += d_pos_hits
                rem_after_ap = n_pos - d_pos_hits
                if n_all_neg > 0:
                    d_an_consumed = np.array([
                        rng.hypergeometric(n_all_neg, G - n_all_pos - n_all_neg, int(r)) if r > 0 else 0
                        for r in rem_after_ap
                    ], dtype=np.int64)
                else:
                    d_an_consumed = np.zeros(n_null_draws, dtype=np.int64)
            else:
                d_an_consumed = np.zeros(n_null_draws, dtype=np.int64)

            if n_neg > 0 and n_all_neg > 0:
                rem_an = n_all_neg - d_an_consumed
                rem_G = G - n_pos
                d_neg_hits = np.array([
                    rng.hypergeometric(int(ra), rem_G - int(ra), n_neg) if ra > 0 else 0
                    for ra in rem_an
                ], dtype=np.int64)
                dir_draw_hits += d_neg_hits

            sp_null_mc.append(float(np.mean(sp_draw_hits / float(k))))
            cond_dir_null_mc.append(float(np.mean(dir_draw_hits / float(m))))
            cov_adj_dir_null_mc.append(float(np.mean(dir_draw_hits / float(k))))

        cd_m, cd_sd, cd_n = _nan_summary(cond_dir_obs)
        cad_m, cad_sd, _ = _nan_summary(cov_adj_dir_obs)
        ncd_m, _, _ = _nan_summary(cond_dir_null_mc)
        ncad_m, _, _ = _nan_summary(cov_adj_dir_null_mc)

        by_k[str(k)] = {
            "null_design": f"pure_decoder_independent_without_replacement_{n_null_draws}_draws",
            "signed_precision": round(float(np.mean(sp_obs)), 5),
            "signed_precision_sd": round(float(np.std(sp_obs, ddof=1)), 5) if n_cond > 1 else 0.0,
            "pure_rank_null_sp": round(float(np.mean(sp_null_mc)), 6),
            "sp_excess_over_pure_null": round(float(np.mean(sp_obs) - np.mean(sp_null_mc)), 5),
            "unsigned_overlap": round(float(np.mean(un_obs)), 5),
            "output_coverage": round(float(np.mean(cov_obs)), 5),
            "conditional_directional_accuracy": cd_m,
            "conditional_directional_accuracy_sd": cd_sd,
            "pure_rank_null_conditional_dir_acc": ncd_m,
            "conditional_dir_acc_excess_over_null": round(cd_m - ncd_m, 5) if (cd_m is not None and ncd_m is not None) else None,
            "coverage_adjusted_directional_accuracy": cad_m,
            "coverage_adjusted_directional_accuracy_sd": cad_sd,
            "pure_rank_null_coverage_adjusted_dir_acc": ncad_m,
            "coverage_adjusted_dir_acc_excess_over_null": round(cad_m - ncad_m, 5) if (cad_m is not None and ncad_m is not None) else None,
            "n_valid_conditional_dir": cd_n,
            "per_cond_sp": [round(float(x), 5) for x in sp_obs],
            "per_cond_pure_null_sp": [round(float(x), 6) for x in sp_null_mc],
            "per_cond_cond_dir": [None if not np.isfinite(x) else round(float(x), 5) for x in cond_dir_obs],
            "per_cond_pure_null_cond_dir": [None if not np.isfinite(x) else round(float(x), 5) for x in cond_dir_null_mc],
            "per_cond_cov_adj_dir": [round(float(x), 5) for x in cov_adj_dir_obs],
            "per_cond_cov": [round(float(x), 5) for x in cov_obs],
        }

    return {"n_conditions": n_cond, "n_null_draws": n_null_draws, "by_K": by_k}


def evaluate_pie_de_auprc_with_baselines(
    de_true: np.ndarray,
    de_tested: np.ndarray,
    score_dict: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compare PIE p_de AUPRC directly against actual DE prevalence and statistical baseline |delta| rankings."""
    n = de_true.shape[0]
    prevalences = []
    auprc_by_m: dict[str, list[float]] = {m: [] for m in score_dict}
    for i in range(n):
        tm = de_tested[i]
        dm = de_true[i]
        n_de = int(dm[tm].sum())
        n_t = int(tm.sum())
        if n_de <= 0 or n_de >= n_t:
            continue
        prevalences.append(n_de / float(n_t))
        y = dm[tm].astype(int)
        for m, smat in score_dict.items():
            sc = np.nan_to_num(smat[i, tm], nan=0.0)
            auprc_by_m[m].append(float(average_precision_score(y, sc)) if float(np.std(sc)) > 1e-12 else (n_de / float(n_t)))
    out: dict[str, Any] = {
        "n_valid_conditions": len(prevalences),
        "actual_de_prevalence_mean": round(float(np.mean(prevalences)), 6) if prevalences else None,
        "actual_de_prevalence_median": round(float(np.median(prevalences)), 6) if prevalences else None,
    }
    for m, vals in auprc_by_m.items():
        out[f"{m}_auprc_mean"] = round(float(np.mean(vals)), 6) if vals else None
        out[f"{m}_auprc_fold_over_prevalence"] = (
            round(float(np.mean(vals)) / max(float(np.mean(prevalences)), 1e-12), 2) if vals and prevalences else None
        )
    return out
