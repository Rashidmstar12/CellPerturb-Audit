"""Evaluation metrics and paired statistical inference for CellPerturb-Audit (Sections 30-31)."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score


def safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pearson correlation returning NaN explicitly for constant vectors (Section 30)."""
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(pearsonr(a, b)[0])


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(spearmanr(a, b)[0])


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray, top_k: int = 100) -> float:
    """Sign agreement on top-K experimentally shifted genes by |delta_obs|."""
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    k = min(top_k, len(a))
    idx = np.argsort(np.abs(a))[::-1][:k]
    valid = (np.abs(a[idx]) > 1e-12) & (np.abs(b[idx]) > 1e-12)
    if valid.sum() == 0:
        return float("nan")
    return float(np.mean(np.sign(a[idx][valid]) == np.sign(b[idx][valid])))


def deg_auprc(y_true_delta: np.ndarray, y_pred_score: np.ndarray, top_k_true: int = 100) -> float:
    """AUPRC for recovering the top-K absolute observed DEGs from |predicted score|."""
    a = np.abs(np.asarray(y_true_delta, dtype=np.float64))
    b = np.abs(np.asarray(y_pred_score, dtype=np.float64))
    k = min(top_k_true, len(a) - 1)
    if k <= 0:
        return float("nan")
    thresh = np.partition(a, -k)[-k]
    labels = (a >= thresh).astype(int)
    if labels.sum() == 0 or labels.sum() == len(labels):
        return float("nan")
    return float(average_precision_score(labels, b))


def signed_precision_recall_at_k(
    obs_residual: np.ndarray,
    genes: Sequence[str],
    pred_up: Sequence[str],
    pred_down: Sequence[str],
    k: int = 50,
    true_top_k: int = 50,
) -> Dict[str, float]:
    """E04A Decoder-independent signed residual ranking accuracy (Section 16 & 30).
    Compares predicted ranked +GENE / -GENE lists against top-true_top_k observed positive/negative residuals.
    """
    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
    r = np.asarray(obs_residual, dtype=np.float64)

    # Observed top upregulated and downregulated residual sets
    pos_idx = np.where(r > 0)[0]
    neg_idx = np.where(r < 0)[0]
    true_up_idx = pos_idx[np.argsort(r[pos_idx])[::-1][:true_top_k]] if len(pos_idx) else np.array([], dtype=int)
    true_down_idx = neg_idx[np.argsort(r[neg_idx])[:true_top_k]] if len(neg_idx) else np.array([], dtype=int)
    true_up = {genes[i].upper() for i in true_up_idx}
    true_down = {genes[i].upper() for i in true_down_idx}

    p_up = [g.upper() for g in pred_up if g.upper() in gene_to_idx][:k]
    p_down = [g.upper() for g in pred_down if g.upper() in gene_to_idx][:k]

    hits_up = sum(1 for g in p_up if g in true_up)
    hits_down = sum(1 for g in p_down if g in true_down)
    denom_p = len(p_up) + len(p_down)
    denom_r = len(true_up) + len(true_down)

    # Also compute mean signed residual of predicted genes (sign-concordance magnitude check)
    up_vals = [r[gene_to_idx[g]] for g in p_up]
    down_vals = [r[gene_to_idx[g]] for g in p_down]
    sign_hits = sum(1 for v in up_vals if v > 0) + sum(1 for v in down_vals if v < 0)

    return {
        f"signed_precision@{k}": float((hits_up + hits_down) / denom_p) if denom_p > 0 else float("nan"),
        f"signed_recall@{k}": float((hits_up + hits_down) / denom_r) if denom_r > 0 else float("nan"),
        f"signed_direction_acc@{k}": float(sign_hits / denom_p) if denom_p > 0 else float("nan"),
        "n_pred_up_eval": len(p_up),
        "n_pred_down_eval": len(p_down),
        "mean_obs_residual_of_pred_up": float(np.mean(up_vals)) if up_vals else float("nan"),
        "mean_obs_residual_of_pred_down": float(np.mean(down_vals)) if down_vals else float("nan"),
    }


def perturbation_discrimination_score(
    obs_matrix: np.ndarray,
    pred_matrix: np.ndarray,
    metric: str = "l1",
) -> Tuple[float, np.ndarray]:
    """Perturbation specificity / discrimination score across N conditions (Section 30).
    For each condition i, measures fraction of other conditions j != i that are farther from pred_i than obs_i.
    """
    n = obs_matrix.shape[0]
    if n < 2:
        return float("nan"), np.array([float("nan")] * n)
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if metric == "l1":
            dists = np.mean(np.abs(obs_matrix - pred_matrix[i][None, :]), axis=1)
        else:
            dists = np.sqrt(np.mean((obs_matrix - pred_matrix[i][None, :]) ** 2, axis=1))
        self_d = dists[i]
        # Fraction of other conditions with strictly larger distance (0.5 for ties)
        others = np.delete(dists, i)
        scores[i] = (np.sum(others > self_d) + 0.5 * np.sum(others == self_d)) / (n - 1)
    return float(np.mean(scores)), scores


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap 95% CI and two-sided sign-flip permutation p-value for G = mean(A - B)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    n = len(diff)
    if n == 0:
        return {"n": 0, "mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "perm_p": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    obs_mean = float(diff.mean())
    # Two-sided paired sign-flip permutation test
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    perm_means = (diff[None, :] * signs).mean(axis=1)
    perm_p = float((np.sum(np.abs(perm_means) >= abs(obs_mean)) + 1) / (n_boot + 1))
    return {
        "n": int(n),
        "mean_diff": obs_mean,
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
        "perm_p": perm_p,
    }
