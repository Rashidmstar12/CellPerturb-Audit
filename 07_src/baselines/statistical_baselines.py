"""Mandatory statistical baselines B01-B09 for CellPerturb-Audit (Section 5 & Track A/B)."""
from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.metrics.pairwise import cosine_similarity


def b01_no_change(n_genes: int) -> np.ndarray:
    """B01: Zero-change baseline (predicted delta = 0)."""
    return np.zeros(n_genes, dtype=np.float64)


def b02_global_mean_shift(permitted_deltas: np.ndarray) -> np.ndarray:
    """B02: Global average perturbation response across all permitted reference perturbations."""
    if permitted_deltas.ndim != 2 or len(permitted_deltas) == 0:
        raise ValueError("permitted_deltas must be non-empty 2D array (n_conditions, n_genes)")
    return np.mean(permitted_deltas, axis=0, dtype=np.float64)


def b03_context_specific_mean(target_dev_deltas: np.ndarray) -> np.ndarray:
    """B03: Context-specific mean response from permitted target-context development data only."""
    if target_dev_deltas.ndim != 2 or len(target_dev_deltas) == 0:
        raise ValueError("B03 requires non-empty target-context development perturbations (unsupported at R0)")
    return np.mean(target_dev_deltas, axis=0, dtype=np.float64)


def b04_perturbation_cross_context_mean(
    pert_gene: str,
    external_pert_bank: Dict[str, np.ndarray],
    fallback_global_mean: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, bool]:
    """B04: Perturbation-specific mean response across external cellular contexts.
    Returns (predicted_delta, found_in_bank).
    """
    key = pert_gene.upper()
    if key in external_pert_bank:
        return np.asarray(external_pert_bank[key], dtype=np.float64), True
    if fallback_global_mean is not None:
        return np.asarray(fallback_global_mean, dtype=np.float64), False
    raise KeyError(f"Perturbation {key} not present in external cross-context bank")


def b05_ridge_matched_features(
    X_train: np.ndarray,
    Y_train_delta: np.ndarray,
    X_test: np.ndarray,
    alpha: float = 10.0,
) -> np.ndarray:
    """B05: Multi-output Ridge regression on matched biological/perturbation features (dev-only fit)."""
    model = Ridge(alpha=alpha, random_state=42)
    model.fit(X_train, Y_train_delta)
    return model.predict(X_test)


def b06_knn_perturbation(
    X_train: np.ndarray,
    Y_train_delta: np.ndarray,
    X_test: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    """B06: Cosine nearest-neighbor perturbation response predictor."""
    k_eff = min(k, len(X_train))
    sims = cosine_similarity(X_test, X_train)
    preds = np.zeros((X_test.shape[0], Y_train_delta.shape[1]), dtype=np.float64)
    for i in range(X_test.shape[0]):
        top_idx = np.argsort(sims[i])[::-1][:k_eff]
        w = np.maximum(sims[i, top_idx], 0.0)
        if w.sum() <= 1e-12:
            preds[i] = Y_train_delta[top_idx].mean(axis=0)
        else:
            preds[i] = np.average(Y_train_delta[top_idx], axis=0, weights=w)
    return preds


def b07_residual_mlp(
    X_train: np.ndarray,
    Y_train_residual: np.ndarray,
    X_test: np.ndarray,
    reference_delta: np.ndarray,
    hidden_layer_sizes: Tuple[int, ...] = (128, 64),
    seed: int = 42,
    max_iter: int = 200,
) -> Tuple[np.ndarray, np.ndarray]:
    """B07: Matched-input residual MLP predicting residual r = delta - ref_delta (dev-only fit).
    Returns (predicted_delta, predicted_residual).
    """
    mlp = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        alpha=1e-2,
        early_stopping=len(X_train) >= 15,
        max_iter=max_iter,
        random_state=seed,
    )
    mlp.fit(X_train, Y_train_residual)
    pred_res = mlp.predict(X_test)
    if pred_res.ndim == 1:
        pred_res = pred_res[None, :]
    pred_delta = pred_res + reference_delta[None, :]
    return pred_delta, pred_res


def b08_shuffled_residual(
    reference_delta: np.ndarray,
    source_residual: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """B08: Diagnostic shuffled-residual stress test (permutes residual gene identities)."""
    rng = np.random.default_rng(seed)
    shuf_res = rng.permutation(np.asarray(source_residual, dtype=np.float64))
    return np.asarray(reference_delta, dtype=np.float64) + shuf_res, shuf_res


def b09_replicate_agreement(rep_a_delta: np.ndarray, rep_b_delta: np.ndarray) -> float:
    """B09: Empirical replicate agreement (Pearson correlation between matched experimental replicates)."""
    a = np.asarray(rep_a_delta, dtype=np.float64)
    b = np.asarray(rep_b_delta, dtype=np.float64)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
