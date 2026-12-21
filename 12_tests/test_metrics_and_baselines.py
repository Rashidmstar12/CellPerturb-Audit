"""Unit tests for B01-B09 baselines and Section 30 evaluation metrics."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "07_src"))
from baselines.statistical_baselines import (
    b01_no_change,
    b02_global_mean_shift,
    b04_perturbation_cross_context_mean,
    b08_shuffled_residual,
    b09_replicate_agreement,
)
from evaluation.metrics import (
    safe_pearson,
    signed_precision_recall_at_k,
    perturbation_discrimination_score,
    paired_bootstrap_ci,
)


def test_constant_vector_returns_nan():
    assert np.isnan(safe_pearson(np.zeros(20), np.arange(20, dtype=float)))
    assert np.isnan(b09_replicate_agreement(np.zeros(10), np.ones(10)))


def test_signed_precision_recall_exact_match():
    genes = [f"G{i}" for i in range(20)]
    r = np.linspace(-1.0, 1.0, 20)
    pred_up = ["G19", "G18", "G17"]
    pred_down = ["G0", "G1", "G2"]
    res = signed_precision_recall_at_k(r, genes, pred_up, pred_down, k=3, true_top_k=3)
    assert res["signed_precision@3"] == 1.0
    assert res["signed_recall@3"] == 1.0
    assert res["signed_direction_acc@3"] == 1.0


def test_discrimination_and_bootstrap():
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(10, 50))
    pds_perfect, _ = perturbation_discrimination_score(obs, obs)
    assert pds_perfect == 1.0
    ci = paired_bootstrap_ci(np.ones(20) * 0.5, np.ones(20) * 0.2, n_boot=500)
    assert ci["mean_diff"] > 0.29 and ci["ci_low"] > 0.0 and ci["perm_p"] < 0.05


def test_baselines_shapes():
    dev = np.ones((5, 10)) * 0.3
    assert np.allclose(b01_no_change(10), 0.0)
    assert np.allclose(b02_global_mean_shift(dev), 0.3)
    d, found = b04_perturbation_cross_context_mean("MYC", {"MYC": np.arange(10.0)})
    assert found and d.shape == (10,)
    shuf_d, shuf_r = b08_shuffled_residual(np.zeros(10), np.arange(10.0), seed=1)
    assert shuf_d.shape == (10,) and set(shuf_r) == set(range(10))
