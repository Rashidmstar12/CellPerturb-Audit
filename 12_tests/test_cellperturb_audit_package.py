"""Tests for the installable, model-agnostic `cellperturb_audit` package and CLI."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SRC_LEGACY = REPO / "07_src"
if str(SRC_LEGACY) not in sys.path:
    sys.path.insert(0, str(SRC_LEGACY))

from evaluation.canonical_parser import parse_cellgemma_output
from evaluation.stage_c_stats import (
    effective_clipped_reference as legacy_clipped_ref,
    paired_cluster_inference_v14 as legacy_cluster_inf,
    pearson_nan as legacy_pearson,
    spearman_nan as legacy_spearman,
)
from evaluation.stage_d_nb45_v19_second_depth_remediation import (
    fast_sp50 as legacy_fast_sp50,
    sp50_from_signed_lists as legacy_sp50_lists,
)

from cellperturb_audit import (
    AuditConfig,
    AuditDataset,
    PredictionBundle,
    audit_predictions,
    centroid_accuracy,
    cli,
    donor_moderated_t_de,
    dynamic_range_fraction,
    effective_clipped_reference,
    interpolated_duplicate_prediction,
    model_recovery_fraction,
    paired_cluster_inference,
    parse_signed_gene_output,
    pearson_nan,
    run_control_suite,
    safe_sp_at_k,
    spearman_nan,
    sp_at_k_from_signed_lists,
    weighted_delta_r2,
    weighted_mse,
    weighted_residual_cosine,
)


def test_numerical_parity_with_legacy_evaluation():
    rng = np.random.default_rng(42)
    x = rng.normal(size=200)
    y = 0.7 * x + rng.normal(scale=0.3, size=200)
    assert abs(pearson_nan(x, y) - legacy_pearson(x, y)) < 1e-12
    assert abs(spearman_nan(x, y) - legacy_spearman(x, y)) < 1e-12

    ctrl = np.abs(rng.normal(loc=0.5, scale=0.4, size=(12, 80)))
    ref = rng.normal(loc=-0.3, scale=0.2, size=(12, 80))
    eff_new, _ = effective_clipped_reference(ctrl, ref)
    eff_old, _ = legacy_clipped_ref(ctrl, ref)
    assert np.max(np.abs(eff_new - eff_old)) < 1e-12

    obs_res = rng.normal(size=(12, 80))
    pred_res = 0.5 * obs_res + rng.normal(scale=0.5, size=(12, 80))
    sp_new, vec_new = safe_sp_at_k(obs_res, pred_res, k=15)
    sp_old, vec_old = legacy_fast_sp50(obs_res, pred_res, k=15)
    assert abs(sp_new - sp_old) < 1e-12
    assert np.max(np.abs(np.array(vec_new) - np.array(vec_old))) < 1e-12

    genes = [f"G{i}" for i in range(80)]
    slists = [[(genes[i], 1 if i % 2 == 0 else -1) for i in range(20)] for _ in range(12)]
    sl_new, sl_vn = sp_at_k_from_signed_lists(obs_res, genes, slists, k=15)
    sl_old, sl_vo = legacy_sp50_lists(obs_res, genes, slists, k=15)
    assert abs(sl_new - sl_old) < 1e-12
    assert np.max(np.abs(np.array(sl_vn) - np.array(sl_vo))) < 1e-12

    vals_a = rng.normal(loc=0.08, scale=0.04, size=24)
    vals_b = rng.normal(loc=0.02, scale=0.03, size=24)
    clusters = [f"T{i % 8}" for i in range(24)]
    for est in ("cluster_equal_weighted", "observation_weighted"):
        inf_new = paired_cluster_inference(vals_a, vals_b, clusters, estimand=est, n_resamples=500, seed=7)
        inf_old = legacy_cluster_inf(vals_a, vals_b, clusters, estimand=est, n_resamples=500, seed=7)
        for key in ("mean_a", "mean_b", "mean_diff", "se_matched_to_estimand", "ci95_low", "ci95_high", "mc_perm_p_two_sided"):
            assert abs(inf_new[key] - inf_old[key]) < 1e-12


def test_canonical_parser_parity():
    genes = ["INS", "PDX1", "NKX6-1", "TP53", "MYC"]
    vocab = genes + ["ACTB"]
    raw = "+INS -PDX1 +INS -INS +ACTB +NOTAGENE + foo -"
    p_new = parse_signed_gene_output(raw, genes, conflict_policy="first_emitted_sign_wins", model_vocab=vocab)
    p_old = parse_cellgemma_output(raw, genes, conflict_policy="first_emitted_sign_wins", model_vocab=vocab)
    assert p_new.to_audit_dict() == p_old.to_audit_dict()


def test_calibrated_metrics_invariants():
    rng = np.random.default_rng(123)
    obs = rng.normal(size=(30, 120))
    # Distinct perturbations -> oracle CA must be 1.0 under L1, L2, cosine
    for m in ("l1", "l2", "cosine"):
        ca_oracle, _ = centroid_accuracy(obs, obs, metric=m)
        assert abs(ca_oracle - 1.0) < 1e-12
        ca_zero, _ = centroid_accuracy(obs, np.zeros_like(obs), metric=m)
        assert abs(ca_zero - 0.5) < 1e-12

    # Shuffled predictions -> CA near 0.5 & precomputed D[perm] parity < 1e-12
    from cellperturb_audit.calibrated import _pairwise_distance, centroid_accuracy_from_distance

    dist_l2 = _pairwise_distance(obs, obs, metric="l2")
    perm = rng.permutation(30)
    ca_fast, vec_fast = centroid_accuracy_from_distance(dist_l2[perm])
    ca_slow, vec_slow = centroid_accuracy(obs, obs[perm], metric="l2")
    assert abs(ca_fast - ca_slow) < 1e-12
    assert np.max(np.abs(vec_fast - vec_slow)) < 1e-12

    shuf_cas = [centroid_accuracy_from_distance(dist_l2[rng.permutation(30)])[0] for _ in range(50)]
    assert 0.42 <= np.mean(shuf_cas) <= 0.58

    # Weighted R^2_delta and DRF bounds
    w = np.abs(obs)
    wr2_oracle, _ = weighted_delta_r2(obs, obs, w)
    wr2_zero, _ = weighted_delta_r2(obs, np.zeros_like(obs), w)
    assert abs(wr2_oracle - 1.0) < 1e-12
    assert abs(wr2_zero - 0.0) < 1e-12

    pos = interpolated_duplicate_prediction(obs, w)
    wr2_pos, _ = weighted_delta_r2(obs, pos, w)
    drf = dynamic_range_fraction(wr2_pos, 0.0, 1.0)
    assert 0.0 < drf <= 1.0
    assert abs(model_recovery_fraction(wr2_pos, 0.0, wr2_pos) - 1.0) < 1e-12
    assert abs(model_recovery_fraction(0.0, 0.0, wr2_pos) - 0.0) < 1e-12
    # P0-2 regression: non-positive positive-control denominator must yield NaN (no sign inversion)
    assert np.isnan(model_recovery_fraction(-3.73, 0.0, -0.63))
    assert np.isnan(model_recovery_fraction(-0.5, 0.0, 0.0))

    wmse_oracle, _ = weighted_mse(obs, obs, w)
    assert wmse_oracle == 0.0
    wcos_oracle, _ = weighted_residual_cosine(obs, obs, w)
    assert abs(wcos_oracle - 1.0) < 1e-12


def test_donor_moderated_t_and_controls():
    rng = np.random.default_rng(99)
    # 4 donors x 5 targets x 60 genes with strong true signal in first 3 genes
    eff = rng.normal(scale=0.1, size=(4, 5, 60))
    eff[:, :, :3] += 2.0
    de = donor_moderated_t_de(eff, prior_df=4.0, fdr_thresh=0.05)
    assert de["calls"][:, :3].all()

    genes = [f"G{i}" for i in range(60)]
    ctrl = np.abs(rng.normal(loc=1.0, scale=0.3, size=(10, 60)))
    ref = rng.normal(scale=0.2, size=(10, 60))
    obs_delta = ref + rng.normal(scale=0.5, size=(10, 60))
    ds = AuditDataset("synth", obs_delta, ctrl, ref, genes, dev_residual_sd=np.linspace(0.1, 2.0, 60))
    ctrls = run_control_suite(ds, baseline_pred_res=rng.normal(scale=0.5, size=(10, 60)), k=10, n_shuffle_perms=20, n_hvg_draws=20)
    assert ctrls["C1_reference_only"]["passed"] is True
    assert ctrls["C4_sign_reversal"]["passed"] is True
    assert ctrls["C5_truncation"]["passed"] is True


def test_cli_end_to_end_synthetic(tmp_path: Path):
    rng = np.random.default_rng(2026)
    n, g = 12, 80
    genes = [f"G{i}" for i in range(g)]
    ctrl = np.abs(rng.normal(loc=1.0, scale=0.3, size=(n, g)))
    ref = rng.normal(scale=0.2, size=(n, g))
    obs_res = rng.normal(scale=0.5, size=(n, g))
    obs_delta = np.maximum(0.0, ctrl + ref) - ctrl + obs_res
    pred_delta = np.maximum(0.0, ctrl + ref) - ctrl + 0.6 * obs_res + rng.normal(scale=0.3, size=(n, g))

    ds_p = tmp_path / "dataset.npz"
    pr_p = tmp_path / "preds.npz"
    out_d = tmp_path / "out"
    np.savez(ds_p, obs_delta=obs_delta, ctrl_expr=ctrl, ref_delta=ref, genes=np.array(genes), dev_residual_sd=np.full(g, 0.5))
    np.savez(pr_p, pred_delta=pred_delta)

    rc = cli.main(["audit", "--dataset", str(ds_p), "--predictions", str(pr_p), "--model-name", "SynthModel", "--out", str(out_d), "--top-k", "10", "--n-perms", "20", "--n-hvg-draws", "10", "--n-resamples", "200", "--with-controls"])
    assert rc == 0
    card_j = json.loads((out_d / "audit_card.json").read_text(encoding="utf-8"))
    assert card_j["audit"]["model"] == "SynthModel"
    assert card_j["audit"]["layer4_calibrated_metrics"]["ca_l2_raw"] > 0.7
    assert (out_d / "audit_card.md").exists()

    # Also test verify-paper against the real repo
    rc_v = cli.main(["verify-paper", "--repo-root", str(REPO)])
    assert rc_v == 0
