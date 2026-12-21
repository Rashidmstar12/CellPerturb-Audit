"""Stage C.0 (v1.4) Regression Tests for C17, C20, C21, C22, and C23 Governance."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "07_src"))

from evaluation.stage_c_stats import (
    evaluate_e04a_pure_rank_null,
    evaluate_pie_de_auprc_with_baselines,
    paired_cluster_inference_v14,
)


def test_c17_pure_decoder_independent_without_replacement_null():
    """C17: Pure ranking null preserves exact top-K sign sequence & coverage without dev calibration."""
    rng = np.random.default_rng(7)
    G = 500
    genes = [f"G{i}" for i in range(G)]
    obs_res = np.zeros((2, G), dtype=np.float64)
    obs_res[0, :25] = np.linspace(5.0, 1.0, 25)
    obs_res[0, 25:50] = np.linspace(-5.0, -1.0, 25)
    obs_res[0, 50:] = rng.normal(0.0, 0.05, size=G - 50)
    obs_res[1] = -obs_res[0]

    # Cond 0: 10 exact top-50 hits (+5, -5) out of 10 emitted (incomplete coverage=0.20 at K=50)
    # Cond 1: 0 emitted (coverage=0.0)
    ranked = [
        tuple([(f"G{i}", +1) for i in range(5)] + [(f"G{25+i}", -1) for i in range(5)]),
        tuple(),
    ]
    res = evaluate_e04a_pure_rank_null(obs_res, genes, ranked, ks=(50,), n_null_draws=1000, seed=20261203)
    k50 = res["by_K"]["50"]
    assert k50["n_valid_conditional_dir"] == 1
    assert k50["per_cond_cov"] == [0.2, 0.0]
    assert k50["per_cond_sp"] == [0.2, 0.0]
    # Analytical expected SP@50 under without-replacement sampling for cond 0:
    # (5 * (25/500) + 5 * (25/500)) / 50 = 0.5 / 50 = 0.010
    assert k50["per_cond_pure_null_sp"][0] == pytest.approx(0.010, abs=0.0025)
    assert k50["per_cond_pure_null_sp"][1] == 0.0
    assert "without_replacement_1000_draws" in k50["null_design"]


def test_c20_pie_native_r0_artifact_and_de_auprc_comparator():
    """C20: PIE native-mpc R0 reference exists with exact 4 contexts and valid DE AUPRC comparator."""
    r0_p = ROOT / "05_references" / "pie_native_r0_replogle_nadig_mpc.npz"
    lin_p = ROOT / "05_references" / "pie_native_r0_lineage.json"
    assert r0_p.exists() and lin_p.exists()
    r0 = np.load(r0_p, allow_pickle=True)
    lin = json.loads(lin_p.read_text(encoding="utf-8"))
    assert set(lin["contexts"].keys()) == {"hepg2", "jurkat", "k562", "rpe1"}
    assert len(r0["genes"]) == 6642
    assert np.isfinite(r0["ref_R0_pie_native_mpc"]).all()

    # Check DE AUPRC baseline comparator
    de_tested = np.ones((2, 100), dtype=bool)
    de_true = np.zeros((2, 100), dtype=bool)
    de_true[:, :5] = True  # 5% prevalence
    perfect = np.zeros((2, 100), dtype=np.float64)
    perfect[:, :5] = 10.0
    const = np.zeros((2, 100), dtype=np.float64)
    au = evaluate_pie_de_auprc_with_baselines(de_true, de_tested, {"perfect": perfect, "const": const})
    assert au["actual_de_prevalence_mean"] == pytest.approx(0.05, abs=1e-6)
    assert au["perfect_auprc_mean"] == pytest.approx(1.0, abs=1e-6)
    assert au["const_auprc_mean"] == pytest.approx(0.05, abs=1e-6)


def test_c21_macrophage_partition_counts_reconciled():
    """C21: GSE327644 locked splits match exact 277 dev / 110 val / 167 sealed_final_test = 554."""
    sp = pd.read_csv(ROOT / "09_analysis" / "cohort_gse327644" / "gse327644_locked_splits.tsv", sep="\t")
    vc = sp["split"].value_counts().to_dict()
    assert vc == {"development": 277, "validation_benchmark": 110, "sealed_final_test": 167}
    assert len(sp) == 554


def test_c22_cluster_se_matches_observation_vs_cluster_estimand():
    """C22: Equal cluster sizes yield identical SEs; unequal cluster sizes yield exact matched ratio SE."""
    # Case 1: Equal cluster sizes (10 clusters x 2 obs) -> both estimands & SEs MUST agree bit-for-bit!
    rng = np.random.default_rng(99)
    a_eq = rng.normal(0.1, 0.2, size=20)
    b_eq = np.zeros(20)
    c_eq = [i // 2 for i in range(20)]
    r_cl = paired_cluster_inference_v14(a_eq, b_eq, cluster_ids=c_eq, estimand="cluster_equal_weighted", n_resamples=1000, seed=1)
    r_ob = paired_cluster_inference_v14(a_eq, b_eq, cluster_ids=c_eq, estimand="observation_weighted", n_resamples=1000, seed=1)
    assert r_cl["unequal_cluster_sizes"] is False
    assert r_cl["mean_diff"] == pytest.approx(r_ob["mean_diff"], abs=1e-5)
    assert r_cl["se_matched_to_estimand"] == pytest.approx(r_ob["se_matched_to_estimand"], abs=1e-5)

    # Case 2: Unequal cluster sizes (cluster 0 has 10 obs of +1.0; clusters 1..9 have 1 obs of 0.0)
    a_un = np.array([1.0] * 10 + [0.0] * 9)
    b_un = np.zeros(19)
    c_un = [0] * 10 + list(range(1, 10))
    u_cl = paired_cluster_inference_v14(a_un, b_un, cluster_ids=c_un, estimand="cluster_equal_weighted", n_resamples=1000, seed=1)
    u_ob = paired_cluster_inference_v14(a_un, b_un, cluster_ids=c_un, estimand="observation_weighted", n_resamples=1000, seed=1)
    assert u_cl["unequal_cluster_sizes"] is True
    assert u_cl["mean_diff"] == pytest.approx(0.10, abs=1e-5)       # 1/10 cluster mean
    assert u_ob["mean_diff"] == pytest.approx(10.0 / 19.0, abs=1e-5) # 10/19 observation-weighted mean
    assert u_ob["se_method"] == "exact_linearized_ratio_cluster_SE"
    assert "exchangeability/symmetry" in u_ob["symmetry_assumption"]


def test_stage_c3_refuses_unblinding_without_valid_prediction_freeze(tmp_path):
    """Governance guard: Stage C.3 MUST refuse to run unless PREDICTION_FREEZE_SHA256.json exists and matches."""
    from evaluation.evaluate_stage_c_confirmatory import verify_prediction_freeze

    with pytest.raises(RuntimeError, match="GOVERNANCE STOP"):
        verify_prediction_freeze(tmp_path)

