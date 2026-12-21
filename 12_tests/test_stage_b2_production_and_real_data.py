"""Stage B.2 Production Evaluation & Real-Data Leakage Audit Test Suite (C03-C10, M11).

Exercises the EXACT production functions in `canonical_parser.py` and `evaluate_stage_b2.py`,
AND verifies real experimental reference vectors, SHA256 lineage manifests, split partitions,
and outcome-blind governance on actual on-disk project artifacts (not synthetic fixtures alone!).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "07_src" / "evaluation"))

from canonical_parser import parse_cellgemma_output
from evaluate_stage_b2 import (
    effective_clipped_reference,
    evaluate_e04a_unified,
    paired_mc_bootstrap_and_perm,
    pearson_nan,
    reconstruct_dev_calibrated_canonical,
    spearman_nan,
)


def test_canonical_parser_preserves_emission_order_and_detects_contradictions():
    """C03: Exact emission order preserved across + and -; contradictions counted & handled consistently."""
    valid = ["GENE1", "GENE2", "GENE3", "GENE4"]
    # GENE2 emitted as -GENE2 FIRST, then later as +GENE2 (contradiction!)
    # GENE1 emitted as +GENE1 twice (same-sign duplicate)
    raw = "-GENE2 +GENE1 +GENE1 +OOVGENE + - +GENE2 women -GENE3"

    p_first = parse_cellgemma_output(raw, valid, conflict_policy="first_emitted_sign_wins")
    assert list(p_first.ordered_signed) == [("GENE2", -1), ("GENE1", +1), ("GENE3", -1)]
    assert list(p_first.pred_up) == ["GENE1"]
    assert list(p_first.pred_down) == ["GENE2", "GENE3"]
    assert p_first.n_same_sign_duplicates == 1
    assert p_first.n_cross_sign_contradictions == 1
    assert list(p_first.contradictory_genes) == ["GENE2"]
    assert p_first.n_oov_signed_tokens == 1
    assert p_first.n_bare_sign_tokens == 2
    assert p_first.n_invalid_nonsigned_tokens == 1

    p_excl = parse_cellgemma_output(raw, valid, conflict_policy="exclude_contradictory")
    assert list(p_excl.ordered_signed) == [("GENE1", +1), ("GENE3", -1)]
    assert "GENE2" not in p_excl.pred_up and "GENE2" not in p_excl.pred_down
    assert p_excl.n_cross_sign_contradictions == 1


def test_production_correlations_return_nan_on_constant_vectors():
    """C10: Production pearson_nan & spearman_nan MUST return NaN (never 0.0!) for constant inputs."""
    obs = np.array([1.0, -0.5, 0.2, 0.8, -0.1])
    zeros = np.zeros_like(obs)
    const = np.full_like(obs, 3.14)
    assert math.isnan(pearson_nan(obs, zeros))
    assert math.isnan(pearson_nan(obs, const))
    assert math.isnan(spearman_nan(obs, zeros))
    assert math.isnan(spearman_nan(zeros, obs))

    # Paired bootstrap drops NaN pairs instead of imputing zero
    res = paired_mc_bootstrap_and_perm([float("nan"), 0.2, 0.3, 0.4], [0.1, 0.1, 0.1, 0.1], n_boot=200)
    assert res["n_total"] == 4
    assert res["n_valid_pairs"] == 3
    assert res["test_type"] == "monte_carlo_sign_flip_permutation"


def test_e04a_signed_precision_uses_identical_denominator_K_even_when_incomplete():
    """C05: Incomplete outputs (<K valid genes) MUST still divide Signed Precision@K by K, not len(sub)."""
    genes = [f"G{i}" for i in range(100)]
    obs_res = np.zeros((1, 100), dtype=np.float64)
    obs_res[0, :20] = np.linspace(5.0, 1.0, 20)
    obs_res[0, 20:] = -0.01
    # Model outputs ONLY 2 perfect positive genes (top-2 of obs_res) -> hits=2
    incomplete_seq = [[("G0", +1), ("G1", +1)]]
    res = evaluate_e04a_unified(obs_res, genes, incomplete_seq, ks=(20,), n_null_perms=20)
    k20 = res["by_K"]["20"]
    # Must be 2/20 = 0.10, NOT 2/2 = 1.00!
    assert abs(k20["signed_precision"] - 0.10) < 1e-9
    assert abs(k20["output_coverage"] - 0.10) < 1e-9
    assert abs(k20["directional_accuracy"] - 1.0) < 1e-9


def test_effective_clipped_reference_matches_nonnegative_baseline():
    """C06: Effective clipped baseline equals max(0, C + mu) - C and counts clipped genes accurately."""
    ctrl = np.array([[0.1, 0.0, 2.0, 0.5]])
    mu = np.array([-0.3, -0.1, -0.5, +0.4])
    eff, audit = effective_clipped_reference(ctrl, mu)
    expected = np.maximum(0.0, ctrl + mu[None, :]) - ctrl
    np.testing.assert_allclose(eff, expected, atol=1e-12)
    assert audit["mean_clipped_genes_per_condition"] == 2.0
    assert abs(eff[0, 0] - (-0.1)) < 1e-12
    assert abs(eff[0, 1] - 0.0) < 1e-12


def test_real_experimental_gse273677_reference_vectors_and_lineage_integrity():
    """M11: Exercise leakage & SHA256 lineage guards on ACTUAL GSE273677 project files."""
    ref_npz_path = ROOT / "05_references" / "pilot_references_gse273677.npz"
    lin_path = ROOT / "09_analysis" / "nb07b_corrections" / "gse273677_reference_lineage.json"
    prompts_path = ROOT / "05_references" / "pilot_prompts_gse273677.json"
    splits_path = ROOT / "04_splits" / "gse273677_locked_splits.tsv"
    if not (ref_npz_path.exists() and lin_path.exists() and prompts_path.exists()):
        pytest.skip("Real GSE273677 artifacts not present")

    refs = np.load(ref_npz_path, allow_pickle=True)
    lineage = json.loads(lin_path.read_text(encoding="utf-8"))
    splits = pd.read_csv(splits_path, sep="\t")
    prompts_bundle = json.loads(prompts_path.read_text(encoding="utf-8"))

    # 1. Verify ZERO observed outcome keys in actual CellGemma prompt bundle
    for rec in prompts_bundle["prompts"]:
        for forbidden in ("observed_delta", "obs_delta", "true_delta", "pert_expr", "target_delta_obs"):
            assert forbidden not in rec, f"Forbidden outcome key {forbidden} found in real prompt bundle!"

    # 2. Verify actual lineage manifest lists strictly permitted splits & non-empty SHA256 hashes
    sealed_ids = set(splits.loc[splits["split"] == "sealed_final_test", "condition_id"].astype(str))
    pilot_ids = set(splits.loc[splits["split"] == "pilot_eval", "condition_id"].astype(str))
    for entry in lineage:
        src_ids = set(str(x) for x in entry.get("source_condition_ids", []))
        assert src_ids.isdisjoint(sealed_ids), f"SEALED TEST LEAKAGE in {entry['reference_id']}"
        assert src_ids.isdisjoint(pilot_ids), f"PILOT EVAL LEAKAGE in {entry['reference_id']}"
        assert len(entry["vector_sha256"]) == 64

    # 3. Verify SHA256 of actual R0 and R5 vectors in pilot_references_gse273677.npz match lineage JSON!
    by_rid = {e["reference_id"]: e["vector_sha256"] for e in lineage}
    if "R5_target_dev_mean" in by_rid:
        actual_sha_r5 = hashlib.sha256(np.round(refs["ref_R5_target_dev_mean"].astype(np.float64), 8).tobytes()).hexdigest()
        assert actual_sha_r5 == by_rid["R5_target_dev_mean"], "Real R5 reference vector SHA256 mismatch!"
    if "R0_external_crispri_mean" in by_rid:
        actual_sha_r0 = hashlib.sha256(np.round(refs["ref_R0_external_crispri_mean"].astype(np.float64), 8).tobytes()).hexdigest()
        assert actual_sha_r0 == by_rid["R0_external_crispri_mean"], "Real R0 reference vector SHA256 mismatch!"


def test_real_gse327644_and_gse314342_splits_and_outcome_blind_governance():
    """C08 & M11: Verify real split disjointness on GSE327644 and outcome-blindness on GSE314342 v1.2."""
    s327 = ROOT / "09_analysis" / "cohort_gse327644" / "gse327644_locked_splits.tsv"
    if s327.exists():
        df = pd.read_csv(s327, sep="\t")
        assert df["perturbation_gene"].nunique() == len(df)
        l327 = json.loads((ROOT / "09_analysis" / "cohort_gse327644" / "gse327644_reference_lineage.json").read_text(encoding="utf-8"))
        sealed = set(df.loc[df["split"] == "sealed_final_test", "perturbation_gene"].astype(str))
        for e in l327:
            assert set(str(x) for x in e.get("source_condition_ids", [])).isdisjoint(sealed)

    # Check expanded v1.2 outcome-blind T-cell splits once downloaded
    s314_v12 = ROOT / "09_analysis" / "cohort_gse314342_v12" / "gse314342_v12_outcome_blind_splits.tsv"
    if s314_v12.exists():
        df12 = pd.read_csv(s314_v12, sep="\t")
        # Public splits file MUST NOT contain ANY post-perturbation outcome columns!
        for forbidden_col in ("target_delta_obs", "delta_l2_norm", "b09_cross_donor_all", "b09_cross_donor_top500"):
            assert forbidden_col not in df12.columns, f"Outcome column {forbidden_col} leaked into v1.2 public T-cell splits!"
        # Dev+val QC file MUST NOT contain ANY v1_2_outcome_blind_test genes!
        qc12_p = ROOT / "09_analysis" / "cohort_gse314342_v12" / "gse314342_v12_dev_val_ONLY_qc.tsv"
        if qc12_p.exists():
            qc12 = pd.read_csv(qc12_p, sep="\t")
            blind_genes = set(df12.loc[df12["split"] == "v1_2_outcome_blind_test", "perturbation_gene"].astype(str))
            assert set(qc12["perturbation_gene"].astype(str)).isdisjoint(blind_genes), "Blind test genes leaked into QC table!"
