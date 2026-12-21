"""Deliberate Direct & Indirect Leakage-Injection Unit Tests (Problem 9 & Section 34).
Every injection test constructs a realistic subtle contamination and asserts that the
CellPerturb-Audit guards catch and reject it deterministically.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Set
import numpy as np
import pytest


def compute_vec_sha256(vec: np.ndarray) -> str:
    return hashlib.sha256(np.round(np.asarray(vec, dtype=np.float64), 8).tobytes()).hexdigest()


def verify_reference_lineage(
    lineage_rec: dict,
    actual_ref_vector: np.ndarray,
    permitted_dev_deltas: Dict[str, np.ndarray],
    forbidden_cids: Set[str],
    forbidden_donors: Set[str] | None = None,
) -> None:
    """Strictly verifies both declared lineage AND exact mathematical recomputation from permitted dev sources."""
    src_cids = set(lineage_rec.get("source_condition_ids", []))
    src_donors = set(lineage_rec.get("source_donors", []))
    split_mem = set(lineage_rec.get("split_membership", []))

    # 1. Direct condition leakage guard
    leaked_cids = src_cids & forbidden_cids
    if leaked_cids:
        raise AssertionError(f"DIRECT_LEAKAGE: forbidden conditions in lineage: {leaked_cids}")

    # 2. Direct split-membership guard
    if not split_mem.issubset({"development", "EXTERNAL_ONLY"}):
        raise AssertionError(f"SPLIT_LEAKAGE: forbidden split_membership {split_mem}")

    # 3. Donor-holdout guard (S4)
    if forbidden_donors:
        leaked_d = src_donors & forbidden_donors
        if leaked_d:
            raise AssertionError(f"DONOR_LEAKAGE: holdout donors present in reference: {leaked_d}")

    # 4. Indirect silent-contamination guard: recompute vector strictly from declared permitted dev sources
    if "development" in split_mem:
        missing = src_cids - set(permitted_dev_deltas.keys())
        if missing:
            raise AssertionError(f"UNKNOWN_SOURCE_CONDITIONS: {missing}")
        expected_vec = np.mean([permitted_dev_deltas[c] for c in lineage_rec["source_condition_ids"]], axis=0)
        expected_sha = compute_vec_sha256(expected_vec)
        actual_sha = compute_vec_sha256(actual_ref_vector)
        declared_sha = lineage_rec.get("vector_sha256")
        if actual_sha != expected_sha or declared_sha != expected_sha:
            raise AssertionError(
                f"INDIRECT_CONTAMINATION_DETECTED: vector hash {actual_sha[:12]} != recomputed dev-only hash {expected_sha[:12]}"
            )


def verify_feature_schema_leakage_free(feature_names: List[str]) -> None:
    """Rejects any post-perturbation / outcome-derived feature in B05 Ridge or B07 MLP."""
    forbidden_tokens = ("obs", "delta_obs", "knockdown_eff", "response_mag", "l2_norm", "y_true", "pert_expr", "replicate_agr")
    for fn in feature_names:
        low = fn.lower()
        for tok in forbidden_tokens:
            if tok in low:
                raise AssertionError(f"FEATURE_LEAKAGE: post-perturbation feature '{fn}' matched forbidden token '{tok}'")


def test_clean_dev_reference_passes():
    rng = np.random.default_rng(0)
    dev = {f"dev_{i}": rng.normal(size=100) for i in range(5)}
    ref_vec = np.mean(list(dev.values()), axis=0)
    rec = {
        "reference_id": "R5_dev",
        "source_condition_ids": list(dev.keys()),
        "source_donors": ["D1", "D2", "D3"],
        "split_membership": ["development"],
        "vector_sha256": compute_vec_sha256(ref_vec),
    }
    verify_reference_lineage(rec, ref_vec, dev, forbidden_cids={"test_1", "pilot_1"}, forbidden_donors={"D4"})


def test_direct_test_condition_injection_fails():
    rng = np.random.default_rng(1)
    dev = {f"dev_{i}": rng.normal(size=100) for i in range(5)}
    rec = {
        "reference_id": "R5_leaked",
        "source_condition_ids": list(dev.keys()) + ["test_1"],
        "source_donors": ["D1"],
        "split_membership": ["development"],
        "vector_sha256": "dummy",
    }
    with pytest.raises(AssertionError, match="DIRECT_LEAKAGE"):
        verify_reference_lineage(rec, np.zeros(100), dev, forbidden_cids={"test_1"})


def test_indirect_silent_mean_contamination_fails():
    """Subtle indirect leak: lineage claims dev_0..4 only, but actual reference vector silently averages in test_1!"""
    rng = np.random.default_rng(2)
    dev = {f"dev_{i}": rng.normal(size=100) for i in range(5)}
    test_1 = rng.normal(loc=0.5, size=100)
    contaminated_vec = np.mean(list(dev.values()) + [test_1], axis=0)
    rec = {
        "reference_id": "R5_silently_contaminated",
        "source_condition_ids": list(dev.keys()),
        "source_donors": ["D1"],
        "split_membership": ["development"],
        "vector_sha256": compute_vec_sha256(contaminated_vec),
    }
    with pytest.raises(AssertionError, match="INDIRECT_CONTAMINATION_DETECTED"):
        verify_reference_lineage(rec, contaminated_vec, dev, forbidden_cids={"test_1"})


def test_indirect_donor_holdout_injection_fails():
    rng = np.random.default_rng(3)
    dev = {"dev_0": rng.normal(size=50)}
    ref_vec = dev["dev_0"]
    rec = {
        "reference_id": "S4_donor_leaked",
        "source_condition_ids": ["dev_0"],
        "source_donors": ["D1", "D4"],  # D4 is holdout donor!
        "split_membership": ["development"],
        "vector_sha256": compute_vec_sha256(ref_vec),
    }
    with pytest.raises(AssertionError, match="DONOR_LEAKAGE"):
        verify_reference_lineage(rec, ref_vec, dev, forbidden_cids=set(), forbidden_donors={"D4"})


def test_post_perturbation_feature_injection_fails():
    valid_feats = ["target_gene_baseline_control_expr", "ext_k562_mean_delta", "library_GWAS"]
    verify_feature_schema_leakage_free(valid_feats)
    with pytest.raises(AssertionError, match="FEATURE_LEAKAGE"):
        verify_feature_schema_leakage_free(valid_feats + ["target_delta_obs"])
    with pytest.raises(AssertionError, match="FEATURE_LEAKAGE"):
        verify_feature_schema_leakage_free(valid_feats + ["observed_l2_norm"])
