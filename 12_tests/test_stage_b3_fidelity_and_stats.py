"""Stage B.3 (v1.3) Regression, Official-Decoder Parity, Resampling, and Governance Tests.

Covers mandatory Section 10A/B/D/E test requirements:
  - A5/A6: Official truncation-aware ExpressionDecoder 550-gene floor regression tests
           AND direct bit-exact parity comparison against Google's bundled engine.py ExpressionDecoder.
  - B4:    Explicit separation of conditional directional accuracy (hits/n_emitted),
           coverage-adjusted directional accuracy (hits/K), and output coverage (n_emitted/K).
  - B5:    Separation of valid CellGemma KG genes absent from dataset vs true model-vocabulary violations.
  - D4:    Cluster-aware paired bootstrap & cluster-aware sign-flip permutation test behavior.
  - D8:    Strict subset nesting verification across 20 seeded permutations (R1 c R2 c R3 c R4 c R5).
  - E6/E1: Real-data source-array recomputation of ref_R5 == mean(dev_delta), verified 0 overlap between
           old 57 exposed T-cell targets and frozen 60 blind T-cell targets, >=50 cells in all 4 donors,
           and 0 cross-dataset target gene overlap across all 249 confirmatory test targets.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "07_src"))

from evaluation.canonical_parser import parse_cellgemma_output
from evaluation.evaluate_stage_b3 import (
    build_official_decoder_features,
    compute_genuinely_nested_reference_draws,
    evaluate_e04a_v13,
    paired_cluster_bootstrap_and_perm,
)


def _load_official_google_expression_decoder_class():
    """Extract and load the exact ExpressionDecoder class directly from Google's bundled engine.py."""
    engine_path = ROOT / "02_manifests" / "nb01_out" / "raw_docs" / "cellgemma_space" / "engine.py"
    assert engine_path.exists(), f"Missing bundled Google engine.py at {engine_path}"
    src = engine_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ExpressionDecoder"
    )
    cls_src = ast.get_source_segment(src, cls_node)
    assert cls_src is not None
    ns: dict = {"torch": torch, "nn": torch.nn}
    exec(compile(cls_src, str(engine_path), "exec"), ns)
    return ns["ExpressionDecoder"], src


# ---------------------------------------------------------------------------
# A5 & A6: Official Decoder Truncation Floor & Direct Parity vs Google engine.py
# ---------------------------------------------------------------------------

def test_official_decoder_truncation_floor_under_550_and_non_truncated():
    """C11/A5: Truncated outputs with <550 up or down genes MUST apply eff=550; non-truncated MUST NOT."""
    genes = [f"G{i}" for i in range(1000)]
    g2i = {g: i for i, g in enumerate(genes)}
    baseline = np.linspace(0.1, 2.0, 1000, dtype=np.float32)
    up_short = [f"G{i}" for i in range(120)]
    dn_short = [f"G{i}" for i in range(200, 280)]  # 80 down

    # Truncated with official floor enabled -> eff_up=550, eff_dn=550
    f_tr, c_tr, idxs_tr = build_official_decoder_features(up_short, dn_short, baseline, g2i, is_truncated=True, apply_truncation_floor=True)
    assert f_tr.shape == (200, 12)
    assert np.all(f_tr[:, 2] == 550.0)
    assert np.all(f_tr[:, 3] == 550.0)
    assert idxs_tr[0] == 0 and idxs_tr[120] == 200
    assert np.isclose(c_tr[0], baseline[0])

    # Non-truncated -> eff_up=120, eff_dn=80 (NO 550 floor applied!)
    f_nt, _, _ = build_official_decoder_features(up_short, dn_short, baseline, g2i, is_truncated=False, apply_truncation_floor=True)
    assert np.all(f_nt[:, 2] == 120.0)
    assert np.all(f_nt[:, 3] == 80.0)

    # Truncated with >=550 up (600) and <550 down (100) -> eff_up=600, eff_dn=550!
    up_long = [f"G{i}" for i in range(600)]
    dn_mid = [f"G{i}" for i in range(700, 800)]
    f_mix, _, _ = build_official_decoder_features(up_long, dn_mid, baseline, g2i, is_truncated=True, apply_truncation_floor=True)
    assert np.all(f_mix[:, 2] == 600.0)
    assert np.all(f_mix[:, 3] == 550.0)


def test_direct_bit_exact_parity_against_google_bundled_engine_py():
    """A6: Verify our feature builder + decoder produces bit-exact outputs identical to Google's engine.py."""
    OfficialExpressionDecoder, engine_src = _load_official_google_expression_decoder_class()
    assert "max(len(up), 550) if is_truncated else len(up)" in engine_src
    assert "max(len(down), 550) if is_truncated else len(down)" in engine_src

    torch.manual_seed(20261203)
    dec = OfficialExpressionDecoder(input_dim=12, hidden_dims=[32, 16]).eval()

    genes = [f"GENE{i}" for i in range(700)]
    g2i = {g: i for i, g in enumerate(genes)}
    rng = np.random.default_rng(42)
    ctrl_expr = rng.uniform(0.0, 4.0, size=len(genes)).astype(np.float32)
    ref_delta = rng.normal(0.0, 0.2, size=len(genes)).astype(np.float32)
    baseline = np.maximum(0.0, ctrl_expr + ref_delta)

    # Construct raw text with <550 up, <550 down, duplicates, cross-sign contradiction, OOV, and bare sign
    raw_text = " ".join(
        [f"+GENE{i}" for i in range(150)]
        + [f"-GENE{i}" for i in range(300, 420)]
        + ["-GENE0", "+GENE1", "+HALLUCINATED", "-", "+"]
    )

    for is_truncated in (True, False):
        # 1. Exact Google engine.py inline logic (lines 742-781)
        up_g, dn_g, seen = [], [], set()
        for tok in raw_text.split():
            if len(tok) < 2 or tok[0] not in ("+", "-"):
                continue
            sym = tok[1:].upper()
            if sym in g2i and sym not in seen:
                seen.add(sym)
                if tok[0] == "+":
                    up_g.append(sym)
                else:
                    dn_g.append(sym)
        eff_up = float(max(len(up_g), 550) if is_truncated else len(up_g))
        eff_dn = float(max(len(dn_g), 550) if is_truncated else len(dn_g))
        task_oh = [0.0] * 7 + [1.0]
        feats_g, cvals_g, idxs_g = [], [], []
        for is_up, glist in ((1.0, up_g), (0.0, dn_g)):
            for rank, g in enumerate(glist):
                idx = g2i[g]
                feats_g.append([is_up, float(rank), eff_up, eff_dn] + task_oh)
                cvals_g.append(float(baseline[idx]))
                idxs_g.append(idx)
        res_google = np.zeros_like(baseline)
        with torch.no_grad():
            res_google[idxs_g] = dec(torch.tensor(feats_g, dtype=torch.float32), torch.tensor(cvals_g, dtype=torch.float32)).numpy().flatten()
        lfc_google = (baseline + res_google) - ctrl_expr

        # 2. Our production parser + build_official_decoder_features
        parsed = parse_cellgemma_output(raw_text, genes, conflict_policy="first_emitted_sign_wins")
        f_ours, c_ours, idxs_ours = build_official_decoder_features(
            parsed.pred_up, parsed.pred_down, baseline, g2i, is_truncated=is_truncated, apply_truncation_floor=True
        )
        res_ours = np.zeros_like(baseline)
        with torch.no_grad():
            res_ours[idxs_ours] = dec(torch.from_numpy(f_ours), torch.from_numpy(c_ours)).numpy().flatten()
        lfc_ours = (baseline + res_ours) - ctrl_expr

        assert idxs_ours == idxs_g
        assert np.allclose(f_ours, np.asarray(feats_g, dtype=np.float32), atol=0.0)
        assert np.allclose(lfc_ours, lfc_google, atol=1e-7)


# ---------------------------------------------------------------------------
# B4 & B5: Three Distinct E04A Directional Metrics & Model-Vocab vs Dataset OOV
# ---------------------------------------------------------------------------

def test_e04a_three_distinct_directional_metrics_incomplete_output():
    """B4/Sec 5.2: 2 correct predictions for K=20 MUST give cond_dir=1.0, cov_adj_dir=0.10, cov=0.10."""
    genes = [f"G{i}" for i in range(100)]
    obs_res = np.zeros((1, 100), dtype=np.float64)
    obs_res[0, :50] = np.linspace(5.0, 0.5, 50)
    obs_res[0, 50:] = np.linspace(-5.0, -0.5, 50)

    # Model emits ONLY 2 genes (both strictly correct sign & in top-20!)
    ranked = [(("G0", 1), ("G50", -1))]
    res = evaluate_e04a_v13(obs_res, genes, ranked, ks=(20,), n_null=200, seed=7)
    k20 = res["by_K"]["20"]
    assert k20["output_coverage"] == pytest.approx(0.10, abs=1e-6)
    assert k20["conditional_directional_accuracy"] == pytest.approx(1.00, abs=1e-6)
    assert k20["coverage_adjusted_directional_accuracy"] == pytest.approx(0.10, abs=1e-6)
    assert k20["signed_precision"] == pytest.approx(0.10, abs=1e-6)

    # Empty output: conditional is None/NaN, coverage_adjusted is 0.0, coverage is 0.0!
    res_empty = evaluate_e04a_v13(obs_res, genes, [()], ks=(20,), n_null=100, seed=7)
    e20 = res_empty["by_K"]["20"]
    assert e20["output_coverage"] == 0.0
    assert e20["conditional_directional_accuracy"] is None
    assert e20["coverage_adjusted_directional_accuracy"] == 0.0


def test_model_vocab_vs_dataset_missing_oov_separation():
    """B5: Valid KG genes absent from dataset MUST be separated from true model-vocab violations."""
    eval_genes = ["INS", "GCK", "ABCC8"]
    model_kg_vocab = {"INS", "GCK", "ABCC8", "HBB", "CD3D"}  # HBB, CD3D valid in KG, absent from beta-cell dataset
    raw = "+INS -HBB +WOMEN -CD3D +GCK -12345FAKE"
    p = parse_cellgemma_output(raw, eval_genes, model_vocab=model_kg_vocab)
    assert p.pred_up == ("INS", "GCK")
    assert p.pred_down == ()
    assert p.n_oov_signed_tokens == 4
    assert p.n_in_model_vocab_not_in_eval_dataset == 2
    assert p.n_true_model_vocab_violations == 2
    assert set(p.oov_examples) == {"-HBB", "+WOMEN", "-CD3D", "-12345FAKE"}
    assert set(p.true_model_vocab_violation_examples) == {"+WOMEN", "-12345FAKE"}


# ---------------------------------------------------------------------------
# D4 & D8: Cluster-Aware Resampling & Genuinely Nested Reference Draws
# ---------------------------------------------------------------------------

def test_cluster_aware_bootstrap_and_sign_flip_permutation():
    """D4/Sec 5.1: Cluster-aware resampling respects cluster count and widens SE under positive intra-cluster correlation."""
    rng = np.random.default_rng(2026)
    # 20 clusters x 2 paired states (e.g. Ctrl & LPS) sharing a cluster-level shift
    cl_effects = rng.normal(0.05, 0.12, size=20)
    a = np.repeat(cl_effects, 2) + rng.normal(0.0, 0.005, size=40)
    b = np.zeros(40)
    cids = [f"TARGET_{i // 2}" for i in range(40)]

    res_cl = paired_cluster_bootstrap_and_perm(a, b, cluster_ids=cids, n_resamples=2000, seed=42)
    res_ind = paired_cluster_bootstrap_and_perm(a, b, cluster_ids=None, n_resamples=2000, seed=42)

    assert res_cl["is_clustered"] is True
    assert res_cl["n_clusters"] == 20 and res_cl["n_valid_pairs"] == 40
    assert res_ind["is_clustered"] is False
    assert res_ind["n_clusters"] == 40
    # Positively correlated cluster replicates -> clustered SE & CI MUST be wider than naive i.i.d. SE!
    assert res_cl["se_cluster"] > res_ind["se_cluster"] * 1.25
    assert (res_cl["ci95_high"] - res_cl["ci95_low"]) > (res_ind["ci95_high"] - res_ind["ci95_low"]) * 1.20


def test_genuinely_nested_reference_draws_strict_subset():
    """D8/Sec 5.4: Reference draws MUST verify strict subset nesting R1 c R2 c R3 c R4 c R5."""
    rng = np.random.default_rng(123)
    dev_delta = rng.normal(0.0, 0.1, size=(42, 200))
    pilot_ctrl = rng.uniform(0.0, 2.0, size=(10, 200))
    obs_delta = dev_delta.mean(axis=0)[None, :] + rng.normal(0.0, 0.05, size=(10, 200))

    rows, ok = compute_genuinely_nested_reference_draws(dev_delta, pilot_ctrl, obs_delta, n_repeats=20, seed=20261203)
    assert ok is True
    assert len(rows) == 5
    assert [r["k_dev_conditions"] for r in rows] == [2, 4, 10, 21, 42]
    assert all(r["strictly_nested_verified"] is True for r in rows)
    # R5 (full dev set) has 1 deterministic draw (SD=0.0)
    assert rows[-1]["n_nested_repeats"] == 1 and rows[-1]["pearson_sd_across_repeats"] == 0.0


# ---------------------------------------------------------------------------
# E1-E6: Real-Data Source-Array Recomputation & Outcome-Blind Governance
# ---------------------------------------------------------------------------

def test_real_data_ref_r5_recomputation_from_dev_delta():
    """E6: Recompute ref_R5 directly from source dev_delta array (not only saved hashes)."""
    gt_p = ROOT / "09_analysis" / "pilot_gse273677" / "pilot_ground_truth_SEPARATE_gse273677.npz"
    ref_p = ROOT / "05_references" / "pilot_references_gse273677.npz"
    assert gt_p.exists() and ref_p.exists()
    gt = np.load(gt_p, allow_pickle=True)
    refs = np.load(ref_p, allow_pickle=True)

    assert [str(g) for g in gt["genes"].tolist()] == [str(g) for g in refs["genes"].tolist()]
    recomputed_r5 = gt["dev_delta"].astype(np.float64).mean(axis=0)
    saved_r5 = refs["ref_R5_target_dev_mean"].astype(np.float64)
    assert np.allclose(recomputed_r5, saved_r5, atol=1e-6)


def test_frozen_60_tcell_targets_and_249_cross_dataset_independence():
    """E1-E5: Verify 0 overlap with old 57 exposed targets, >=50 cells in all 4 donors, and 0 cross-dataset overlap."""
    frozen_tsv = ROOT / "04_splits" / "gse314342_v13_frozen_60_blind_targets.tsv"
    manifest_json = ROOT / "04_splits" / "stage_c_frozen_confirmatory_manifest_v13.json"
    old_57_tsv = ROOT / "09_analysis" / "cohort_gse314342" / "gse314342_4donor_eligible_inventory.tsv"

    assert frozen_tsv.exists() and manifest_json.exists() and old_57_tsv.exists()
    df_f = pd.read_csv(frozen_tsv, sep="\t")
    df_old = pd.read_csv(old_57_tsv, sep="\t")
    man = json.loads(manifest_json.read_text(encoding="utf-8"))

    assert len(df_f) == 60
    assert df_f["perturbation_gene"].nunique() == 60
    assert (df_f[["D1_cells", "D2_cells", "D3_cells", "D4_cells"]].min(axis=1) >= 50).all()
    assert (df_f["split"] == "v1_2_outcome_blind_test").all()
    # Balanced 15 per donor in S1 mapping
    assert dict(df_f["s1_lean_assigned_heldout_donor"].value_counts()) == {"D1": 15, "D2": 15, "D3": 15, "D4": 15}
    # Verified 0 overlap with old 57 exposed inventory!
    old_col = "perturbation_gene" if "perturbation_gene" in df_old.columns else "target_gene"
    old_set = {str(g).upper() for g in df_old[old_col].tolist()}
    new_set = {str(g).upper() for g in df_f["perturbation_gene"].tolist()}
    assert len(old_set & new_set) == 0
    # Verified 0 cross-dataset target overlap across all 249 confirmatory test targets!
    ov = man["cross_dataset_target_overlap_audit"]
    assert ov["unique_gene_symbols_across_3_cohorts"] == 249
    assert len(ov["overlap_GSE273677_vs_GSE327644"]) == 0
    assert len(ov["overlap_GSE273677_vs_GSE314342_60"]) == 0
    assert len(ov["overlap_GSE327644_vs_GSE314342_60"]) == 0
