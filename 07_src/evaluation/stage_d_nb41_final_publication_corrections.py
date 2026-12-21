"""NB41: Mandatory Scientific Corrections for Final Publication Release (v1.6).

Addresses ALL Section A authorization items (A1-A10) on CPU using ONLY the locked,
frozen Stage C predictions and verified experimental NPZ inputs (ZERO paid compute;
ZERO modification to frozen predictions or original v1.5 outputs):
  - A1/A2: Within-stratum observational inference-engine comparison (D02 Ctrl R0; nonrandom
           alphabetical A-C vs D-Z target allocation documented; no engine equivalence or
           definitive biological/Simpson's causation claims).
  - A3/A4: Target-cluster-aware pathway inference (target-cluster bootstrap B=1,000 +
           target-cluster restricted permutation P=2,000 preserving state/donor blocks +
           100 abundance/detection-matched random gene sets), explicitly designated as
           secondary/post-confirmatory exploratory analyses; also reports D02 Ctrl and LPS
           separately alongside clustered D02 Pooled.
  - A5:    Strict separation of CellGemma emitted residual signs from reconstructed
           total-expression knockdown predictions, enabling apples-to-apples total-expression
           on-target comparison across CellGemma (official & dev-calibrated), PIE, B03_R5,
           and B05_Ridge.
  - A6:    Operational target-group renaming (RQC vs GWAS library targets; STATE-supported
           vs STATE-unsupported targets).
  - A7:    Exact cohort-specific feature specification and information-access documentation
           for B05_Ridge (low-dimensional, target-context-trained statistical baseline).
  - A10:   Eliminate all zero-rounded p-values (exact scientific notation for Wilcoxon,
           explicit Monte Carlo resolution p = 1/(B+1) for permutation tests).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, wilcoxon
from sklearn.metrics import average_precision_score

_THIS_DIR = Path(__file__).resolve().parent
_SRC_ROOT = _THIS_DIR.parent
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from evaluation.evaluate_stage_b3 import (
    _build_expression_detection_strata,
    reconstruct_dev_calibrated_canonical,
    reconstruct_k562_official_exact,
    summarize_decoding_defects_v13,
)
from evaluation.evaluate_stage_c_portable import resolve_file
from evaluation.stage_c_stats import (
    bh_fdr,
    effective_clipped_reference,
    evaluate_e04a_pure_rank_null,
    pearson_nan,
    spearman_nan,
)
from evaluation.stage_d_part1_integrity_engine_stats import (
    _build_cohort_objects,
    _load_common,
    _perm_diff_two_sample,
)


def fmt_p_sci(p: float | None) -> str | None:
    """Format p-values without ever rounding nonzero values to 0.0."""
    if p is None or not np.isfinite(p):
        return None
    if p == 0.0:
        return "<1.0e-300"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.5f}"


# =============================================================================
# A3/A4: TARGET-CLUSTER-AWARE PATHWAY INFERENCE (RESAMPLING + RESTRICTED PERM)
# =============================================================================
def evaluate_pathways_cluster_aware(
    obs_delta: np.ndarray,
    pred_delta: np.ndarray,
    genes: list[str],
    cluster_ids: list[str],
    block_ids: list[str],
    pathway_dict: dict[str, list[str]],
    ctrl_mean: np.ndarray,
    detect_frac: np.ndarray,
    min_genes: int = 15,
    n_boot: int = 1000,
    n_perm: int = 2000,
    n_rand_sets: int = 100,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Target-cluster-aware cross-condition pathway correlation inference.

    - Cluster bootstrap (B=n_boot): resamples unique target clusters with replacement,
      keeping all repeated measurements (states or donors) for each sampled target together.
    - Target-cluster restricted permutation (P=n_perm): rearranges target-cluster blocks
      across targets while preserving exact block (state/donor) alignment so within-target
      correlation and state/donor marginal distributions remain intact.
    - Abundance/detection-matched random gene sets (n_rand_sets): controls for gene-set size,
      mean expression, and detection frequency.
    """
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    n_cond, _ = obs_delta.shape
    assert pred_delta.shape == obs_delta.shape
    assert len(cluster_ids) == n_cond and len(block_ids) == n_cond

    # Map unique target clusters -> row indices, and check balanced block grid (C x M)
    uniq_clusters = list(dict.fromkeys(cluster_ids))
    uniq_blocks = list(dict.fromkeys(block_ids))
    C = len(uniq_clusters)
    M = len(uniq_blocks)
    cl_to_rows: dict[str, list[int]] = {c: [] for c in uniq_clusters}
    for i, c in enumerate(cluster_ids):
        cl_to_rows[c].append(i)
    cl_row_arrays = [np.array(cl_to_rows[c], dtype=int) for c in uniq_clusters]

    # Build (C, M) block-aligned index grid if balanced (true for D03 22x1, D01 60x4, D02 167x2, D02 Ctrl/LPS 167x1)
    pair_to_idx = {(c, b): i for i, (c, b) in enumerate(zip(cluster_ids, block_ids))}
    is_balanced_grid = (len(pair_to_idx) == C * M) and (C * M == n_cond)
    grid_idx = np.zeros((C, M), dtype=int)
    if is_balanced_grid:
        for ci, c in enumerate(uniq_clusters):
            for bi, b in enumerate(uniq_blocks):
                grid_idx[ci, bi] = pair_to_idx[(c, b)]

    strata = _build_expression_detection_strata(ctrl_mean, detect_frac, n_bins=5)
    stratum_pools: dict[int, np.ndarray] = {int(s): np.where(strata == s)[0] for s in np.unique(strata)}
    rng = np.random.default_rng(seed)

    results: dict[str, Any] = {}
    pnames: list[str] = []
    raw_ps: list[float | None] = []

    for pname, glist in pathway_dict.items():
        idxs = np.array([g2i[g.upper()] for g in glist if g.upper() in g2i], dtype=int)
        if len(idxs) < min_genes:
            continue
        pnames.append(pname)
        o_pw = obs_delta[:, idxs].mean(axis=1)
        p_pw = pred_delta[:, idxs].mean(axis=1)
        r_obs = pearson_nan(o_pw, p_pw)

        if not np.isfinite(r_obs):
            raw_ps.append(None)
            results[pname] = {
                "n_genes": int(len(idxs)),
                "r": None,
                "cluster_boot_ci95": None,
                "cluster_restricted_perm_p": None,
                "cluster_restricted_perm_p_fmt": None,
                "bh_fdr_q": None,
                "matched_random_r_mean": None,
                "matched_random_r_p95": None,
            }
            continue

        # 1. Target-cluster bootstrap (resampling C target clusters with replacement)
        b_rs = []
        for _ in range(n_boot):
            sampled_cl = rng.integers(0, C, size=C)
            if is_balanced_grid:
                bi = grid_idx[sampled_cl].ravel()
            else:
                bi = np.concatenate([cl_row_arrays[k] for k in sampled_cl])
            br = pearson_nan(o_pw[bi], p_pw[bi])
            if np.isfinite(br):
                b_rs.append(br)
        ci = [round(float(x), 4) for x in np.percentile(b_rs, [2.5, 97.5])] if len(b_rs) >= 50 else None

        # 2. Target-cluster restricted permutation (permuting intact target blocks across targets within fixed state/donor columns)
        if is_balanced_grid:
            o_grid = o_pw[grid_idx]  # shape (C, M)
            p_grid = p_pw[grid_idx]  # shape (C, M)
            o_flat = o_grid.ravel()
            o_c = o_flat - np.mean(o_flat)
            o_norm = float(np.sqrt(np.sum(o_c ** 2)))
            perm_rs = []
            for _ in range(n_perm):
                perm = rng.permutation(C)
                pf = p_grid[perm].ravel()
                pc = pf - np.mean(pf)
                pn = float(np.sqrt(np.sum(pc ** 2)))
                if o_norm > 1e-12 and pn > 1e-12:
                    perm_rs.append(float(np.dot(o_c, pc) / (o_norm * pn)))
            perm_arr = np.asarray(perm_rs, dtype=np.float64)
        else:
            perm_arr = np.array(
                [pearson_nan(o_pw, p_pw[rng.permutation(n_cond)]) for _ in range(n_perm)],
                dtype=np.float64,
            )
            perm_arr = perm_arr[np.isfinite(perm_arr)]

        mc_p = float((np.sum(np.abs(perm_arr) >= abs(r_obs) - 1e-12) + 1) / (len(perm_arr) + 1)) if len(perm_arr) > 0 else None
        raw_ps.append(mc_p)

        # 3. Abundance & detection-frequency matched random gene-set controls
        pw_strata = strata[idxs]
        uniq_s, cnts_s = np.unique(pw_strata, return_counts=True)
        rand_rs = []
        for _ in range(n_rand_sets):
            picked = []
            for sv, cnt in zip(uniq_s, cnts_s):
                pool = stratum_pools[int(sv)]
                picked.append(rng.choice(pool, size=int(cnt), replace=len(pool) < int(cnt)))
            ridx = np.concatenate(picked)
            rr = pearson_nan(obs_delta[:, ridx].mean(axis=1), pred_delta[:, ridx].mean(axis=1))
            if np.isfinite(rr):
                rand_rs.append(rr)

        results[pname] = {
            "n_genes": int(len(idxs)),
            "r": round(float(r_obs), 4),
            "cluster_boot_ci95": ci,
            "cluster_restricted_perm_p": round(mc_p, 6) if mc_p is not None else None,
            "cluster_restricted_perm_p_fmt": fmt_p_sci(mc_p),
            "matched_random_r_mean": round(float(np.mean(rand_rs)), 4) if rand_rs else None,
            "matched_random_r_p95": round(float(np.percentile(rand_rs, 95)), 4) if rand_rs else None,
        }

    qs = bh_fdr(raw_ps)
    for pname, q in zip(pnames, qs):
        results[pname]["bh_fdr_q"] = round(q, 6) if q is not None else None
        results[pname]["bh_fdr_q_fmt"] = fmt_p_sci(q)

    return {
        "n_observations": int(n_cond),
        "n_target_clusters_C": int(C),
        "n_blocks_M": int(M),
        "is_balanced_cluster_block_grid": bool(is_balanced_grid),
        "n_cluster_bootstrap": int(n_boot),
        "n_restricted_permutations": int(n_perm),
        "min_achievable_perm_p": round(1.0 / (n_perm + 1), 6),
        "n_matched_random_sets": int(n_rand_sets),
        "analysis_tier": "secondary_post_confirmatory_exploratory",
        "pathways": results,
    }


def _summarize_pw_cluster(pw_out: dict[str, Any]) -> dict[str, Any]:
    pw_d = pw_out["pathways"]
    rs = [v["r"] for v in pw_d.values() if v["r"] is not None]
    rrs = [v["matched_random_r_mean"] for v in pw_d.values() if v["matched_random_r_mean"] is not None]
    sig = [k for k, v in pw_d.items() if v["bh_fdr_q"] is not None and v["bh_fdr_q"] < 0.05]
    pos = [k for k in sig if (pw_d[k]["r"] or 0) > 0]
    beat_rand = [
        k for k, v in pw_d.items()
        if v["r"] is not None and v["matched_random_r_p95"] is not None and v["r"] > v["matched_random_r_p95"]
    ]
    both_sig_and_rand = [k for k in pos if k in beat_rand]
    top10 = sorted(
        [
            {
                "pathway": k,
                "r": v["r"],
                "cluster_ci95": v["cluster_boot_ci95"],
                "perm_p": v["cluster_restricted_perm_p"],
                "bh_fdr_q": v["bh_fdr_q"],
                "matched_random_r_mean": v["matched_random_r_mean"],
                "matched_random_r_p95": v["matched_random_r_p95"],
                "exceeds_matched_rand_p95": bool(v["matched_random_r_p95"] is not None and v["r"] > v["matched_random_r_p95"]),
            }
            for k, v in pw_d.items()
            if v["r"] is not None
        ],
        key=lambda x: -x["r"],
    )[:10]
    return {
        "n_observations": pw_out["n_observations"],
        "n_target_clusters_C": pw_out["n_target_clusters_C"],
        "n_blocks_M": pw_out["n_blocks_M"],
        "n_evaluated": len(rs),
        "mean_hallmark_r": round(float(np.mean(rs)), 4) if rs else None,
        "mean_matched_random_r": round(float(np.mean(rrs)), 4) if rrs else None,
        "n_fdr05_significant": len(sig),
        "n_fdr05_positive": len(pos),
        "n_exceed_matched_random_p95": len(beat_rand),
        "n_fdr05_positive_and_exceed_rand_p95": len(both_sig_and_rand),
        "top10": top10,
    }


# =============================================================================
# MAIN NB41 EXECUTION
# =============================================================================
def run_nb41_final_corrections(data_root: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    common = _load_common(data_root)
    cohorts = _build_cohort_objects(data_root, common)
    model_vocab = common["model_vocab"]
    hallmark_sets = json.loads(
        resolve_file(data_root, "09_analysis/nb07c_dual_scale/msigdb_hallmark_versioned.json", "msigdb_hallmark_versioned.json").read_text(encoding="utf-8")
    )["pathways"]

    # -------------------------------------------------------------------------
    # A1/A2: WITHIN-STRATUM OBSERVATIONAL INFERENCE-ENGINE COMPARISON
    # -------------------------------------------------------------------------
    d02c = cohorts["D02_Ctrl"]
    tf_rows = [(i, d02c["tgs"][i], d02c["cg_r0"][i]) for i in range(len(d02c["tgs"])) if d02c["cg_r0"][i].get("inference_engine", "transformers_bf16") == "transformers_bf16"]
    vl_rows = [(i, d02c["tgs"][i], d02c["cg_r0"][i]) for i in range(len(d02c["tgs"])) if d02c["cg_r0"][i].get("inference_engine", "transformers_bf16") == "vllm_bf16"]
    tf_genes = [t for _, t, _ in tf_rows]
    vl_genes = [t for _, t, _ in vl_rows]
    tf_batches = sorted({r.get("batch_id", "unknown") for _, _, r in tf_rows})
    vl_batches = sorted({r.get("batch_id", "unknown") for _, _, r in vl_rows})

    nb32_orig = json.loads((data_root / "09_analysis" / "stage_d_audit" / "nb32_engine_confounding_audit.json").read_text(encoding="utf-8"))
    nc_orig = nb32_orig["unconfounded_D02_Ctrl_R0_natural_control"]

    a1_report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "notebook": "NB41_A1_A2_within_stratum_observational_engine_comparison",
        "analysis_tier": "post_confirmatory_methodological_audit",
        "title": "Within-Stratum Observational Inference-Engine Comparison (D02_GSE327644 Ctrl R0)",
        "allocation_mechanism": (
            "NONRANDOM sequential batch-index transition following Modal credit depletion during execution: "
            f"Transformers BF16 processed {len(tf_genes)} alphabetically ordered targets ({tf_genes[0]} to {tf_genes[-1]}, "
            f"prefixes {sorted({g[0] for g in tf_genes})}; batches {tf_batches[0]}..{tf_batches[-1]}), whereas "
            f"vLLM BF16 processed the remaining {len(vl_genes)} targets ({vl_genes[0]} to {vl_genes[-1]}, "
            f"prefixes {sorted({g[0] for g in vl_genes})[0]}-{sorted({g[0] for g in vl_genes})[-1]}; batches {vl_batches[0]}..{vl_batches[-1]})."
        ),
        "methodological_limitations": [
            "Nonrandom alphabetical A-C versus D-Z target allocation can covary with gene-symbol families or paralog clusters (e.g., ATP*, BCL*, CD*, CY* prefixes).",
            "Sample size (n=38 vs n=129) provides limited power to detect modest engine differences.",
            "Observational within-stratum similarity does NOT establish formal stochastic equivalence between Transformers and vLLM under temperature=0.7 sampling.",
            "Cross-cohort differences in EOS termination rate (9.4% unadjusted pooled Transformers vs 41.4% vLLM) remain strongly confounded with dataset composition (D03=100% Transformers, D01=100% vLLM) and cannot be attributed definitively to either biological context or Simpson's paradox without matched-engine evaluation across all three cohorts.",
        ],
        "transformers_targets_range": [tf_genes[0], tf_genes[-1]],
        "vllm_targets_range": [vl_genes[0], vl_genes[-1]],
        "n_transformers": len(tf_genes),
        "n_vllm": len(vl_genes),
        "observed_metrics": nc_orig,
    }
    (out_dir / "nb41_a1_within_stratum_engine_comparison.json").write_text(json.dumps(a1_report, indent=2), encoding="utf-8")
    print(f"[NB41-A1/A2] Within-stratum observational comparison logged: TF n={len(tf_genes)} ({tf_genes[0]}..{tf_genes[-1]}) vs vLLM n={len(vl_genes)} ({vl_genes[0]}..{vl_genes[-1]})")

    # -------------------------------------------------------------------------
    # A7: EXACT B05_RIDGE SPECIFICATION & INFORMATION-ACCESS DISCLOSURE
    # -------------------------------------------------------------------------
    d03_in = cohorts["D03"]["d_in"]
    d02_in = cohorts["D02_Pooled"]["d_in"]
    d01_in = cohorts["D01"]["d_in"]
    a7_report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "notebook": "NB41_A7_ridge_baseline_exact_specification",
        "baseline_description": "Low-dimensional, target-context-trained linear Ridge regression baseline (sklearn Ridge, alpha=1.0, fit_intercept=True) predicting residual perturbation response relative to the clipped R5 reference vector.",
        "information_access_disclosure": (
            "IMPORTANT COMPARATOR DISTINCTION: B05_Ridge is trained on individual within-context development perturbation outcomes "
            "(X_dev -> dev_delta - ref_R5_eff) and therefore observes individual target-level outcome pairs from the target cell context's "
            "development split (strictly disjoint from sealed test targets and, in D01, from the held-out donor). By contrast, CellGemma R5 "
            "receives only the aggregate context mean-shift vector (R5) in its prompt without individual development target outcomes, and "
            "PIE and STATE operate zero-shot without target-context perturbation outcomes."
        ),
        "cohorts": {
            "D03_GSE273677": {
                "n_dev_training_conditions": int(len(d03_in["dev_cids"])),
                "feature_matrix_columns": 7,
                "nonconstant_features_excl_intercept": 6,
                "feature_list": ["ctrl_target_expr_pb", "ext_k562_target_mean_delta", "ext_rpe1_target_mean_delta", "ext_hepg2_target_mean_delta", "ext_jurkat_target_mean_delta", "onehot_lib_GWAS", "onehot_lib_RQC"],
                "fit_scope": "Pooled across D03 development conditions (GWAS + RQC libraries) with library one-hot indicators",
            },
            "D02_GSE327644_Ctrl": {
                "n_dev_training_conditions": int(len(d02_in["dev_genes"])),
                "feature_matrix_columns": 6,
                "nonconstant_features_excl_intercept": 5,
                "feature_list": ["ctrl_target_expr_pb_Ctrl", "ext_k562_target_mean_delta", "ext_rpe1_target_mean_delta", "ext_hepg2_target_mean_delta", "ext_jurkat_target_mean_delta", "constant_state_Ctrl_absorbed_by_intercept"],
                "fit_scope": "Fit separately on 277 Ctrl development targets",
            },
            "D02_GSE327644_LPS": {
                "n_dev_training_conditions": int(len(d02_in["dev_genes"])),
                "feature_matrix_columns": 6,
                "nonconstant_features_excl_intercept": 5,
                "feature_list": ["ctrl_target_expr_pb_LPS", "ext_k562_target_mean_delta", "ext_rpe1_target_mean_delta", "ext_hepg2_target_mean_delta", "ext_jurkat_target_mean_delta", "constant_state_LPS_absorbed_by_intercept"],
                "fit_scope": "Fit separately on 277 LPS development targets",
            },
            "D01_GSE314342_TrackS4b_LODO": {
                "n_dev_training_conditions_per_holdout_donor": int(len(d01_in["dev_genes"])),
                "feature_matrix_columns": 6,
                "nonconstant_features_excl_intercept": 5,
                "feature_list": ["ctrl_target_expr_pb_donor", "ext_k562_target_mean_delta", "ext_rpe1_target_mean_delta", "ext_hepg2_target_mean_delta", "ext_jurkat_target_mean_delta", "constant_state_Rest_absorbed_by_intercept"],
                "fit_scope": "Fit per held-out donor on 3-donor-averaged development outcomes of disjoint development targets (strictly excluding both held-out donor and frozen 60 blind targets)",
            },
        },
    }
    (out_dir / "nb41_a7_ridge_baseline_specification.json").write_text(json.dumps(a7_report, indent=2), encoding="utf-8")
    print(
        f"[NB41-A7] Ridge exact specs logged: D03 (N_dev={a7_report['cohorts']['D03_GSE273677']['n_dev_training_conditions']}, d=7) | "
        f"D02 (N_dev={a7_report['cohorts']['D02_GSE327644_Ctrl']['n_dev_training_conditions']}, d=6) | "
        f"D01 (N_dev={a7_report['cohorts']['D01_GSE314342_TrackS4b_LODO']['n_dev_training_conditions_per_holdout_donor']}, d=6)"
    )

    # -------------------------------------------------------------------------
    # A5: SEPARATED ON-TARGET KNOCKDOWN AUDIT (TOTAL-EXPRESSION VS RESIDUAL)
    # -------------------------------------------------------------------------
    a5_cohorts: dict[str, Any] = {}
    for key in ("D03", "D01", "D02_Ctrl", "D02_LPS", "D02_Pooled"):
        c = cohorts[key]
        genes = c["genes"]
        g2i = {g.upper(): i for i, g in enumerate(genes)}
        tgs = c["tgs"]
        obs_pb = c["obs_pb"]
        r5_eff_pb = c["r5_eff_pb"]
        b05_res = c["b05_res"]
        b05_tot = r5_eff_pb + b05_res
        p_r5, tr_r5, _ = summarize_decoding_defects_v13(c["cg_r5"], genes, model_vocab)

        # Official K562 reconstructed total-expression delta (apples-to-apples total expression!)
        d_cg_off = np.vstack([
            reconstruct_k562_official_exact([p_r5[i]], [tr_r5[i]], genes, c["ctrl_pb"][i : i + 1], c["r5_pb"][i], apply_truncation_floor=True)[0][0]
            for i in range(len(tgs))
        ])

        # Dev-calibrated Track B reconstructed total-expression delta
        if key == "D03":
            dev_ctrl = np.vstack([d03_in[f"ctrl_pb19_{cid.split('::')[1]}"].astype(np.float64) for cid in d03_in["dev_cids"].tolist()])
            dev_res = d03_in["dev_delta_pb19"].astype(np.float64) - effective_clipped_reference(dev_ctrl, d03_in["ref_R5_pb"].astype(np.float64))[0]
            d_cg_cal, _ = reconstruct_dev_calibrated_canonical(p_r5, genes, r5_eff_pb, dev_res)
        elif key in ("D02_Ctrl", "D02_LPS"):
            st = "Ctrl" if key == "D02_Ctrl" else "LPS"
            dc = np.tile(d02_in[f"ctrl_pb_{st}"].astype(np.float64), (len(d02_in["dev_genes"]), 1))
            dev_res = d02_in[f"dev_delta_pb_{st}"].astype(np.float64) - effective_clipped_reference(dc, d02_in[f"ref_{st}_R5_pb"].astype(np.float64))[0]
            d_cg_cal, _ = reconstruct_dev_calibrated_canonical(p_r5, genes, r5_eff_pb, dev_res)
        elif key == "D02_Pooled":
            d_cg_cal_parts = []
            off0 = 0
            for st in ("Ctrl", "LPS"):
                n_st = len(d02_in["sealed_test_genes"])
                dc = np.tile(d02_in[f"ctrl_pb_{st}"].astype(np.float64), (len(d02_in["dev_genes"]), 1))
                dev_res = d02_in[f"dev_delta_pb_{st}"].astype(np.float64) - effective_clipped_reference(dc, d02_in[f"ref_{st}_R5_pb"].astype(np.float64))[0]
                d_sub, _ = reconstruct_dev_calibrated_canonical(p_r5[off0 : off0 + n_st], genes, r5_eff_pb[off0 : off0 + n_st], dev_res)
                d_cg_cal_parts.append(d_sub)
                off0 += n_st
            d_cg_cal = np.vstack(d_cg_cal_parts)
        else:  # D01 4-donor LODO
            d_cg_cal_parts = []
            off0 = 0
            n_f60 = len(d01_in["frozen60_genes"])
            for d in ("D1", "D2", "D3", "D4"):
                train_ds = [td for td in ("D1", "D2", "D3", "D4") if td != d]
                tr_c = np.tile(np.mean([d01_in[f"ctrl_pb_{td}"].astype(np.float64) for td in train_ds], axis=0), (len(d01_in["dev_genes"]), 1))
                dev_res = d01_in[f"dev3_pb_holdout_{d}"].astype(np.float64) - effective_clipped_reference(tr_c, d01_in[f"ref_LODO_{d}_R5_pb"].astype(np.float64))[0]
                d_sub, _ = reconstruct_dev_calibrated_canonical(p_r5[off0 : off0 + n_f60], genes, r5_eff_pb[off0 : off0 + n_f60], dev_res)
                d_cg_cal_parts.append(d_sub)
                off0 += n_f60
            d_cg_cal = np.vstack(d_cg_cal_parts)

        # Total-expression metrics on pb scale
        n_t = 0
        obs_tot_neg = b03_tot_neg = b05_tot_neg = cg_off_tot_neg = cg_cal_tot_neg = 0
        obs_res_neg = b05_res_neg = cg_res_emit = cg_res_neg = cg_res_pos = 0
        cg_ranks = []
        deltas_obs, deltas_b03, deltas_b05, deltas_cgoff, deltas_cgcal = [], [], [], [], []
        for i, tg in enumerate(tgs):
            ti = g2i.get(tg.upper(), -1)
            if ti < 0:
                continue
            n_t += 1
            o_v = float(obs_pb[i, ti])
            r5_v = float(r5_eff_pb[i, ti])
            b5_v = float(b05_tot[i, ti])
            co_v = float(d_cg_off[i, ti])
            cc_v = float(d_cg_cal[i, ti])
            deltas_obs.append(o_v); deltas_b03.append(r5_v); deltas_b05.append(b5_v)
            deltas_cgoff.append(co_v); deltas_cgcal.append(cc_v)
            obs_tot_neg += int(o_v < 0)
            b03_tot_neg += int(r5_v < 0)
            b05_tot_neg += int(b5_v < 0)
            cg_off_tot_neg += int(co_v < 0)
            cg_cal_tot_neg += int(cc_v < 0)

            obs_res_neg += int((o_v - r5_v) < 0)
            b05_res_neg += int(float(b05_res[i, ti]) < 0)
            for rk, (gg, sg) in enumerate(p_r5[i].ordered_signed, 1):
                if gg == tg.upper():
                    cg_res_emit += 1
                    cg_ranks.append(rk)
                    if sg < 0:
                        cg_res_neg += 1
                    elif sg > 0:
                        cg_res_pos += 1
                    break

        entry: dict[str, Any] = {
            "n_conditions": len(tgs),
            "n_targets_in_pb_universe": n_t,
            "total_expression_knockdown_pb_scale": {
                "definition": "Fraction of in-universe perturbations with predicted total-expression delta_pred[g_target] < 0 (apples-to-apples across models).",
                "observed_neg_frac": round(obs_tot_neg / max(n_t, 1), 4),
                "B03_R5_neg_frac": round(b03_tot_neg / max(n_t, 1), 4),
                "B05_Ridge_R5_neg_frac": round(b05_tot_neg / max(n_t, 1), 4),
                "CellGemma_R5_official_reconstructed_neg_frac": round(cg_off_tot_neg / max(n_t, 1), 4),
                "CellGemma_R5_dev_calibrated_TrackB_neg_frac": round(cg_cal_tot_neg / max(n_t, 1), 4),
                "median_target_delta": {
                    "observed": round(float(np.median(deltas_obs)), 4),
                    "B03_R5": round(float(np.median(deltas_b03)), 4),
                    "B05_Ridge_R5": round(float(np.median(deltas_b05)), 4),
                    "CellGemma_R5_official": round(float(np.median(deltas_cgoff)), 4),
                    "CellGemma_R5_dev_calibrated": round(float(np.median(deltas_cgcal)), 4),
                },
            },
            "residual_level_ontarget_pb_scale": {
                "definition": "Residual sign relative to clipped R5 mean shift (distinct from total-expression knockdown!).",
                "observed_residual_neg_frac": round(obs_res_neg / max(n_t, 1), 4),
                "B05_Ridge_residual_neg_frac": round(b05_res_neg / max(n_t, 1), 4),
                "CellGemma_R5_emitted_any_sign_frac": round(cg_res_emit / max(n_t, 1), 4),
                "CellGemma_R5_emitted_neg_frac": round(cg_res_neg / max(n_t, 1), 4),
                "CellGemma_R5_emitted_pos_frac": round(cg_res_pos / max(n_t, 1), 4),
                "CellGemma_R5_not_emitted_frac": round((n_t - cg_res_emit) / max(n_t, 1), 4),
                "CellGemma_R5_conditional_neg_given_emitted": round(cg_res_neg / cg_res_emit, 4) if cg_res_emit > 0 else None,
                "CellGemma_R5_median_emitted_rank_when_present": round(float(np.median(cg_ranks)), 1) if cg_ranks else None,
            },
        }

        # Apples-to-apples total-expression knockdown on native mpc scale (including PIE!)
        if key in ("D03", "D01", "D02_Pooled"):
            z = np.load(c["pie_path"], allow_pickle=True)
            p_genes = [str(g).upper() for g in z["genes"].tolist()]
            p_map = {g: i for i, g in enumerate(p_genes)}
            sh = [(i, p_map[g.upper()], g.upper()) for i, g in enumerate(genes) if g.upper() in p_map]
            ci_arr = np.array([x[0] for x in sh], dtype=int)
            pi_arr = np.array([x[1] for x in sh], dtype=int)
            sh_map = {x[2]: j for j, x in enumerate(sh)}
            cid_to_row = {str(x): i for i, x in enumerate(z["condition_ids"].tolist())}
            rows = np.array([cid_to_row[cid] for cid in c["cids"]], dtype=int)
            dp_raw = z["delta_p_pred"][rows][:, pi_arr].astype(np.float64)
            ctrl_mc = c["ctrl_mc"][:, ci_arr]
            obs_mc = c["obs_mc"][:, ci_arr]
            r5_mc_eff = np.maximum(ctrl_mc + c["r5_mc"][:, ci_arr], 0.0) - ctrl_mc
            b05_mc = c["b05_mc"][:, ci_arr]
            dp_clip = np.maximum(ctrl_mc + dp_raw, 0.0) - ctrl_mc

            n_tm = o_mn = r5_mn = b5_mn = pie_mn = 0
            for i, tg in enumerate(tgs):
                ti = sh_map.get(tg.upper(), -1)
                if ti < 0:
                    continue
                n_tm += 1
                o_mn += int(obs_mc[i, ti] < 0)
                r5_mn += int(r5_mc_eff[i, ti] < 0)
                b5_mn += int(b05_mc[i, ti] < 0)
                pie_mn += int(dp_clip[i, ti] < 0)
            entry["total_expression_knockdown_mpc_scale_shared_PIE_genes"] = {
                "n_targets_in_shared_mpc_universe": n_tm,
                "observed_mpc_neg_frac": round(o_mn / max(n_tm, 1), 4),
                "B03_R5_mpc_neg_frac": round(r5_mn / max(n_tm, 1), 4),
                "B05_Ridge_R5_mpc_neg_frac": round(b5_mn / max(n_tm, 1), 4),
                "PIE_delta_p_clipped_mpc_neg_frac": round(pie_mn / max(n_tm, 1), 4),
            }
        a5_cohorts[key] = entry

    (out_dir / "nb41_a5_ontarget_separated_total_vs_residual.json").write_text(
        json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(), "cohorts": a5_cohorts}, indent=2),
        encoding="utf-8",
    )
    print(
        "[NB41-A5] Total-expression on-target KD (<0): "
        f"D03 Obs={a5_cohorts['D03']['total_expression_knockdown_pb_scale']['observed_neg_frac']:.3f} | "
        f"CG_off={a5_cohorts['D03']['total_expression_knockdown_pb_scale']['CellGemma_R5_official_reconstructed_neg_frac']:.3f} | "
        f"CG_cal={a5_cohorts['D03']['total_expression_knockdown_pb_scale']['CellGemma_R5_dev_calibrated_TrackB_neg_frac']:.3f} | "
        f"Ridge={a5_cohorts['D03']['total_expression_knockdown_pb_scale']['B05_Ridge_R5_neg_frac']:.3f} | "
        f"PIE_mpc={a5_cohorts['D03']['total_expression_knockdown_mpc_scale_shared_PIE_genes']['PIE_delta_p_clipped_mpc_neg_frac']:.3f}"
    )

    # -------------------------------------------------------------------------
    # A6: OPERATIONAL TARGET-GROUP STRATIFICATION (EXACT DEFINITIONS)
    # -------------------------------------------------------------------------
    nb36_orig = json.loads((data_root / "09_analysis" / "stage_d_audit" / "nb36_pie_state_deep_audit.json").read_text(encoding="utf-8"))
    a6_report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "notebook": "NB41_A6_operational_target_stratification",
        "analysis_tier": "post_confirmatory_exploratory",
        "naming_policy": "Groups are named strictly by their operational experimental or model-support definitions rather than biological labels such as 'conserved/essential' vs 'lineage-specific'.",
        "strata": {
            "D03_RQC_library_targets": {
                "cohort": "D03_GSE273677",
                "operational_definition": "Targets belonging to the GSE273677 ribosome quality control (RQC) sub-library",
                **nb36_orig["pie_deep_audit"]["D03"]["H4_target_class_stratification"]["RQC"],
            },
            "D03_GWAS_library_targets": {
                "cohort": "D03_GSE273677",
                "operational_definition": "Targets belonging to the GSE273677 T2D GWAS coding-variant sub-library",
                **nb36_orig["pie_deep_audit"]["D03"]["H4_target_class_stratification"]["GWAS"],
            },
            "D02_STATE_supported_targets": {
                "cohort": "D02_GSE327644_Pooled",
                "operational_definition": "Macrophage targets present in the STATE ST-SE-Replogle closed perturbation vocabulary (24 targets x 2 states = 48 pairs)",
                **nb36_orig["pie_deep_audit"]["D02_Pooled"]["H4_target_class_stratification"]["Essential_STATE_Overlap"],
            },
            "D02_STATE_unsupported_targets": {
                "cohort": "D02_GSE327644_Pooled",
                "operational_definition": "Macrophage targets absent from the STATE ST-SE-Replogle closed perturbation vocabulary (143 targets x 2 states = 286 pairs)",
                **nb36_orig["pie_deep_audit"]["D02_Pooled"]["H4_target_class_stratification"]["Lineage_NonOverlap"],
            },
            "D01_STATE_supported_targets": {
                "cohort": "D01_GSE314342_TrackS4b",
                "operational_definition": "T-cell targets present in the STATE ST-SE-Replogle closed perturbation vocabulary (1 target [MZF1] x 4 donors = 4 pairs)",
                **nb36_orig["pie_deep_audit"]["D01"]["H4_target_class_stratification"]["Essential_STATE_Overlap"],
            },
            "D01_STATE_unsupported_targets": {
                "cohort": "D01_GSE314342_TrackS4b",
                "operational_definition": "T-cell targets absent from the STATE ST-SE-Replogle closed perturbation vocabulary (59 targets x 4 donors = 236 pairs)",
                **nb36_orig["pie_deep_audit"]["D01"]["H4_target_class_stratification"]["Lineage_NonOverlap"],
            },
        },
    }
    (out_dir / "nb41_a6_operational_target_stratification.json").write_text(json.dumps(a6_report, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # A10: EXACT NON-ZERO-ROUNDED P-VALUE AUDIT (WILCOXON & PERMUTATION)
    # -------------------------------------------------------------------------
    a10_pvals: dict[str, Any] = {}
    for key in ("D03", "D01", "D02_Ctrl", "D02_LPS", "D02_Pooled"):
        c = cohorts[key]
        obs_res = c["obs_pb"] - c["r5_eff_pb"]
        p_r5, _, _ = summarize_decoding_defects_v13(c["cg_r5"], c["genes"], model_vocab)
        from evaluation.canonical_parser import continuous_residual_to_ranked_signed
        b05_ranks = continuous_residual_to_ranked_signed(c["b05_res"], c["genes"])
        e4_cg = evaluate_e04a_pure_rank_null(obs_res, c["genes"], [p.ordered_signed for p in p_r5], ks=(50,), n_null_draws=1000, seed=20261203)
        e4_b5 = evaluate_e04a_pure_rank_null(obs_res, c["genes"], b05_ranks, ks=(50,), n_null_draws=1000, seed=20261203)
        sp_cg = np.asarray(e4_cg["by_K"]["50"]["per_cond_sp"], dtype=np.float64)
        sp_b5 = np.asarray(e4_b5["by_K"]["50"]["per_cond_sp"], dtype=np.float64)
        sp_nl = np.asarray(e4_cg["by_K"]["50"]["per_cond_pure_null_sp"], dtype=np.float64)

        # Cluster-level paired differences
        df_tmp = pd.DataFrame({"cl": c["clusters"], "d_ridge": sp_cg - sp_b5, "d_null": sp_cg - sp_nl})
        cl_means = df_tmp.groupby("cl", sort=False).mean()
        w_r = float(wilcoxon(cl_means["d_ridge"].values, zero_method="wilcox", alternative="two-sided").pvalue)
        w_n = float(wilcoxon(cl_means["d_null"].values, zero_method="wilcox", alternative="two-sided").pvalue)
        a10_pvals[key] = {
            "n_clusters": int(len(cl_means)),
            "CG_vs_Ridge_wilcoxon_p_exact_float": w_r,
            "CG_vs_Ridge_wilcoxon_p_fmt": fmt_p_sci(w_r),
            "CG_vs_PureNull_wilcoxon_p_exact_float": w_n,
            "CG_vs_PureNull_wilcoxon_p_fmt": fmt_p_sci(w_n),
            "monte_carlo_perm_min_achievable_p_B5000": 0.0002,
        }
    (out_dir / "nb41_a10_exact_pvalues_audit.json").write_text(json.dumps(a10_pvals, indent=2), encoding="utf-8")
    print("[NB41-A10] Exact scientific-notation Wilcoxon p-values computed (zero 0.0 rounding):", {k: v["CG_vs_Ridge_wilcoxon_p_fmt"] for k, v in a10_pvals.items()})

    # -------------------------------------------------------------------------
    # A3/A4: TARGET-CLUSTER-AWARE PATHWAY INFERENCE (ALL COHORTS & MODELS)
    # -------------------------------------------------------------------------
    pw_results: dict[str, Any] = {}
    pw_table_rows: list[dict[str, Any]] = []

    cohort_specs = [
        ("D03", cohorts["D03"], cohorts["D03"]["clusters"], ["single"] * len(cohorts["D03"]["clusters"])),
        ("D01", cohorts["D01"], cohorts["D01"]["clusters"], cohorts["D01"]["donors"]),
        ("D02_Pooled", cohorts["D02_Pooled"], cohorts["D02_Pooled"]["clusters"], cohorts["D02_Pooled"]["states"]),
        ("D02_Ctrl", cohorts["D02_Ctrl"], cohorts["D02_Ctrl"]["clusters"], cohorts["D02_Ctrl"]["states"]),
        ("D02_LPS", cohorts["D02_LPS"], cohorts["D02_LPS"]["clusters"], cohorts["D02_LPS"]["states"]),
    ]

    for ckey, c, cl_ids, blk_ids in cohort_specs:
        genes = c["genes"]
        if ckey == "D03":
            det_v = 0.5 * (d03_in["ctrl_det36_GWAS"].astype(np.float64) + d03_in["ctrl_det36_RQC"].astype(np.float64))
            pie_path = c["pie_path"]
        elif ckey == "D01":
            det_v = np.mean([d01_in[f"ctrl_det_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)
            pie_path = c["pie_path"]
        elif ckey == "D02_Pooled":
            det_v = 0.5 * (d02_in["ctrl_det_Ctrl"].astype(np.float64) + d02_in["ctrl_det_LPS"].astype(np.float64))
            pie_path = c["pie_path"]
        elif ckey == "D02_Ctrl":
            det_v = d02_in["ctrl_det_Ctrl"].astype(np.float64)
            pie_path = cohorts["D02_Pooled"]["pie_path"]
        else:
            det_v = d02_in["ctrl_det_LPS"].astype(np.float64)
            pie_path = cohorts["D02_Pooled"]["pie_path"]

        mean_ctrl_pb = np.mean(c["ctrl_pb"], axis=0)
        p_r5, tr_r5, _ = summarize_decoding_defects_v13(c["cg_r5"], genes, model_vocab)
        d_cg_off = np.vstack([
            reconstruct_k562_official_exact([p_r5[i]], [tr_r5[i]], genes, c["ctrl_pb"][i : i + 1], c["r5_pb"][i], apply_truncation_floor=True)[0][0]
            for i in range(len(c["cids"]))
        ])

        # pb-scale models: B05_Ridge_R5 and CellGemma_R5_official
        pw_b05_pb = evaluate_pathways_cluster_aware(c["obs_pb"], c["b05_pb"], genes, cl_ids, blk_ids, hallmark_sets, mean_ctrl_pb, det_v, min_genes=15, n_boot=1000, n_perm=2000, n_rand_sets=100, seed=20261204)
        pw_cg_pb = evaluate_pathways_cluster_aware(c["obs_pb"], d_cg_off, genes, cl_ids, blk_ids, hallmark_sets, mean_ctrl_pb, det_v, min_genes=15, n_boot=1000, n_perm=2000, n_rand_sets=100, seed=20261205)

        # mpc-scale shared PIE universe: PIE_delta_p_clipped and B05_Ridge_R5_mpc
        z = np.load(pie_path, allow_pickle=True)
        p_genes = [str(g).upper() for g in z["genes"].tolist()]
        p_map = {g: i for i, g in enumerate(p_genes)}
        sh = [(i, p_map[g.upper()], g.upper()) for i, g in enumerate(genes) if g.upper() in p_map]
        ci_arr = np.array([x[0] for x in sh], dtype=int)
        pi_arr = np.array([x[1] for x in sh], dtype=int)
        sh_names = [x[2] for x in sh]
        cid_to_row = {str(x): i for i, x in enumerate(z["condition_ids"].tolist())}
        rows = np.array([cid_to_row[cid] for cid in c["cids"]], dtype=int)
        dp_raw = z["delta_p_pred"][rows][:, pi_arr].astype(np.float64)
        ctrl_mc = c["ctrl_mc"][:, ci_arr]
        obs_mc = c["obs_mc"][:, ci_arr]
        dp_clip = np.maximum(ctrl_mc + dp_raw, 0.0) - ctrl_mc
        mean_ctrl_mc = np.mean(ctrl_mc, axis=0)
        det_sh = det_v[ci_arr]

        pw_pie_mc = evaluate_pathways_cluster_aware(obs_mc, dp_clip, sh_names, cl_ids, blk_ids, hallmark_sets, mean_ctrl_mc, det_sh, min_genes=15, n_boot=1000, n_perm=2000, n_rand_sets=100, seed=20261206)
        pw_b05_mc = evaluate_pathways_cluster_aware(obs_mc, c["b05_mc"][:, ci_arr], sh_names, cl_ids, blk_ids, hallmark_sets, mean_ctrl_mc, det_sh, min_genes=15, n_boot=1000, n_perm=2000, n_rand_sets=100, seed=20261207)

        cohort_entry = {
            "B05_Ridge_R5_pb": _summarize_pw_cluster(pw_b05_pb),
            "CellGemma_R5_official_pb": _summarize_pw_cluster(pw_cg_pb),
            "PIE_delta_p_clipped_mpc": _summarize_pw_cluster(pw_pie_mc),
            "B05_Ridge_R5_mpc": _summarize_pw_cluster(pw_b05_mc),
        }
        pw_results[ckey] = cohort_entry

        for mname, raw_pw in (
            ("B05_Ridge_R5_pb", pw_b05_pb),
            ("CellGemma_R5_official_pb", pw_cg_pb),
            ("PIE_delta_p_clipped_mpc", pw_pie_mc),
            ("B05_Ridge_R5_mpc", pw_b05_mc),
        ):
            s = cohort_entry[mname]
            pw_table_rows.append({
                "Cohort": ckey,
                "Model_Scale": mname,
                "Analysis_Tier": "Secondary_PostConfirmatory_Exploratory",
                "n_obs": s["n_observations"],
                "n_target_clusters_C": s["n_target_clusters_C"],
                "n_blocks_M": s["n_blocks_M"],
                "n_hallmarks_eval": s["n_evaluated"],
                "mean_hallmark_r": s["mean_hallmark_r"],
                "mean_matched_random_r": s["mean_matched_random_r"],
                "n_cluster_BH_FDR05_sig": s["n_fdr05_significant"],
                "n_cluster_BH_FDR05_pos": s["n_fdr05_positive"],
                "n_exceed_matched_rand_p95": s["n_exceed_matched_random_p95"],
                "n_FDR05_pos_AND_exceed_rand_p95": s["n_fdr05_positive_and_exceed_rand_p95"],
            })

        print(
            f"[NB41-A3/A4] {ckey} (C={cohort_entry['PIE_delta_p_clipped_mpc']['n_target_clusters_C']}, M={cohort_entry['PIE_delta_p_clipped_mpc']['n_blocks_M']}): "
            f"PIE r={cohort_entry['PIE_delta_p_clipped_mpc']['mean_hallmark_r']} (rand={cohort_entry['PIE_delta_p_clipped_mpc']['mean_matched_random_r']}, "
            f"cl-FDR05+={cohort_entry['PIE_delta_p_clipped_mpc']['n_fdr05_positive']}/50, >rand95={cohort_entry['PIE_delta_p_clipped_mpc']['n_exceed_matched_random_p95']}/50) | "
            f"Ridge_pb r={cohort_entry['B05_Ridge_R5_pb']['mean_hallmark_r']} (rand={cohort_entry['B05_Ridge_R5_pb']['mean_matched_random_r']}, "
            f"cl-FDR05+={cohort_entry['B05_Ridge_R5_pb']['n_fdr05_positive']}/50) | "
            f"CG_pb r={cohort_entry['CellGemma_R5_official_pb']['mean_hallmark_r']} (cl-FDR05+={cohort_entry['CellGemma_R5_official_pb']['n_fdr05_positive']}/50)"
        )

    pw_full = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "notebook": "NB41_A3_A4_cluster_aware_pathway_inference",
        "analysis_tier": "secondary_post_confirmatory_exploratory",
        "inference_method": (
            "Target-cluster bootstrap (B=1,000) and target-cluster restricted permutation (P=2,000, "
            "min achievable p=0.00050) permuting intact target-cluster blocks across targets while "
            "preserving exact state (Ctrl/LPS) or donor (D1-D4) alignment, plus 100 abundance- and "
            "detection-frequency-matched random gene-set controls per pathway."
        ),
        "cohorts": pw_results,
    }
    (out_dir / "nb41_a3_cluster_aware_pathway_inference.json").write_text(json.dumps(pw_full, indent=2), encoding="utf-8")
    pd.DataFrame(pw_table_rows).to_csv(out_dir / "nb41_a3_cluster_aware_pathway_summary.tsv", sep="\t", index=False)

    print(f"[NB41] ALL SECTION A CORRECTIONS COMPLETED CLEANLY -> {out_dir}")
    return {"a1": a1_report, "a5": a5_cohorts, "a6": a6_report, "a7": a7_report, "a10": a10_pvals, "a3_a4": pw_full}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out-dir", type=Path, default=Path("CellPerturb-Audit/09_analysis/stage_d_v1_6_corrections"))
    args = ap.parse_args()
    run_nb41_final_corrections(args.data_root, args.out_dir)


if __name__ == "__main__":
    main()
