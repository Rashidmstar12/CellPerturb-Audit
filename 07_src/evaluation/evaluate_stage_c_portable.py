"""OS-Agnostic, Kaggle-Linux & Windows Portable Port of Stage C.3 Confirmatory Evaluator (NB31).

ZERO hardcoded Windows paths! Preserves 100% identical mathematical definitions, seeds,
baselines, C17 1,000-draw pure without-replacement null, C20 PIE native-mpc R0, STATE
task-eligible subsets, MSigDB Hallmark v2024.1 matched-random pathway controls, 100-condition
GPU stress curve, and 20-repeat strictly nested CPU reference curves from the locked
`evaluate_stage_c_confirmatory.py` (Protocol v1.4 / SAP v1.4).

Usage (Linux / Kaggle CPU):
    python evaluate_stage_c_portable.py \
        --data-root /kaggle/input/cellperturb-stage-c-frozen-bundle \
        --out-dir /kaggle/working/nb31_reproduction \
        --reference-v14-json /kaggle/input/cellperturb-stage-c-frozen-bundle/stage_c_confirmatory_results_v1_4.json

Usage (Local / Unpacked Archive):
    python evaluate_stage_c_portable.py --data-root CellPerturb-Audit --out-dir out_nb31
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

# Allow importing sibling evaluation modules regardless of CWD or OS
_THIS_DIR = Path(__file__).resolve().parent
_SRC_ROOT = _THIS_DIR.parent
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from evaluation.canonical_parser import (
    continuous_residual_to_ranked_signed,
    parse_cellgemma_output,
)
from evaluation.evaluate_stage_b3 import (
    compute_genuinely_nested_reference_draws,
    evaluate_continuous_v13,
    reconstruct_k562_official_exact,
    summarize_decoding_defects_v13,
)
from evaluation.evaluate_stage_c_confirmatory import (
    _render_stage_c_figure,
    build_7_features_generic,
    eval_pie_cohort_complete,
    eval_state_cohort_complete,
    evaluate_cohort_slice,
)
from evaluation.stage_c_stats import (
    effective_clipped_reference,
    evaluate_e04a_pure_rank_null,
    pearson_nan,
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def resolve_file(data_root: Path, *candidates: str) -> Path:
    """Resolve a file cleanly across both full repo hierarchy and flat Kaggle dataset layout."""
    for rel in candidates:
        p = data_root / rel
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find any of {candidates} under {data_root}")


def verify_prediction_freeze_portable(data_root: Path) -> dict[str, Any]:
    freeze_file = resolve_file(
        data_root,
        "08_predictions/stage_c_s2_frozen/PREDICTION_FREEZE_SHA256.json",
        "PREDICTION_FREEZE_SHA256.json",
    )
    freeze = json.loads(freeze_file.read_text(encoding="utf-8"))
    verified_files = {}
    for rel, expected_sha in freeze["frozen_prediction_files_sha256"].items():
        bn = Path(rel).name
        fp = resolve_file(data_root, rel, f"frozen_predictions/{bn}", bn)
        got = sha256_file(fp)
        assert got == expected_sha, f"FREEZE CHECKSUM MISMATCH for {rel}: expected {expected_sha}, got {got}"
        verified_files[rel] = {"path": str(fp), "sha256": got, "matched": True}
    return {"freeze_file": str(freeze_file), "n_verified": len(verified_files), "files": verified_files, "meta": freeze}


def compare_numeric_trees(a: Any, b: Any, prefix: str = "") -> list[dict[str, Any]]:
    """Recursively compare every numeric leaf between reproduced and v1.4 reference JSONs."""
    diffs: list[dict[str, Any]] = []
    skip_keys = {"timestamp_utc", "prediction_freeze_verified", "freeze_file", "reproduction_environment"}
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a.keys()) & set(b.keys())):
            if k in skip_keys:
                continue
            diffs.extend(compare_numeric_trees(a[k], b[k], f"{prefix}.{k}" if prefix else k))
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (va, vb) in enumerate(zip(a, b)):
            diffs.extend(compare_numeric_trees(va, vb, f"{prefix}[{i}]"))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        fa, fb = float(a), float(b)
        if np.isfinite(fa) and np.isfinite(fb):
            ad = abs(fa - fb)
            diffs.append({"key": prefix, "reproduced": fa, "reference_v14": fb, "abs_diff": ad})
    return diffs


def run_portable_confirmatory_evaluation(
    data_root: Path,
    out_dir: Path,
    reference_v14_json: Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    freeze_check = verify_prediction_freeze_portable(data_root)
    print(f"[NB31] Verified {freeze_check['n_verified']}/{freeze_check['n_verified']} frozen prediction SHA256s.")

    kg_path = resolve_file(data_root, "08_predictions/run_logs/nb03_v1/cellgemma_kg_genes.json", "cellgemma_kg_genes.json")
    kg_raw = json.loads(kg_path.read_text(encoding="utf-8"))
    model_vocab = {str(g).upper() for g in (kg_raw.keys() if isinstance(kg_raw, dict) else kg_raw)}

    hm_path = resolve_file(data_root, "09_analysis/nb07c_dual_scale/msigdb_hallmark_versioned.json", "msigdb_hallmark_versioned.json")
    hallmark_sets = json.loads(hm_path.read_text(encoding="utf-8"))["pathways"]

    cg_path = resolve_file(data_root, "08_predictions/stage_c_s2_frozen/cellgemma_s2_1592_raw_predictions.json", "cellgemma_s2_1592_raw_predictions.json")
    cg_bundle = json.loads(cg_path.read_text(encoding="utf-8"))
    cg_by_key = {(r["dataset_id"], r["condition_id"], r["reference_level"]): r for r in cg_bundle["predictions"]}
    assert len(cg_by_key) == 1592, f"Expected 1,592 unique predictions, found {len(cg_by_key)}"

    def _in(name: str) -> Path:
        return resolve_file(data_root, f"09_analysis/stage_c_inputs/{name}", name)

    def _frz(name: str) -> Path:
        return resolve_file(data_root, f"08_predictions/stage_c_s2_frozen/{name}", name)

    results: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_version": "v1.4_LOCKED",
        "reproduction_environment": {
            "platform": platform.platform(),
            "system": platform.system(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "data_root": str(data_root),
        },
        "prediction_freeze_verified": freeze_check["meta"],
        "cohorts": {},
        "stress_curve_gpu_100conds_R1_R4": {},
        "cpu_nested_reference_curves_20repeats": {},
    }

    # --- COHORT 1: D03_GSE273677 (EndoC-bH1 CRISPRi, C=22) ---
    d03_in = np.load(_in("stage_c_gse273677_inputs_LEAKAGE_FREE.npz"), allow_pickle=True)
    d03_gt = np.load(_in("CUSTODIAN_ONLY_stage_c_gse273677_sealed22_gt.npz"), allow_pickle=True)
    g03 = [str(g) for g in d03_in["genes"].tolist()]
    assert g03 == [str(g) for g in d03_gt["genes"].tolist()]
    cids03 = [str(c) for c in d03_in["sealed_test_cids"].tolist()]
    assert cids03 == [str(c) for c in d03_gt["sealed_test_cids"].tolist()]
    g2i03 = {g: i for i, g in enumerate(g03)}
    libs03 = [c.split("::")[1] for c in cids03]
    tgs03 = [c.split("::")[2].upper() for c in cids03]
    dev_cids03 = [str(c) for c in d03_in["dev_cids"].tolist()]
    dev_libs03 = [c.split("::")[1] for c in dev_cids03]
    dev_tgs03 = [c.split("::")[2].upper() for c in dev_cids03]

    ctrl03_pb = np.vstack([d03_in[f"ctrl_pb19_{lb}"].astype(np.float64) for lb in libs03])
    ctrl03_mc = np.vstack([d03_in[f"ctrl_mpc36_{lb}"].astype(np.float64) for lb in libs03])
    ctrl03_ln = np.vstack([d03_in[f"ctrl_lin36_{lb}"].astype(np.float64) for lb in libs03])
    dev_ctrl03_pb = np.vstack([d03_in[f"ctrl_pb19_{lb}"].astype(np.float64) for lb in dev_libs03])
    dev_ctrl03_mc = np.vstack([d03_in[f"ctrl_mpc36_{lb}"].astype(np.float64) for lb in dev_libs03])
    ext03 = [d03_in[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]

    r5_03_pb = d03_in["ref_R5_pb"].astype(np.float64)
    r5_03_mc = d03_in["ref_R5_mpc"].astype(np.float64)
    dev_r5_eff03_pb, _ = effective_clipped_reference(dev_ctrl03_pb, r5_03_pb)
    dev_r5_eff03_mc, _ = effective_clipped_reference(dev_ctrl03_mc, r5_03_mc)
    dev_res03_pb = d03_in["dev_delta_pb19"].astype(np.float64) - dev_r5_eff03_pb
    dev_res03_mc = d03_in["dev_delta_mpc36"].astype(np.float64) - dev_r5_eff03_mc

    X03_dev = build_7_features_generic(dev_tgs03, dev_libs03, ["GWAS", "RQC"], dev_ctrl03_pb, ext03, g2i03)
    X03_tst = build_7_features_generic(tgs03, libs03, ["GWAS", "RQC"], ctrl03_pb, ext03, g2i03)
    b05_res03_pb = Ridge(alpha=1.0).fit(X03_dev, dev_res03_pb).predict(X03_tst)
    b07_res03_pb = MLPRegressor(hidden_layer_sizes=(32,), alpha=1.0, max_iter=500, random_state=42).fit(X03_dev, dev_res03_pb).predict(X03_tst)
    r5_eff03_pb, _ = effective_clipped_reference(ctrl03_pb, r5_03_pb)
    r5_eff03_mc, _ = effective_clipped_reference(ctrl03_mc, r5_03_mc)
    b05_03_mc = r5_eff03_mc + Ridge(alpha=1.0).fit(X03_dev, dev_res03_mc).predict(X03_tst)

    cg03_r0 = [cg_by_key[("D03_GSE273677", c, "R0")] for c in cids03]
    cg03_r5 = [cg_by_key[("D03_GSE273677", c, "R5")] for c in cids03]
    c03_avg = 0.5 * (d03_in["ctrl_pb19_GWAS"].astype(np.float64) + d03_in["ctrl_pb19_RQC"].astype(np.float64))
    d03_det = 0.5 * (d03_in["ctrl_det36_GWAS"].astype(np.float64) + d03_in["ctrl_det36_RQC"].astype(np.float64))

    res03 = evaluate_cohort_slice(
        "D03_GSE273677_sealed22", "CRISPRi_in_modality_primary", g03, model_vocab,
        cids03, tgs03, tgs03, d03_gt["obs_delta_pb19"].astype(np.float64), ctrl03_pb,
        d03_in["ref_R0_external_pb"].astype(np.float64), np.tile(r5_03_pb, (len(cids03), 1)),
        dev_res03_pb, r5_eff03_pb + b05_res03_pb, b05_res03_pb, r5_eff03_pb + b07_res03_pb, b07_res03_pb,
        cg03_r0, cg03_r5, hallmark_sets, c03_avg, d03_det,
    )
    pie03 = eval_pie_cohort_complete(
        _frz("pie_gse273677_s2.npz"), cids03, tgs03, tgs03, g03,
        d03_gt["obs_delta_pb19"].astype(np.float64), d03_gt["obs_delta_mpc36"].astype(np.float64),
        d03_gt["pert_lin36"].astype(np.float64), ctrl03_mc, ctrl03_ln,
        d03_gt["de_fdr"].astype(np.float64), d03_gt["de_tested"].astype(bool),
        d03_in["ref_R0_pie_native_mpc"].astype(np.float64), d03_in["ref_R0_pie_measured_mask"].astype(bool),
        np.tile(r5_03_mc, (len(cids03), 1)), b05_03_mc,
    )
    res03["pie_native_scale_audit"] = {k: v for k, v in pie03.items() if not k.endswith("_for_pathways")}
    obs03_pb_map = {(lb, tg): d03_gt["obs_delta_pb19"][i].astype(np.float64) for i, (lb, tg) in enumerate(zip(libs03, tgs03))}
    obs03_mc_map = {(lb, tg): d03_gt["obs_delta_mpc36"][i].astype(np.float64) for i, (lb, tg) in enumerate(zip(libs03, tgs03))}
    ctrl03_pb_ctx = {"GWAS": d03_in["ctrl_pb19_GWAS"].astype(np.float64), "RQC": d03_in["ctrl_pb19_RQC"].astype(np.float64)}
    ctrl03_mc_ctx = {"GWAS": d03_in["ctrl_mpc36_GWAS"].astype(np.float64), "RQC": d03_in["ctrl_mpc36_RQC"].astype(np.float64)}
    res03["state_task_eligible_audit"] = eval_state_cohort_complete(
        _frz("state_gse273677_s2.json"), g03, obs03_mc_map,
        d03_in["ref_R0_pie_native_mpc"].astype(np.float64), {"GWAS": r5_03_mc, "RQC": r5_03_mc},
        {"EndoC_bH1_GWAS": "GWAS", "EndoC_bH1_RQC": "RQC"},
        ctrl_by_ctx=ctrl03_mc_ctx, evaluation_scale="native_mpc_clipped_refs",
        obs_pb_by_ctx_gene=obs03_pb_map, ctrl_pb_by_ctx=ctrl03_pb_ctx,
        r0_pb_vec=d03_in["ref_R0_external_pb"].astype(np.float64), r5_pb_by_ctx={"GWAS": r5_03_pb, "RQC": r5_03_pb},
    )
    results["cohorts"]["D03_GSE273677"] = res03
    nested03, _ = compute_genuinely_nested_reference_draws(d03_in["dev_delta_pb19"].astype(np.float64), ctrl03_pb, d03_gt["obs_delta_pb19"].astype(np.float64))
    results["cpu_nested_reference_curves_20repeats"]["D03_GSE273677"] = nested03
    print(f"[NB31] Completed D03_GSE273677 ({time.time() - t0:.1f}s)")

    # --- COHORT 2: D02_GSE327644 Cross-Modality KO (167 x 2) ---
    d02_in = np.load(_in("stage_c_gse327644_inputs_LEAKAGE_FREE.npz"), allow_pickle=True)
    d02_gt = np.load(_in("CUSTODIAN_ONLY_stage_c_gse327644_sealed167_gt.npz"), allow_pickle=True)
    g02 = [str(g) for g in d02_in["genes"].tolist()]
    assert g02 == [str(g) for g in d02_gt["genes"].tolist()]
    g2i02 = {g: i for i, g in enumerate(g02)}
    dev02_g = [str(g) for g in d02_in["dev_genes"].tolist()]
    tst02_g = [str(g) for g in d02_in["sealed_test_genes"].tolist()]
    assert tst02_g == [str(g) for g in d02_gt["sealed_test_genes"].tolist()]
    ext02 = [d02_in[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]

    results["cohorts"]["D02_GSE327644_CrossModality_KO"] = {
        "modality_note": "CRISPR-Cas9 KO evaluated via CellGemma 'Gene knockdown:' prompt; analyzed strictly separately from CRISPRi cohorts; single donor RG5581."
    }
    pooled_02 = {k: [] for k in ("cids", "tgs", "cl", "obs_pb", "obs_mc", "plin", "c_pb", "c_mc", "c_ln", "fdr", "tst", "r5_pb", "r5_mc", "b05_pb", "b05_res", "b05_mc", "b07_pb", "b07_res", "cg_r0", "cg_r5")}
    obs02_pb_map, obs02_mc_map, dev02_res_by_st = {}, {}, {}
    for st in ("Ctrl", "LPS"):
        cids_st = [f"D02_GSE327644::{st}::{g}::SLICeVLP" for g in tst02_g]
        obs_st_pb = d02_gt[f"obs_delta_pb_{st}"].astype(np.float64)
        obs_st_mc = d02_gt[f"obs_delta_mpc_{st}"].astype(np.float64)
        plin_st = d02_gt[f"pert_lin_{st}"].astype(np.float64)
        fdr_st = d02_gt[f"de_fdr_{st}"].astype(np.float64)
        tst_st = d02_gt[f"de_tested_{st}"].astype(bool)
        c_pb_v = d02_in[f"ctrl_pb_{st}"].astype(np.float64)
        c_mc_v = d02_in[f"ctrl_mpc_{st}"].astype(np.float64)
        c_ln_v = d02_in[f"ctrl_lin_{st}"].astype(np.float64)
        c_dt_v = d02_in[f"ctrl_det_{st}"].astype(np.float64)
        c_pb_m = np.tile(c_pb_v, (len(tst02_g), 1))
        c_mc_m = np.tile(c_mc_v, (len(tst02_g), 1))
        c_ln_m = np.tile(c_ln_v, (len(tst02_g), 1))
        r5_st_pb = d02_in[f"ref_{st}_R5_pb"].astype(np.float64)
        r5_st_mc = d02_in[f"ref_{st}_R5_mpc"].astype(np.float64)

        dev_c_pb = np.tile(c_pb_v, (len(dev02_g), 1))
        dev_c_mc = np.tile(c_mc_v, (len(dev02_g), 1))
        dev_r5_eff_pb, _ = effective_clipped_reference(dev_c_pb, r5_st_pb)
        dev_r5_eff_mc, _ = effective_clipped_reference(dev_c_mc, r5_st_mc)
        dev_res_pb = d02_in[f"dev_delta_pb_{st}"].astype(np.float64) - dev_r5_eff_pb
        dev_res_mc = d02_in[f"dev_delta_mpc_{st}"].astype(np.float64) - dev_r5_eff_mc

        X_dev = build_7_features_generic(dev02_g, [st] * len(dev02_g), [st], dev_c_pb, ext02, g2i02)
        X_tst = build_7_features_generic(tst02_g, [st] * len(tst02_g), [st], c_pb_m, ext02, g2i02)
        b05_res = Ridge(alpha=1.0).fit(X_dev, dev_res_pb).predict(X_tst)
        b07_res = MLPRegressor(hidden_layer_sizes=(32,), alpha=1.0, max_iter=500, random_state=42).fit(X_dev, dev_res_pb).predict(X_tst)
        r5_eff_pb, _ = effective_clipped_reference(c_pb_m, r5_st_pb)
        r5_eff_mc, _ = effective_clipped_reference(c_mc_m, r5_st_mc)
        b05_mc = r5_eff_mc + Ridge(alpha=1.0).fit(X_dev, dev_res_mc).predict(X_tst)

        cg_r0_st = [cg_by_key[("D02_GSE327644", c, "R0")] for c in cids_st]
        cg_r5_st = [cg_by_key[("D02_GSE327644", c, "R5")] for c in cids_st]

        res_st = evaluate_cohort_slice(
            f"D02_GSE327644_{st}_sealed167", "CRISPR_KO_cross_modality_stress_arm", g02, model_vocab,
            cids_st, tst02_g, tst02_g, obs_st_pb, c_pb_m,
            d02_in["ref_R0_external_pb"].astype(np.float64), np.tile(r5_st_pb, (len(tst02_g), 1)),
            dev_res_pb, r5_eff_pb + b05_res, b05_res, r5_eff_pb + b07_res, b07_res,
            cg_r0_st, cg_r5_st, hallmark_sets, c_pb_v, c_dt_v,
        )
        results["cohorts"]["D02_GSE327644_CrossModality_KO"][st] = res_st
        nested_st, _ = compute_genuinely_nested_reference_draws(d02_in[f"dev_delta_pb_{st}"].astype(np.float64), c_pb_m, obs_st_pb)
        results["cpu_nested_reference_curves_20repeats"][f"D02_GSE327644_{st}"] = nested_st

        dev02_res_by_st[st] = dev_res_pb
        for i, tg in enumerate(tst02_g):
            obs02_pb_map[(st, tg)] = obs_st_pb[i]
            obs02_mc_map[(st, tg)] = obs_st_mc[i]
        pooled_02["cids"].extend(cids_st)
        pooled_02["tgs"].extend(tst02_g)
        pooled_02["cl"].extend(tst02_g)
        pooled_02["obs_pb"].append(obs_st_pb)
        pooled_02["obs_mc"].append(obs_st_mc)
        pooled_02["plin"].append(plin_st)
        pooled_02["c_pb"].append(c_pb_m)
        pooled_02["c_mc"].append(c_mc_m)
        pooled_02["c_ln"].append(c_ln_m)
        pooled_02["fdr"].append(fdr_st)
        pooled_02["tst"].append(tst_st)
        pooled_02["r5_pb"].append(np.tile(r5_st_pb, (len(tst02_g), 1)))
        pooled_02["r5_mc"].append(np.tile(r5_st_mc, (len(tst02_g), 1)))
        pooled_02["b05_pb"].append(r5_eff_pb + b05_res)
        pooled_02["b05_res"].append(b05_res)
        pooled_02["b05_mc"].append(b05_mc)
        pooled_02["b07_pb"].append(r5_eff_pb + b07_res)
        pooled_02["b07_res"].append(b07_res)
        pooled_02["cg_r0"].extend(cg_r0_st)
        pooled_02["cg_r5"].extend(cg_r5_st)

    dev02_blocks = [(slice(0, len(tst02_g)), dev02_res_by_st["Ctrl"]), (slice(len(tst02_g), 2 * len(tst02_g)), dev02_res_by_st["LPS"])]
    res02_pool = evaluate_cohort_slice(
        "D02_GSE327644_Pooled_TargetClustered_167x2", "CRISPR_KO_cross_modality_stress_arm", g02, model_vocab,
        pooled_02["cids"], pooled_02["tgs"], pooled_02["cl"], np.vstack(pooled_02["obs_pb"]), np.vstack(pooled_02["c_pb"]),
        d02_in["ref_R0_external_pb"].astype(np.float64), np.vstack(pooled_02["r5_pb"]),
        dev02_res_by_st["Ctrl"], np.vstack(pooled_02["b05_pb"]), np.vstack(pooled_02["b05_res"]),
        np.vstack(pooled_02["b07_pb"]), np.vstack(pooled_02["b07_res"]),
        pooled_02["cg_r0"], pooled_02["cg_r5"], hallmark_sets,
        0.5 * (d02_in["ctrl_pb_Ctrl"].astype(np.float64) + d02_in["ctrl_pb_LPS"].astype(np.float64)),
        0.5 * (d02_in["ctrl_det_Ctrl"].astype(np.float64) + d02_in["ctrl_det_LPS"].astype(np.float64)),
        dev_res_r5_pb_blocks=dev02_blocks,
    )
    pie02 = eval_pie_cohort_complete(
        _frz("pie_gse327644_s2.npz"), pooled_02["cids"], pooled_02["tgs"], pooled_02["cl"], g02,
        np.vstack(pooled_02["obs_pb"]), np.vstack(pooled_02["obs_mc"]), np.vstack(pooled_02["plin"]),
        np.vstack(pooled_02["c_mc"]), np.vstack(pooled_02["c_ln"]), np.vstack(pooled_02["fdr"]), np.vstack(pooled_02["tst"]),
        d02_in["ref_R0_pie_native_mpc"].astype(np.float64), d02_in["ref_R0_pie_measured_mask"].astype(bool),
        np.vstack(pooled_02["r5_mc"]), np.vstack(pooled_02["b05_mc"]),
    )
    res02_pool["pie_native_scale_audit"] = {k: v for k, v in pie02.items() if not k.endswith("_for_pathways")}
    res02_pool["state_task_eligible_audit"] = eval_state_cohort_complete(
        _frz("state_gse327644_s2.json"), g02, obs02_mc_map,
        d02_in["ref_R0_pie_native_mpc"].astype(np.float64),
        {"Ctrl": d02_in["ref_Ctrl_R5_mpc"].astype(np.float64), "LPS": d02_in["ref_LPS_R5_mpc"].astype(np.float64)},
        {"Macrophage_Ctrl": "Ctrl", "Macrophage_LPS": "LPS"},
        ctrl_by_ctx={"Ctrl": d02_in["ctrl_mpc_Ctrl"].astype(np.float64), "LPS": d02_in["ctrl_mpc_LPS"].astype(np.float64)},
        evaluation_scale="native_mpc_clipped_refs",
        obs_pb_by_ctx_gene=obs02_pb_map,
        ctrl_pb_by_ctx={"Ctrl": d02_in["ctrl_pb_Ctrl"].astype(np.float64), "LPS": d02_in["ctrl_pb_LPS"].astype(np.float64)},
        r0_pb_vec=d02_in["ref_R0_external_pb"].astype(np.float64),
        r5_pb_by_ctx={"Ctrl": d02_in["ref_Ctrl_R5_pb"].astype(np.float64), "LPS": d02_in["ref_LPS_R5_pb"].astype(np.float64)},
    )
    results["cohorts"]["D02_GSE327644_CrossModality_KO"]["Pooled_TargetClustered"] = res02_pool
    print(f"[NB31] Completed D02_GSE327644 ({time.time() - t0:.1f}s)")

    # --- COHORT 3: D01_GSE314342 Track S4b (4-Donor LODO CRISPRi, 60 x 4) ---
    d01_in = np.load(_in("stage_c_gse314342_inputs_LEAKAGE_FREE.npz"), allow_pickle=True)
    d01_gt = np.load(_in("CUSTODIAN_ONLY_stage_c_gse314342_frozen60_dual_gt.npz"), allow_pickle=True)
    g01 = [str(g) for g in d01_in["genes"].tolist()]
    assert g01 == [str(g) for g in d01_gt["genes"].tolist()]
    g2i01 = {g: i for i, g in enumerate(g01)}
    dev01_g = [str(g) for g in d01_in["dev_genes"].tolist()]
    val01_g = [str(g) for g in d01_in["val_genes"].tolist()]
    f60 = [str(g) for g in d01_in["frozen60_genes"].tolist()]
    assert f60 == [str(g) for g in d01_gt["frozen60_genes"].tolist()]
    ext01 = [d01_in[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]

    pooled_01 = {k: [] for k in ("cids", "tgs", "cl", "obs_pb", "obs_mc", "plin", "c_pb", "c_mc", "c_ln", "fdr", "tst", "r5_pb", "r5_mc", "b05_pb", "b05_res", "b05_mc", "b07_pb", "b07_res", "cg_r0", "cg_r5")}
    donor_summaries = {}
    s4a_val_rows = []
    obs01_pb_map, obs01_mc_map, dev01_res_by_d = {}, {}, {}

    for d in ("D1", "D2", "D3", "D4"):
        cids_d = [f"D01_GSE314342::{d}_Rest::{g}::CRISPRi" for g in f60]
        obs_d_pb = d01_gt[f"obs_delta_pb_{d}"].astype(np.float64)
        obs_d_mc = d01_gt[f"obs_delta_mpc_{d}"].astype(np.float64)
        plin_d = d01_gt[f"pert_lin_{d}"].astype(np.float64)
        fdr_d = d01_gt[f"de_fdr_{d}"].astype(np.float64)
        tst_d = d01_gt[f"de_tested_{d}"].astype(bool)
        c_pb_v = d01_in[f"ctrl_pb_{d}"].astype(np.float64)
        c_mc_v = d01_in[f"ctrl_mpc_{d}"].astype(np.float64)
        c_ln_v = d01_in[f"ctrl_lin_{d}"].astype(np.float64)
        c_pb_m = np.tile(c_pb_v, (len(f60), 1))
        c_mc_m = np.tile(c_mc_v, (len(f60), 1))
        c_ln_m = np.tile(c_ln_v, (len(f60), 1))
        r5_d_pb = d01_in[f"ref_LODO_{d}_R5_pb"].astype(np.float64)
        r5_d_mc = d01_in[f"ref_LODO_{d}_R5_mpc"].astype(np.float64)

        dev3_pb = d01_in[f"dev3_pb_holdout_{d}"].astype(np.float64)
        dev3_mc = d01_in[f"dev3_mpc_holdout_{d}"].astype(np.float64)
        train_ds = [td for td in ("D1", "D2", "D3", "D4") if td != d]
        tr_c_pb_v = np.mean([d01_in[f"ctrl_pb_{td}"].astype(np.float64) for td in train_ds], axis=0)
        tr_c_mc_v = np.mean([d01_in[f"ctrl_mpc_{td}"].astype(np.float64) for td in train_ds], axis=0)
        tr_c_pb_m = np.tile(tr_c_pb_v, (len(dev01_g), 1))
        tr_c_mc_m = np.tile(tr_c_mc_v, (len(dev01_g), 1))
        dev_r5_eff_pb, _ = effective_clipped_reference(tr_c_pb_m, r5_d_pb)
        dev_r5_eff_mc, _ = effective_clipped_reference(tr_c_mc_m, r5_d_mc)
        dev_res_pb = dev3_pb - dev_r5_eff_pb
        dev_res_mc = dev3_mc - dev_r5_eff_mc

        X_dev = build_7_features_generic(dev01_g, ["Rest"] * len(dev01_g), ["Rest"], tr_c_pb_m, ext01, g2i01)
        X_tst = build_7_features_generic(f60, ["Rest"] * len(f60), ["Rest"], c_pb_m, ext01, g2i01)
        b05_res = Ridge(alpha=1.0).fit(X_dev, dev_res_pb).predict(X_tst)
        b07_res = MLPRegressor(hidden_layer_sizes=(32,), alpha=1.0, max_iter=300, random_state=42).fit(X_dev, dev_res_pb).predict(X_tst)
        r5_eff_pb, _ = effective_clipped_reference(c_pb_m, r5_d_pb)
        r5_eff_mc, _ = effective_clipped_reference(c_mc_m, r5_d_mc)
        b05_mc = r5_eff_mc + Ridge(alpha=1.0).fit(X_dev, dev_res_mc).predict(X_tst)

        cg_r0_d = [cg_by_key[("D01_GSE314342", c, "R0")] for c in cids_d]
        cg_r5_d = [cg_by_key[("D01_GSE314342", c, "R5")] for c in cids_d]

        v_obs = d01_in[f"val_obs_pb_{d}"].astype(np.float64)
        v_b04 = d01_in[f"val_train3d_pb_holdout_{d}"].astype(np.float64)
        v_r5, _ = effective_clipped_reference(np.tile(c_pb_v, (len(val01_g), 1)), r5_d_pb)
        s4a_val_rows.append({
            "held_out_donor": d,
            "n_val_targets": len(val01_g),
            "B03_R5_3donor_val_pearson": evaluate_continuous_v13(v_obs, v_r5, g01, val01_g)["pearson_all_mean"],
            "B04_same_pert_3donor_val_pearson": evaluate_continuous_v13(v_obs, v_b04, g01, val01_g)["pearson_all_mean"],
        })

        p_r5_d, _, def_d = summarize_decoding_defects_v13(cg_r5_d, g01, model_vocab)
        e4_cg_d = evaluate_e04a_pure_rank_null(obs_d_pb - r5_eff_pb, g01, [p.ordered_signed for p in p_r5_d], n_null_draws=1000, seed=20261203)
        e4_b5_d = evaluate_e04a_pure_rank_null(obs_d_pb - r5_eff_pb, g01, continuous_residual_to_ranked_signed(b05_res, g01), n_null_draws=1000, seed=20261203)
        donor_summaries[d] = {
            "n_targets": len(f60),
            "CellGemma_R5_SP50": e4_cg_d["by_K"]["50"]["signed_precision"],
            "B05_Ridge_R5_SP50": e4_b5_d["by_K"]["50"]["signed_precision"],
            "PureNull_SP50": e4_cg_d["by_K"]["50"]["pure_rank_null_sp"],
            "B03_R5_pearson": evaluate_continuous_v13(obs_d_pb, r5_eff_pb, g01, f60)["pearson_all_mean"],
            "B05_Ridge_pearson": evaluate_continuous_v13(obs_d_pb, r5_eff_pb + b05_res, g01, f60)["pearson_all_mean"],
            "EOS_rate_R5": def_d["eos_rate"],
        }
        nested_d, _ = compute_genuinely_nested_reference_draws(dev3_pb, c_pb_m, obs_d_pb)
        results["cpu_nested_reference_curves_20repeats"][f"D01_GSE314342_{d}"] = nested_d

        dev01_res_by_d[d] = dev_res_pb
        for i, tg in enumerate(f60):
            obs01_pb_map[(d, tg)] = obs_d_pb[i]
            obs01_mc_map[(d, tg)] = obs_d_mc[i]
        pooled_01["cids"].extend(cids_d)
        pooled_01["tgs"].extend(f60)
        pooled_01["cl"].extend(f60)
        pooled_01["obs_pb"].append(obs_d_pb)
        pooled_01["obs_mc"].append(obs_d_mc)
        pooled_01["plin"].append(plin_d)
        pooled_01["c_pb"].append(c_pb_m)
        pooled_01["c_mc"].append(c_mc_m)
        pooled_01["c_ln"].append(c_ln_m)
        pooled_01["fdr"].append(fdr_d)
        pooled_01["tst"].append(tst_d)
        pooled_01["r5_pb"].append(np.tile(r5_d_pb, (len(f60), 1)))
        pooled_01["r5_mc"].append(np.tile(r5_d_mc, (len(f60), 1)))
        pooled_01["b05_pb"].append(r5_eff_pb + b05_res)
        pooled_01["b05_res"].append(b05_res)
        pooled_01["b05_mc"].append(b05_mc)
        pooled_01["b07_pb"].append(r5_eff_pb + b07_res)
        pooled_01["b07_res"].append(b07_res)
        pooled_01["cg_r0"].extend(cg_r0_d)
        pooled_01["cg_r5"].extend(cg_r5_d)

    c01_avg = np.mean([d01_in[f"ctrl_pb_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)
    d01_det = np.mean([d01_in[f"ctrl_det_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)
    dev01_blocks = [(slice(di * len(f60), (di + 1) * len(f60)), dev01_res_by_d[d]) for di, d in enumerate(("D1", "D2", "D3", "D4"))]

    res01 = evaluate_cohort_slice(
        "D01_GSE314342_TrackS4b_Full4DonorLODO_60x4", "CRISPRi_in_modality_primary_TrackS4b", g01, model_vocab,
        pooled_01["cids"], pooled_01["tgs"], pooled_01["cl"], np.vstack(pooled_01["obs_pb"]), np.vstack(pooled_01["c_pb"]),
        d01_in["ref_R0_external_pb"].astype(np.float64), np.vstack(pooled_01["r5_pb"]),
        dev01_res_by_d["D1"], np.vstack(pooled_01["b05_pb"]), np.vstack(pooled_01["b05_res"]),
        np.vstack(pooled_01["b07_pb"]), np.vstack(pooled_01["b07_res"]),
        pooled_01["cg_r0"], pooled_01["cg_r5"], hallmark_sets, c01_avg, d01_det,
        dev_res_r5_pb_blocks=dev01_blocks,
    )
    pie01 = eval_pie_cohort_complete(
        _frz("pie_gse314342_s2.npz"), pooled_01["cids"], pooled_01["tgs"], pooled_01["cl"], g01,
        np.vstack(pooled_01["obs_pb"]), np.vstack(pooled_01["obs_mc"]), np.vstack(pooled_01["plin"]),
        np.vstack(pooled_01["c_mc"]), np.vstack(pooled_01["c_ln"]), np.vstack(pooled_01["fdr"]), np.vstack(pooled_01["tst"]),
        d01_in["ref_R0_pie_native_mpc"].astype(np.float64), d01_in["ref_R0_pie_measured_mask"].astype(bool),
        np.vstack(pooled_01["r5_mc"]), np.vstack(pooled_01["b05_mc"]),
    )
    res01["pie_native_scale_audit"] = {k: v for k, v in pie01.items() if not k.endswith("_for_pathways")}
    res01["state_task_eligible_audit"] = eval_state_cohort_complete(
        _frz("state_gse314342_s2.json"), g01, obs01_mc_map,
        d01_in["ref_R0_pie_native_mpc"].astype(np.float64),
        {d: d01_in[f"ref_LODO_{d}_R5_mpc"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")},
        {f"TCell_CD4_{d}_Rest": d for d in ("D1", "D2", "D3", "D4")},
        ctrl_by_ctx={d: d01_in[f"ctrl_mpc_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")},
        evaluation_scale="native_mpc_clipped_refs",
        obs_pb_by_ctx_gene=obs01_pb_map,
        ctrl_pb_by_ctx={d: d01_in[f"ctrl_pb_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")},
        r0_pb_vec=d01_in["ref_R0_external_pb"].astype(np.float64),
        r5_pb_by_ctx={d: d01_in[f"ref_LODO_{d}_R5_pb"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")},
    )
    res01["per_donor_breakdown_TrackS4b"] = donor_summaries
    res01["Track_S4a_known_pert_unseen_donor_validation_B04_eligible"] = s4a_val_rows
    results["cohorts"]["D01_GSE314342_TrackS4b"] = res01
    print(f"[NB31] Completed D01_GSE314342 ({time.time() - t0:.1f}s)")

    # --- GPU 100-CONDITION STRESS CURVE (R0..R5) ---
    stress_p = resolve_file(data_root, "04_splits/stage_c_s2_frozen_100_stress_curve_conditions.tsv", "stage_c_s2_frozen_100_stress_curve_conditions.tsv")
    df_stress = pd.read_csv(stress_p, sep="\t")
    stress_out = {}
    for rlvl in ("R0", "R1", "R2", "R3", "R4", "R5"):
        sp_cg_all, r_ref_all, r_cg_all, eos_all = [], [], [], []
        for _, row in df_stress.iterrows():
            ds, cid, donor, st, tg = row["dataset_id"], row["condition_id"], row["donor"], row["stimulation_state"], row["perturbation_gene"]
            rec = cg_by_key[(ds, cid, rlvl)]
            eos_all.append(1.0 if rec.get("hit_eos") else 0.0)
            if ds == "D03_GSE273677":
                idx = cids03.index(cid)
                obs_v = d03_gt["obs_delta_pb19"][idx].astype(np.float64)
                ctrl_v = d03_in[f"ctrl_pb19_{st}"].astype(np.float64)
                ref_v = d03_in["ref_R0_external_pb"].astype(np.float64) if rlvl == "R0" else d03_in[f"ref_{rlvl}_pb"].astype(np.float64)
                gs = g03
            elif ds == "D02_GSE327644":
                idx = tst02_g.index(tg)
                obs_v = d02_gt["obs_delta_pb_Ctrl"][idx].astype(np.float64)
                ctrl_v = d02_in["ctrl_pb_Ctrl"].astype(np.float64)
                ref_v = d02_in["ref_R0_external_pb"].astype(np.float64) if rlvl == "R0" else d02_in[f"ref_Ctrl_{rlvl}_pb"].astype(np.float64)
                gs = g02
            else:
                idx = f60.index(tg)
                obs_v = d01_gt[f"obs_delta_pb_{donor}"][idx].astype(np.float64)
                ctrl_v = d01_in[f"ctrl_pb_{donor}"].astype(np.float64)
                ref_v = d01_in["ref_R0_external_pb"].astype(np.float64) if rlvl == "R0" else d01_in[f"ref_LODO_{donor}_{rlvl}_pb"].astype(np.float64)
                gs = g01
            eff_r, _ = effective_clipped_reference(ctrl_v[None, :], ref_v)
            p_o = parse_cellgemma_output(rec["raw_text"], gs, model_vocab=model_vocab)
            tr_o = bool(rec.get("truncated", not rec.get("hit_eos", False)))
            d_cg, _, _ = reconstruct_k562_official_exact([p_o], [tr_o], gs, ctrl_v[None, :], ref_v, apply_truncation_floor=True)
            e4 = evaluate_e04a_pure_rank_null((obs_v - eff_r[0])[None, :], gs, [p_o.ordered_signed], ks=(50,), n_null_draws=1000, seed=42)
            sp_cg_all.append(e4["by_K"]["50"]["signed_precision"])
            r_ref_all.append(pearson_nan(obs_v, eff_r[0]))
            r_cg_all.append(pearson_nan(obs_v, d_cg[0]))
        stress_out[rlvl] = {
            "n_conditions": len(df_stress),
            "ref_only_pearson_mean": round(float(np.nanmean(r_ref_all)), 5),
            "cellgemma_official_pearson_mean": round(float(np.nanmean(r_cg_all)), 5),
            "cellgemma_sp50_mean": round(float(np.mean(sp_cg_all)), 5),
            "cellgemma_eos_rate": round(float(np.mean(eos_all)), 4),
        }
    results["stress_curve_gpu_100conds_R1_R4"] = stress_out

    out_json = out_dir / "nb31_reproduced_stage_c_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    _render_stage_c_figure(results, out_dir / "nb31_reproduced_summary.png")

    if reference_v14_json is not None and reference_v14_json.exists():
        ref = json.loads(reference_v14_json.read_text(encoding="utf-8"))
        all_diffs = compare_numeric_trees(results, ref)
        # Separate deterministic metrics (SP@50, Pearson, EOS, PIE, STATE) from MLP/BLAS micro-jitter
        primary_diffs = [d for d in all_diffs if ("layer2_primary_e04a" in d["key"] and "B07_MLP" not in d["key"]) or "layer3_operational_integrity" in d["key"] or "pie_native_scale_audit" in d["key"] or "state_task_eligible_audit" in d["key"]]
        max_primary = max((d["abs_diff"] for d in primary_diffs), default=0.0)
        max_all = max((d["abs_diff"] for d in all_diffs), default=0.0)
        top_diffs = sorted(all_diffs, key=lambda x: -x["abs_diff"])[:15]
        rep_diff = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "platform": platform.platform(),
            "elapsed_sec": round(time.time() - t0, 2),
            "n_numeric_leaves_compared": len(all_diffs),
            "n_primary_and_comparator_leaves": len(primary_diffs),
            "max_abs_diff_primary_and_comparators": max_primary,
            "max_abs_diff_all_leaves_incl_mlp": max_all,
            "exact_reproduction_primary_pass": bool(max_primary <= 1e-5),
            "top_15_largest_diffs": top_diffs,
        }
        (out_dir / "nb31_reproduction_diff_vs_v14.json").write_text(json.dumps(rep_diff, indent=2), encoding="utf-8")
        print(
            f"[NB31 REPRODUCTION CHECK] compared={len(all_diffs)} leaves | "
            f"max_primary_diff={max_primary:.2e} | max_all_diff={max_all:.2e} | PASS={rep_diff['exact_reproduction_primary_pass']}"
        )

    print(f"=== NB31 PORTABLE REPRODUCTION COMPLETE ({time.time() - t0:.1f}s) -> {out_json} ===")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out-dir", type=Path, default=Path("nb31_reproduction"))
    ap.add_argument("--reference-v14-json", type=Path, default=None)
    args = ap.parse_args()
    run_portable_confirmatory_evaluation(args.data_root, args.out_dir, args.reference_v14_json)


if __name__ == "__main__":
    main()
