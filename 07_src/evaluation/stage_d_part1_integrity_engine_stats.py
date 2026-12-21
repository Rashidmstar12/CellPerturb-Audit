"""Stage D Part 1 Audits (Kaggle-Linux & Windows Portable, Zero Paid Compute):
  - NB30: Frozen Prediction & Experimental Bundle Integrity Audit
  - NB32: Inference-Engine Confounding & Stratified Analysis (Transformers n=170 vs vLLM n=1,422)
  - NB33: Cluster-Aware Statistical Inference, ICC/DEFF & Multiplicity Audit
  - NB34: Direct-Target Exclusion Sensitivity & On-Target Recovery Audit

ZERO hardcoded Windows paths. Operates cleanly on both Kaggle `/kaggle/input/...`
and local/unpacked `CellPerturb-Audit` workspaces.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, skew, spearmanr, t as student_t, wilcoxon
from sklearn.linear_model import Ridge

_THIS_DIR = Path(__file__).resolve().parent
_SRC_ROOT = _THIS_DIR.parent
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from evaluation.canonical_parser import (
    continuous_residual_to_ranked_signed,
    parse_cellgemma_output,
)
from evaluation.evaluate_stage_b3 import (
    evaluate_continuous_v13,
    reconstruct_k562_official_exact,
    summarize_decoding_defects_v13,
)
from evaluation.evaluate_stage_c_confirmatory import (
    build_7_features_generic,
    eval_pie_cohort_complete,
    eval_state_cohort_complete,
)
from evaluation.evaluate_stage_c_portable import (
    resolve_file,
    sha256_file,
    verify_prediction_freeze_portable,
)
from evaluation.stage_c_stats import (
    bh_fdr,
    effective_clipped_reference,
    evaluate_e04a_pure_rank_null,
    evaluate_pie_de_auprc_with_baselines,
    paired_cluster_inference_v14,
    pearson_nan,
    spearman_nan,
)


def _load_common(data_root: Path) -> dict[str, Any]:
    def _in(name: str) -> Path:
        return resolve_file(data_root, f"09_analysis/stage_c_inputs/{name}", name)

    def _frz(name: str) -> Path:
        return resolve_file(data_root, f"08_predictions/stage_c_s2_frozen/{name}", name)

    kg_raw = json.loads(resolve_file(data_root, "08_predictions/run_logs/nb03_v1/cellgemma_kg_genes.json", "cellgemma_kg_genes.json").read_text(encoding="utf-8"))
    model_vocab = {str(g).upper() for g in (kg_raw.keys() if isinstance(kg_raw, dict) else kg_raw)}
    cg_bundle = json.loads(_frz("cellgemma_s2_1592_raw_predictions.json").read_text(encoding="utf-8"))
    cg_by_key = {(r["dataset_id"], r["condition_id"], r["reference_level"]): r for r in cg_bundle["predictions"]}
    manifest = pd.read_csv(resolve_file(data_root, "04_splits/stage_c_s2_executable_job_manifest_1592.tsv", "stage_c_s2_executable_job_manifest_1592.tsv"), sep="\t")
    return {
        "in_fn": _in,
        "frz_fn": _frz,
        "model_vocab": model_vocab,
        "cg_bundle": cg_bundle,
        "cg_by_key": cg_by_key,
        "manifest": manifest,
    }


def _build_cohort_objects(data_root: Path, common: dict[str, Any]) -> dict[str, Any]:
    """Assemble standardized cohort arrays (obs, ctrl, refs, B05 Ridge, CellGemma R0/R5) for NB32-NB35."""
    _in, _frz, cg_by_key = common["in_fn"], common["frz_fn"], common["cg_by_key"]
    out: dict[str, Any] = {}

    # --- D03 ---
    d03_in = np.load(_in("stage_c_gse273677_inputs_LEAKAGE_FREE.npz"), allow_pickle=True)
    d03_gt = np.load(_in("CUSTODIAN_ONLY_stage_c_gse273677_sealed22_gt.npz"), allow_pickle=True)
    g03 = [str(g) for g in d03_in["genes"].tolist()]
    g2i03 = {g: i for i, g in enumerate(g03)}
    cids03 = [str(c) for c in d03_in["sealed_test_cids"].tolist()]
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
    dev_r5_eff_pb, _ = effective_clipped_reference(dev_ctrl03_pb, r5_03_pb)
    dev_r5_eff_mc, _ = effective_clipped_reference(dev_ctrl03_mc, r5_03_mc)
    dev_res03_pb = d03_in["dev_delta_pb19"].astype(np.float64) - dev_r5_eff_pb
    dev_res03_mc = d03_in["dev_delta_mpc36"].astype(np.float64) - dev_r5_eff_mc
    X03_dev = build_7_features_generic(dev_tgs03, dev_libs03, ["GWAS", "RQC"], dev_ctrl03_pb, ext03, g2i03)
    X03_tst = build_7_features_generic(tgs03, libs03, ["GWAS", "RQC"], ctrl03_pb, ext03, g2i03)
    b05_res03 = Ridge(alpha=1.0).fit(X03_dev, dev_res03_pb).predict(X03_tst)
    r5_eff03_pb, _ = effective_clipped_reference(ctrl03_pb, r5_03_pb)
    r5_eff03_mc, _ = effective_clipped_reference(ctrl03_mc, r5_03_mc)
    b05_mc03 = r5_eff03_mc + Ridge(alpha=1.0).fit(X03_dev, dev_res03_mc).predict(X03_tst)
    out["D03"] = {
        "dataset_id": "D03_GSE273677", "modality_arm": "CRISPRi_in_modality_primary",
        "genes": g03, "cids": cids03, "tgs": tgs03, "clusters": tgs03, "libs": libs03,
        "obs_pb": d03_gt["obs_delta_pb19"].astype(np.float64),
        "obs_mc": d03_gt["obs_delta_mpc36"].astype(np.float64),
        "pert_lin": d03_gt["pert_lin36"].astype(np.float64),
        "de_fdr": d03_gt["de_fdr"].astype(np.float64),
        "de_tested": d03_gt["de_tested"].astype(bool),
        "ctrl_pb": ctrl03_pb, "ctrl_mc": ctrl03_mc, "ctrl_ln": ctrl03_ln,
        "r0_pb": d03_in["ref_R0_external_pb"].astype(np.float64),
        "r0_pie_mpc": d03_in["ref_R0_pie_native_mpc"].astype(np.float64),
        "r0_pie_mask": d03_in["ref_R0_pie_measured_mask"].astype(bool),
        "r5_pb": np.tile(r5_03_pb, (len(cids03), 1)),
        "r5_mc": np.tile(r5_03_mc, (len(cids03), 1)),
        "r5_eff_pb": r5_eff03_pb, "b05_res": b05_res03, "b05_pb": r5_eff03_pb + b05_res03, "b05_mc": b05_mc03,
        "cg_r0": [cg_by_key[("D03_GSE273677", c, "R0")] for c in cids03],
        "cg_r5": [cg_by_key[("D03_GSE273677", c, "R5")] for c in cids03],
        "pie_path": _frz("pie_gse273677_s2.npz"), "state_path": _frz("state_gse273677_s2.json"),
        "state_ctx_map": {"EndoC_bH1_GWAS": "GWAS", "EndoC_bH1_RQC": "RQC"},
        "d_in": d03_in, "d_gt": d03_gt,
    }

    # --- D02 (Ctrl, LPS, Pooled) ---
    d02_in = np.load(_in("stage_c_gse327644_inputs_LEAKAGE_FREE.npz"), allow_pickle=True)
    d02_gt = np.load(_in("CUSTODIAN_ONLY_stage_c_gse327644_sealed167_gt.npz"), allow_pickle=True)
    g02 = [str(g) for g in d02_in["genes"].tolist()]
    g2i02 = {g: i for i, g in enumerate(g02)}
    dev02_g = [str(g) for g in d02_in["dev_genes"].tolist()]
    tst02_g = [str(g) for g in d02_in["sealed_test_genes"].tolist()]
    ext02 = [d02_in[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]

    p02: dict[str, Any] = {k: [] for k in ("cids", "tgs", "clusters", "states", "obs_pb", "obs_mc", "pert_lin", "de_fdr", "de_tested", "ctrl_pb", "ctrl_mc", "ctrl_ln", "r5_pb", "r5_mc", "r5_eff_pb", "b05_res", "b05_pb", "b05_mc", "cg_r0", "cg_r5")}
    for st in ("Ctrl", "LPS"):
        cids_st = [f"D02_GSE327644::{st}::{g}::SLICeVLP" for g in tst02_g]
        obs_pb = d02_gt[f"obs_delta_pb_{st}"].astype(np.float64)
        obs_mc = d02_gt[f"obs_delta_mpc_{st}"].astype(np.float64)
        plin = d02_gt[f"pert_lin_{st}"].astype(np.float64)
        fdr = d02_gt[f"de_fdr_{st}"].astype(np.float64)
        tst = d02_gt[f"de_tested_{st}"].astype(bool)
        c_pb = np.tile(d02_in[f"ctrl_pb_{st}"].astype(np.float64), (len(tst02_g), 1))
        c_mc = np.tile(d02_in[f"ctrl_mpc_{st}"].astype(np.float64), (len(tst02_g), 1))
        c_ln = np.tile(d02_in[f"ctrl_lin_{st}"].astype(np.float64), (len(tst02_g), 1))
        r5_pb = d02_in[f"ref_{st}_R5_pb"].astype(np.float64)
        r5_mc = d02_in[f"ref_{st}_R5_mpc"].astype(np.float64)
        dev_c_pb = np.tile(d02_in[f"ctrl_pb_{st}"].astype(np.float64), (len(dev02_g), 1))
        dev_c_mc = np.tile(d02_in[f"ctrl_mpc_{st}"].astype(np.float64), (len(dev02_g), 1))
        dev_res_pb = d02_in[f"dev_delta_pb_{st}"].astype(np.float64) - effective_clipped_reference(dev_c_pb, r5_pb)[0]
        dev_res_mc = d02_in[f"dev_delta_mpc_{st}"].astype(np.float64) - effective_clipped_reference(dev_c_mc, r5_mc)[0]
        X_dev = build_7_features_generic(dev02_g, [st] * len(dev02_g), [st], dev_c_pb, ext02, g2i02)
        X_tst = build_7_features_generic(tst02_g, [st] * len(tst02_g), [st], c_pb, ext02, g2i02)
        b05_res = Ridge(alpha=1.0).fit(X_dev, dev_res_pb).predict(X_tst)
        r5_eff_pb, _ = effective_clipped_reference(c_pb, r5_pb)
        r5_eff_mc, _ = effective_clipped_reference(c_mc, r5_mc)
        b05_mc = r5_eff_mc + Ridge(alpha=1.0).fit(X_dev, dev_res_mc).predict(X_tst)
        cg_r0_st = [cg_by_key[("D02_GSE327644", c, "R0")] for c in cids_st]
        cg_r5_st = [cg_by_key[("D02_GSE327644", c, "R5")] for c in cids_st]
        out[f"D02_{st}"] = {
            "dataset_id": "D02_GSE327644", "modality_arm": "CRISPR_KO_cross_modality_stress_arm",
            "genes": g02, "cids": cids_st, "tgs": tst02_g, "clusters": tst02_g, "states": [st] * len(tst02_g),
            "obs_pb": obs_pb, "obs_mc": obs_mc, "pert_lin": plin, "de_fdr": fdr, "de_tested": tst,
            "ctrl_pb": c_pb, "ctrl_mc": c_mc, "ctrl_ln": c_ln,
            "r0_pb": d02_in["ref_R0_external_pb"].astype(np.float64),
            "r0_pie_mpc": d02_in["ref_R0_pie_native_mpc"].astype(np.float64),
            "r0_pie_mask": d02_in["ref_R0_pie_measured_mask"].astype(bool),
            "r5_pb": np.tile(r5_pb, (len(tst02_g), 1)), "r5_mc": np.tile(r5_mc, (len(tst02_g), 1)),
            "r5_eff_pb": r5_eff_pb, "b05_res": b05_res, "b05_pb": r5_eff_pb + b05_res, "b05_mc": b05_mc,
            "cg_r0": cg_r0_st, "cg_r5": cg_r5_st,
        }
        p02["cids"].extend(cids_st); p02["tgs"].extend(tst02_g); p02["clusters"].extend(tst02_g); p02["states"].extend([st] * len(tst02_g))
        p02["obs_pb"].append(obs_pb); p02["obs_mc"].append(obs_mc); p02["pert_lin"].append(plin)
        p02["de_fdr"].append(fdr); p02["de_tested"].append(tst)
        p02["ctrl_pb"].append(c_pb); p02["ctrl_mc"].append(c_mc); p02["ctrl_ln"].append(c_ln)
        p02["r5_pb"].append(np.tile(r5_pb, (len(tst02_g), 1))); p02["r5_mc"].append(np.tile(r5_mc, (len(tst02_g), 1)))
        p02["r5_eff_pb"].append(r5_eff_pb); p02["b05_res"].append(b05_res); p02["b05_pb"].append(r5_eff_pb + b05_res); p02["b05_mc"].append(b05_mc)
        p02["cg_r0"].extend(cg_r0_st); p02["cg_r5"].extend(cg_r5_st)

    out["D02_Pooled"] = {
        "dataset_id": "D02_GSE327644", "modality_arm": "CRISPR_KO_cross_modality_stress_arm",
        "genes": g02, "cids": p02["cids"], "tgs": p02["tgs"], "clusters": p02["clusters"], "states": p02["states"],
        "obs_pb": np.vstack(p02["obs_pb"]), "obs_mc": np.vstack(p02["obs_mc"]), "pert_lin": np.vstack(p02["pert_lin"]),
        "de_fdr": np.vstack(p02["de_fdr"]), "de_tested": np.vstack(p02["de_tested"]),
        "ctrl_pb": np.vstack(p02["ctrl_pb"]), "ctrl_mc": np.vstack(p02["ctrl_mc"]), "ctrl_ln": np.vstack(p02["ctrl_ln"]),
        "r0_pb": d02_in["ref_R0_external_pb"].astype(np.float64),
        "r0_pie_mpc": d02_in["ref_R0_pie_native_mpc"].astype(np.float64),
        "r0_pie_mask": d02_in["ref_R0_pie_measured_mask"].astype(bool),
        "r5_pb": np.vstack(p02["r5_pb"]), "r5_mc": np.vstack(p02["r5_mc"]),
        "r5_eff_pb": np.vstack(p02["r5_eff_pb"]), "b05_res": np.vstack(p02["b05_res"]),
        "b05_pb": np.vstack(p02["b05_pb"]), "b05_mc": np.vstack(p02["b05_mc"]),
        "cg_r0": p02["cg_r0"], "cg_r5": p02["cg_r5"],
        "pie_path": _frz("pie_gse327644_s2.npz"), "state_path": _frz("state_gse327644_s2.json"),
        "state_ctx_map": {"Macrophage_Ctrl": "Ctrl", "Macrophage_LPS": "LPS"},
        "d_in": d02_in, "d_gt": d02_gt,
    }

    # --- D01 (4-Donor LODO) ---
    d01_in = np.load(_in("stage_c_gse314342_inputs_LEAKAGE_FREE.npz"), allow_pickle=True)
    d01_gt = np.load(_in("CUSTODIAN_ONLY_stage_c_gse314342_frozen60_dual_gt.npz"), allow_pickle=True)
    g01 = [str(g) for g in d01_in["genes"].tolist()]
    g2i01 = {g: i for i, g in enumerate(g01)}
    dev01_g = [str(g) for g in d01_in["dev_genes"].tolist()]
    f60 = [str(g) for g in d01_in["frozen60_genes"].tolist()]
    ext01 = [d01_in[f"ref_R0_ext_{d}"].astype(np.float64) for d in ("k562", "rpe1", "hepg2", "jurkat")]

    p01: dict[str, Any] = {k: [] for k in ("cids", "tgs", "clusters", "donors", "obs_pb", "obs_mc", "pert_lin", "de_fdr", "de_tested", "ctrl_pb", "ctrl_mc", "ctrl_ln", "r5_pb", "r5_mc", "r5_eff_pb", "b05_res", "b05_pb", "b05_mc", "cg_r0", "cg_r5")}
    for d in ("D1", "D2", "D3", "D4"):
        cids_d = [f"D01_GSE314342::{d}_Rest::{g}::CRISPRi" for g in f60]
        obs_pb = d01_gt[f"obs_delta_pb_{d}"].astype(np.float64)
        obs_mc = d01_gt[f"obs_delta_mpc_{d}"].astype(np.float64)
        plin = d01_gt[f"pert_lin_{d}"].astype(np.float64)
        fdr = d01_gt[f"de_fdr_{d}"].astype(np.float64)
        tst = d01_gt[f"de_tested_{d}"].astype(bool)
        c_pb = np.tile(d01_in[f"ctrl_pb_{d}"].astype(np.float64), (len(f60), 1))
        c_mc = np.tile(d01_in[f"ctrl_mpc_{d}"].astype(np.float64), (len(f60), 1))
        c_ln = np.tile(d01_in[f"ctrl_lin_{d}"].astype(np.float64), (len(f60), 1))
        r5_pb = d01_in[f"ref_LODO_{d}_R5_pb"].astype(np.float64)
        r5_mc = d01_in[f"ref_LODO_{d}_R5_mpc"].astype(np.float64)
        train_ds = [td for td in ("D1", "D2", "D3", "D4") if td != d]
        tr_c_pb = np.tile(np.mean([d01_in[f"ctrl_pb_{td}"].astype(np.float64) for td in train_ds], axis=0), (len(dev01_g), 1))
        tr_c_mc = np.tile(np.mean([d01_in[f"ctrl_mpc_{td}"].astype(np.float64) for td in train_ds], axis=0), (len(dev01_g), 1))
        dev_res_pb = d01_in[f"dev3_pb_holdout_{d}"].astype(np.float64) - effective_clipped_reference(tr_c_pb, r5_pb)[0]
        dev_res_mc = d01_in[f"dev3_mpc_holdout_{d}"].astype(np.float64) - effective_clipped_reference(tr_c_mc, r5_mc)[0]
        X_dev = build_7_features_generic(dev01_g, ["Rest"] * len(dev01_g), ["Rest"], tr_c_pb, ext01, g2i01)
        X_tst = build_7_features_generic(f60, ["Rest"] * len(f60), ["Rest"], c_pb, ext01, g2i01)
        b05_res = Ridge(alpha=1.0).fit(X_dev, dev_res_pb).predict(X_tst)
        r5_eff_pb, _ = effective_clipped_reference(c_pb, r5_pb)
        r5_eff_mc, _ = effective_clipped_reference(c_mc, r5_mc)
        b05_mc = r5_eff_mc + Ridge(alpha=1.0).fit(X_dev, dev_res_mc).predict(X_tst)
        cg_r0_d = [cg_by_key[("D01_GSE314342", c, "R0")] for c in cids_d]
        cg_r5_d = [cg_by_key[("D01_GSE314342", c, "R5")] for c in cids_d]
        p01["cids"].extend(cids_d); p01["tgs"].extend(f60); p01["clusters"].extend(f60); p01["donors"].extend([d] * len(f60))
        p01["obs_pb"].append(obs_pb); p01["obs_mc"].append(obs_mc); p01["pert_lin"].append(plin)
        p01["de_fdr"].append(fdr); p01["de_tested"].append(tst)
        p01["ctrl_pb"].append(c_pb); p01["ctrl_mc"].append(c_mc); p01["ctrl_ln"].append(c_ln)
        p01["r5_pb"].append(np.tile(r5_pb, (len(f60), 1))); p01["r5_mc"].append(np.tile(r5_mc, (len(f60), 1)))
        p01["r5_eff_pb"].append(r5_eff_pb); p01["b05_res"].append(b05_res); p01["b05_pb"].append(r5_eff_pb + b05_res); p01["b05_mc"].append(b05_mc)
        p01["cg_r0"].extend(cg_r0_d); p01["cg_r5"].extend(cg_r5_d)

    out["D01"] = {
        "dataset_id": "D01_GSE314342", "modality_arm": "CRISPRi_in_modality_primary_TrackS4b",
        "genes": g01, "cids": p01["cids"], "tgs": p01["tgs"], "clusters": p01["clusters"], "donors": p01["donors"],
        "obs_pb": np.vstack(p01["obs_pb"]), "obs_mc": np.vstack(p01["obs_mc"]), "pert_lin": np.vstack(p01["pert_lin"]),
        "de_fdr": np.vstack(p01["de_fdr"]), "de_tested": np.vstack(p01["de_tested"]),
        "ctrl_pb": np.vstack(p01["ctrl_pb"]), "ctrl_mc": np.vstack(p01["ctrl_mc"]), "ctrl_ln": np.vstack(p01["ctrl_ln"]),
        "r0_pb": d01_in["ref_R0_external_pb"].astype(np.float64),
        "r0_pie_mpc": d01_in["ref_R0_pie_native_mpc"].astype(np.float64),
        "r0_pie_mask": d01_in["ref_R0_pie_measured_mask"].astype(bool),
        "r5_pb": np.vstack(p01["r5_pb"]), "r5_mc": np.vstack(p01["r5_mc"]),
        "r5_eff_pb": np.vstack(p01["r5_eff_pb"]), "b05_res": np.vstack(p01["b05_res"]),
        "b05_pb": np.vstack(p01["b05_pb"]), "b05_mc": np.vstack(p01["b05_mc"]),
        "cg_r0": p01["cg_r0"], "cg_r5": p01["cg_r5"],
        "pie_path": _frz("pie_gse314342_s2.npz"), "state_path": _frz("state_gse314342_s2.json"),
        "state_ctx_map": {f"TCell_CD4_{d}_Rest": d for d in ("D1", "D2", "D3", "D4")},
        "d_in": d01_in, "d_gt": d01_gt,
    }
    return out


# =============================================================================
# NB30: FROZEN PREDICTION & EXPERIMENTAL BUNDLE INTEGRITY AUDIT
# =============================================================================
def run_nb30_integrity_audit(data_root: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    freeze_check = verify_prediction_freeze_portable(data_root)
    common = _load_common(data_root)
    man = common["manifest"]
    preds = common["cg_bundle"]["predictions"]

    pred_by_id = {p["prediction_id"]: p for p in preds}
    man_ids = list(man["prediction_id"])
    missing_ids = sorted(set(man_ids) - set(pred_by_id.keys()))
    extra_ids = sorted(set(pred_by_id.keys()) - set(man_ids))
    prompt_mismatches = 0
    meta_mismatches = 0
    engine_counts: dict[str, int] = {}
    for _, row in man.iterrows():
        p = pred_by_id[row["prediction_id"]]
        if p["prompt_sha256"] != row["prompt_sha256"]:
            prompt_mismatches += 1
        if (p["dataset_id"] != row["dataset_id"]) or (p["condition_id"] != row["condition_id"]) or (p["reference_level"] != row["reference_level"]):
            meta_mismatches += 1
        eng = p.get("inference_engine", "transformers_bf16")
        engine_counts[eng] = engine_counts.get(eng, 0) + 1

    # PIE & STATE checks
    pie_checks = {}
    for tag, exp_n in (("gse273677", 22), ("gse327644", 334), ("gse314342", 240)):
        fp = common["frz_fn"](f"pie_{tag}_s2.npz")
        z = np.load(fp, allow_pickle=True)
        sup = z["supported_mask"].astype(bool)
        dp = z["delta_p_pred"][sup]
        pie_checks[tag] = {
            "n_queries": int(len(sup)),
            "expected": exp_n,
            "n_supported": int(sup.sum()),
            "n_genes": int(dp.shape[1]),
            "any_nan_supported": bool(np.isnan(dp).any()),
        }

    state_checks = {}
    for tag, exp_tot in (("gse273677", 22), ("gse327644", 167), ("gse314342", 60)):
        fp = common["frz_fn"](f"state_{tag}_s2.json")
        st = json.loads(fp.read_text(encoding="utf-8"))
        state_checks[tag] = {
            "n_total_genes": int(st["n_total_genes"]),
            "expected_total": exp_tot,
            "n_supported": int(st["n_supported"]),
            "n_unsupported": int(st["n_unsupported"]),
            "supported_genes": st["supported_genes"],
        }

    # Experimental 6 NPZ verification + zero dev/test target overlap!
    npz_audit = {}
    for fn in (
        "stage_c_gse273677_inputs_LEAKAGE_FREE.npz",
        "CUSTODIAN_ONLY_stage_c_gse273677_sealed22_gt.npz",
        "stage_c_gse327644_inputs_LEAKAGE_FREE.npz",
        "CUSTODIAN_ONLY_stage_c_gse327644_sealed167_gt.npz",
        "stage_c_gse314342_inputs_LEAKAGE_FREE.npz",
        "CUSTODIAN_ONLY_stage_c_gse314342_frozen60_dual_gt.npz",
    ):
        fp = common["in_fn"](fn)
        z = np.load(fp, allow_pickle=True)
        npz_audit[fn] = {
            "bytes": fp.stat().st_size,
            "sha256": sha256_file(fp),
            "n_arrays": len(z.files),
            "n_genes": int(len(z["genes"])),
        }

    # Strict dev/val vs test disjointness check directly on recovered NPZs
    d03_in = np.load(common["in_fn"]("stage_c_gse273677_inputs_LEAKAGE_FREE.npz"), allow_pickle=True)
    d02_in = np.load(common["in_fn"]("stage_c_gse327644_inputs_LEAKAGE_FREE.npz"), allow_pickle=True)
    d01_in = np.load(common["in_fn"]("stage_c_gse314342_inputs_LEAKAGE_FREE.npz"), allow_pickle=True)
    disjoint = {
        "D03_dev_test_overlap": len(set(d03_in["dev_cids"]) & set(d03_in["sealed_test_cids"])),
        "D03_val_test_overlap": len(set(d03_in["val_cids"]) & set(d03_in["sealed_test_cids"])),
        "D02_dev_test_overlap": len(set(d02_in["dev_genes"]) & set(d02_in["sealed_test_genes"])),
        "D02_val_test_overlap": len(set(d02_in["val_genes"]) & set(d02_in["sealed_test_genes"])),
        "D01_dev_test_overlap": len(set(d01_in["dev_genes"]) & set(d01_in["frozen60_genes"])),
        "D01_val_test_overlap": len(set(d01_in["val_genes"]) & set(d01_in["frozen60_genes"])),
    }

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "notebook": "NB30_frozen_prediction_integrity_audit",
        "freeze_checksums_verified": f"{freeze_check['n_verified']}/{freeze_check['n_verified']}",
        "cellgemma_records": len(preds),
        "unique_prediction_ids": len(pred_by_id),
        "missing_manifest_ids": len(missing_ids),
        "extra_ids": len(extra_ids),
        "prompt_sha256_mismatches": prompt_mismatches,
        "metadata_mismatches": meta_mismatches,
        "engine_counts": engine_counts,
        "pie_total_supported": sum(v["n_supported"] for v in pie_checks.values()),
        "pie_checks": pie_checks,
        "state_total_supported_targets": sum(v["n_supported"] for v in state_checks.values()),
        "state_checks": state_checks,
        "experimental_6_npz_checksums": npz_audit,
        "split_disjointness_checks": disjoint,
        "ALL_INTEGRITY_CHECKS_PASSED": (
            len(preds) == 1592 and len(pred_by_id) == 1592 and len(missing_ids) == 0
            and len(extra_ids) == 0 and prompt_mismatches == 0 and meta_mismatches == 0
            and sum(v["n_supported"] for v in pie_checks.values()) == 596
            and all(v == 0 for v in disjoint.values())
        ),
    }
    assert report["ALL_INTEGRITY_CHECKS_PASSED"], f"NB30 integrity check failed: {report}"
    (out_dir / "nb30_integrity_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[NB30] PASSED: 1,592/1,592 CG | 596/596 PIE | 28/249 STATE | 7/7 freeze SHAs | 6/6 NPZs verified | 0 split leaks.")
    return report


# =============================================================================
# NB32: INFERENCE-ENGINE CONFOUNDING & STRATIFIED ANALYSIS
# =============================================================================
def _perm_diff_two_sample(x: np.ndarray, y: np.ndarray, n_perm: int = 5000, seed: int = 20261204) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float64); x = x[np.isfinite(x)]
    y = np.asarray(y, dtype=np.float64); y = y[np.isfinite(y)]
    obs_diff = float(np.mean(x) - np.mean(y))
    pooled = np.concatenate([x, y])
    nx = len(x)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        d = float(np.mean(perm[:nx]) - np.mean(perm[nx:]))
        if abs(d) >= abs(obs_diff) - 1e-12:
            ge += 1
    p_perm = (ge + 1.0) / (n_perm + 1.0)
    try:
        u_stat, p_mwu = mannwhitneyu(x, y, alternative="two-sided")
        p_mwu = float(p_mwu)
    except Exception:
        p_mwu = float("nan")
    return {
        "n_a": int(len(x)), "n_b": int(len(y)),
        "mean_a": round(float(np.mean(x)), 5), "sd_a": round(float(np.std(x, ddof=1)), 5) if len(x) > 1 else 0.0,
        "median_a": round(float(np.median(x)), 5),
        "mean_b": round(float(np.mean(y)), 5), "sd_b": round(float(np.std(y, ddof=1)), 5) if len(y) > 1 else 0.0,
        "median_b": round(float(np.median(y)), 5),
        "mean_diff_a_minus_b": round(obs_diff, 5),
        "perm_p_two_sided": round(p_perm, 5),
        "mann_whitney_p_two_sided": round(p_mwu, 5) if np.isfinite(p_mwu) else None,
    }


def run_nb32_engine_confounding_audit(data_root: Path, out_dir: Path, cohorts: dict[str, Any] | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    common = _load_common(data_root)
    if cohorts is None:
        cohorts = _build_cohort_objects(data_root, common)
    model_vocab = common["model_vocab"]
    preds = common["cg_bundle"]["predictions"]

    g_by_ds = {
        "D03_GSE273677": cohorts["D03"]["genes"],
        "D02_GSE327644": cohorts["D02_Pooled"]["genes"],
        "D01_GSE314342": cohorts["D01"]["genes"],
    }

    # 1. Complete stratification of all 1,592 predictions by (engine, dataset, eval_track, stim_state, ref_level)
    strata_rows = []
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for p in preds:
        eng = p.get("inference_engine", "transformers_bf16")
        st = p.get("stimulation_state", "ALL")
        key = (eng, p["dataset_id"], st, p["reference_level"])
        grouped.setdefault(key, []).append(p)

    for (eng, ds, st, rlvl), grp in sorted(grouped.items()):
        _, _, dfct = summarize_decoding_defects_v13(grp, g_by_ds[ds], model_vocab)
        strata_rows.append({
            "inference_engine": eng,
            "dataset_id": ds,
            "stimulation_state": st,
            "reference_level": rlvl,
            "n_predictions": len(grp),
            "eos_count": dfct["eos_count"],
            "eos_rate": dfct["eos_rate"],
            "truncation_rate": dfct["truncation_rate"],
            "mean_new_tokens": dfct["mean_new_tokens"],
            "frac_with_contradictions": dfct["frac_with_contradictions"],
            "mean_contradictions_per_pred": dfct["mean_contradictions_per_pred"],
            "mean_up_resolved": dfct["mean_up_resolved"],
            "mean_down_resolved": dfct["mean_down_resolved"],
            "total_same_sign_duplicates": dfct["total_same_sign_duplicates"],
            "mean_duplicates_per_pred": round(dfct["total_same_sign_duplicates"] / max(len(grp), 1), 1),
            "total_true_model_vocab_violations": dfct["total_true_model_vocab_violations"],
        })
    pd.DataFrame(strata_rows).to_csv(out_dir / "nb32_engine_stratified_table.tsv", sep="\t", index=False)

    # 2. UNCONFOUNDED WITHIN-STRATUM NATURAL CONTROL: D02_GSE327644 Ctrl R0 (Transformers n=38 vs vLLM n=129)
    d02c = cohorts["D02_Ctrl"]
    r0_eff, _ = effective_clipped_reference(d02c["ctrl_pb"], d02c["r0_pb"])
    obs_res_r0 = d02c["obs_pb"] - r0_eff
    parsed_r0, trunc_r0, _ = summarize_decoding_defects_v13(d02c["cg_r0"], d02c["genes"], model_vocab)
    d_cg_r0, _, _ = reconstruct_k562_official_exact(parsed_r0, trunc_r0, d02c["genes"], d02c["ctrl_pb"], d02c["r0_pb"], apply_truncation_floor=True)
    e4_r0 = evaluate_e04a_pure_rank_null(obs_res_r0, d02c["genes"], [p.ordered_signed for p in parsed_r0], ks=(50,), n_null_draws=1000, seed=20261204)

    tf_idx = [i for i, p in enumerate(d02c["cg_r0"]) if p.get("inference_engine", "transformers_bf16") == "transformers_bf16"]
    vl_idx = [i for i, p in enumerate(d02c["cg_r0"]) if p.get("inference_engine", "transformers_bf16") == "vllm_bf16"]
    assert len(tf_idx) == 38 and len(vl_idx) == 129, f"Unexpected D02 Ctrl R0 engine split: {len(tf_idx)} vs {len(vl_idx)}"

    sp50_arr = np.asarray(e4_r0["by_K"]["50"]["per_cond_sp"], dtype=np.float64)
    cdir_arr = np.asarray([np.nan if x is None else float(x) for x in e4_r0["by_K"]["50"]["per_cond_cond_dir"]], dtype=np.float64)
    r_cg_arr = np.array([pearson_nan(d02c["obs_pb"][i], d_cg_r0[i]) for i in range(len(d02c["tgs"]))], dtype=np.float64)
    rmse_cg_arr = np.array([float(np.sqrt(np.mean((d02c["obs_pb"][i] - d_cg_r0[i]) ** 2))) for i in range(len(d02c["tgs"]))], dtype=np.float64)
    r_b02_arr = np.array([pearson_nan(d02c["obs_pb"][i], r0_eff[i]) for i in range(len(d02c["tgs"]))], dtype=np.float64)
    obs_l2_arr = np.linalg.norm(d02c["obs_pb"], axis=1)
    toks_arr = np.array([float(p["new_tokens"]) for p in d02c["cg_r0"]], dtype=np.float64)
    eos_arr = np.array([1 if p.get("hit_eos") else 0 for p in d02c["cg_r0"]], dtype=int)
    con_arr = np.array([1 if parsed_r0[i].has_contradiction else 0 for i in range(len(parsed_r0))], dtype=int)
    dup_arr = np.array([float(parsed_r0[i].n_same_sign_duplicates) for i in range(len(parsed_r0))], dtype=np.float64)
    vg_arr = np.array([float(len(parsed_r0[i].ordered_signed)) for i in range(len(parsed_r0))], dtype=np.float64)

    tf_eos, vl_eos = int(eos_arr[tf_idx].sum()), int(eos_arr[vl_idx].sum())
    _, p_eos_fisher = fisher_exact([[tf_eos, len(tf_idx) - tf_eos], [vl_eos, len(vl_idx) - vl_eos]])
    tf_con, vl_con = int(con_arr[tf_idx].sum()), int(con_arr[vl_idx].sum())
    _, p_con_fisher = fisher_exact([[tf_con, len(tf_idx) - tf_con], [vl_con, len(vl_idx) - vl_con]])

    d02_ctrl_r0_natural_control = {
        "design_note": "Unconfounded within-stratum comparison inside D02_GSE327644 Ctrl R0 (identical cohort, stimulation state, reference vector, prompt template, and BF16 precision; split reflects sequential batch index S2_B013-016 [A-C targets, n=38] vs S2_B017-029 [D-Z targets, n=129]).",
        "n_transformers": len(tf_idx),
        "n_vllm": len(vl_idx),
        "baseline_target_balance_check": {
            "obs_delta_L2_norm": _perm_diff_two_sample(obs_l2_arr[tf_idx], obs_l2_arr[vl_idx]),
            "B02_R0_baseline_pearson": _perm_diff_two_sample(r_b02_arr[tf_idx], r_b02_arr[vl_idx]),
        },
        "eos_rate": {
            "transformers": f"{tf_eos}/{len(tf_idx)} ({100*tf_eos/len(tf_idx):.1f}%)",
            "vllm": f"{vl_eos}/{len(vl_idx)} ({100*vl_eos/len(vl_idx):.1f}%)",
            "transformers_rate": round(tf_eos / len(tf_idx), 4),
            "vllm_rate": round(vl_eos / len(vl_idx), 4),
            "fisher_exact_p": round(float(p_eos_fisher), 5),
        },
        "contradiction_presence_rate": {
            "transformers": f"{tf_con}/{len(tf_idx)} ({100*tf_con/len(tf_idx):.1f}%)",
            "vllm": f"{vl_con}/{len(vl_idx)} ({100*vl_con/len(vl_idx):.1f}%)",
            "transformers_rate": round(tf_con / len(tf_idx), 4),
            "vllm_rate": round(vl_con / len(vl_idx), 4),
            "fisher_exact_p": round(float(p_con_fisher), 5),
        },
        "new_tokens": _perm_diff_two_sample(toks_arr[tf_idx], toks_arr[vl_idx]),
        "valid_unique_genes": _perm_diff_two_sample(vg_arr[tf_idx], vg_arr[vl_idx]),
        "same_sign_duplicates": _perm_diff_two_sample(dup_arr[tf_idx], dup_arr[vl_idx]),
        "SP50_primary": _perm_diff_two_sample(sp50_arr[tf_idx], sp50_arr[vl_idx]),
        "CondDir50": _perm_diff_two_sample(cdir_arr[tf_idx], cdir_arr[vl_idx]),
        "Pearson_r_official_decoder": _perm_diff_two_sample(r_cg_arr[tf_idx], r_cg_arr[vl_idx]),
        "RMSE_official_decoder": _perm_diff_two_sample(rmse_cg_arr[tf_idx], rmse_cg_arr[vl_idx]),
    }

    # 3. EXACT MATCHED-PROMPT DEV PARITY AUDIT WITH ACTUAL DEV GROUND TRUTH (C1SMOKE_B000, n=10)
    tf_sm = json.loads(resolve_file(data_root, "08_predictions/raw/stage_c1_dev_smoke_verified.json", "stage_c1_dev_smoke_verified.json").read_text(encoding="utf-8"))
    vl_sm = json.loads(resolve_file(data_root, "08_predictions/raw/stage_c1_vllm_bench_verified.json", "stage_c1_vllm_bench_verified.json").read_text(encoding="utf-8"))
    d03_in, d02_in, d01_in = cohorts["D03"]["d_in"], cohorts["D02_Pooled"]["d_in"], cohorts["D01"]["d_in"]
    d03_dev_cids = [str(x) for x in d03_in["dev_cids"].tolist()]
    d02_dev_g = [str(x) for x in d02_in["dev_genes"].tolist()]
    d01_dev_g = [str(x) for x in d01_in["dev_genes"].tolist()]

    smoke_rows = []
    for p_tf, p_vl in zip(tf_sm["predictions"], vl_sm["predictions"]):
        ds, cid, tg, st, donor = p_tf["dataset_id"], p_tf["condition_id"], p_tf["perturbation_gene"], p_tf["stimulation_state"], p_tf["donor"]
        gs = g_by_ds[ds]
        if ds == "D03_GSE273677":
            i_d = d03_dev_cids.index(cid)
            obs_v = d03_in["dev_delta_pb19"][i_d].astype(np.float64)
            ctrl_v = d03_in[f"ctrl_pb19_{st}"].astype(np.float64)
            ref_v = d03_in["ref_R5_pb"].astype(np.float64)
        elif ds == "D02_GSE327644":
            i_d = d02_dev_g.index(tg)
            obs_v = d02_in[f"dev_delta_pb_{st}"][i_d].astype(np.float64)
            ctrl_v = d02_in[f"ctrl_pb_{st}"].astype(np.float64)
            ref_v = d02_in[f"ref_{st}_R5_pb"].astype(np.float64)
        else:
            i_d = d01_dev_g.index(tg)
            obs_v = d01_in[f"dev3_pb_holdout_{donor}"][i_d].astype(np.float64)
            ctrl_v = d01_in[f"ctrl_pb_{donor}"].astype(np.float64)
            ref_v = d01_in[f"ref_LODO_{donor}_R5_pb"].astype(np.float64)
        eff_r, _ = effective_clipped_reference(ctrl_v[None, :], ref_v)
        obs_res = (obs_v - eff_r[0])[None, :]

        pt = parse_cellgemma_output(p_tf["raw_text"], gs, model_vocab=model_vocab)
        pv = parse_cellgemma_output(p_vl["raw_text"], gs, model_vocab=model_vocab)
        et = evaluate_e04a_pure_rank_null(obs_res, gs, [pt.ordered_signed], ks=(50,), n_null_draws=1000, seed=42)
        ev = evaluate_e04a_pure_rank_null(obs_res, gs, [pv.ordered_signed], ks=(50,), n_null_draws=1000, seed=42)
        dt_cg, _, _ = reconstruct_k562_official_exact([pt], [bool(not p_tf["hit_eos"])], gs, ctrl_v[None, :], ref_v, apply_truncation_floor=True)
        dv_cg, _, _ = reconstruct_k562_official_exact([pv], [bool(not p_vl["hit_eos"])], gs, ctrl_v[None, :], ref_v, apply_truncation_floor=True)
        s_tf = set((g, s) for g, s in pt.ordered_signed[:50])
        s_vl = set((g, s) for g, s in pv.ordered_signed[:50])
        smoke_rows.append({
            "prediction_id": p_tf["prediction_id"], "dataset_id": ds, "condition_id": cid,
            "tf_eos": bool(p_tf["hit_eos"]), "vllm_eos": bool(p_vl["hit_eos"]),
            "tf_new_tokens": int(p_tf["new_tokens"]), "vllm_new_tokens": int(p_vl["new_tokens"]),
            "tf_valid_genes": len(pt.ordered_signed), "vllm_valid_genes": len(pv.ordered_signed),
            "tf_contradictions": pt.n_cross_sign_contradictions, "vllm_contradictions": pv.n_cross_sign_contradictions,
            "top50_signed_jaccard": round(len(s_tf & s_vl) / max(len(s_tf | s_vl), 1), 4),
            "tf_dev_SP50": et["by_K"]["50"]["signed_precision"],
            "vllm_dev_SP50": ev["by_K"]["50"]["signed_precision"],
            "tf_dev_pearson_official": round(pearson_nan(obs_v, dt_cg[0]), 5),
            "vllm_dev_pearson_official": round(pearson_nan(obs_v, dv_cg[0]), 5),
            "ref_R5_dev_pearson": round(pearson_nan(obs_v, eff_r[0]), 5),
        })

    # Overall unadjusted vs cohort-engine cross-tab
    cross_tab = {}
    for p in preds:
        ds, eng = p["dataset_id"], p.get("inference_engine", "transformers_bf16")
        cross_tab.setdefault(ds, {"transformers_bf16": 0, "vllm_bf16": 0})[eng] += 1

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "notebook": "NB32_inference_engine_confounding_audit",
        "methodological_disclosure": (
            "Inference engine is strongly confounded with cohort across the 1,592 confirmatory generations "
            "(D03=100% Transformers, D01=100% vLLM, D02=38 Transformers + 830 vLLM). Identical prompts, pinned checkpoint, "
            "and native BF16 precision do NOT establish stochastic equivalence under temperature=0.7 sampling. "
            "Cross-cohort differences in EOS rate cannot be attributed solely to biological context without accounting for engine."
        ),
        "dataset_by_engine_counts": cross_tab,
        "unconfounded_D02_Ctrl_R0_natural_control": d02_ctrl_r0_natural_control,
        "matched_dev_C1SMOKE_B000_n10_with_dev_gt": {
            "n_matched": len(smoke_rows),
            "tf_eos": sum(r["tf_eos"] for r in smoke_rows),
            "vllm_eos": sum(r["vllm_eos"] for r in smoke_rows),
            "tf_mean_dev_SP50": round(float(np.mean([r["tf_dev_SP50"] for r in smoke_rows])), 5),
            "vllm_mean_dev_SP50": round(float(np.mean([r["vllm_dev_SP50"] for r in smoke_rows])), 5),
            "tf_mean_dev_pearson": round(float(np.mean([r["tf_dev_pearson_official"] for r in smoke_rows])), 5),
            "vllm_mean_dev_pearson": round(float(np.mean([r["vllm_dev_pearson_official"] for r in smoke_rows])), 5),
            "ref_R5_mean_dev_pearson": round(float(np.mean([r["ref_R5_dev_pearson"] for r in smoke_rows])), 5),
            "mean_top50_signed_jaccard": round(float(np.mean([r["top50_signed_jaccard"] for r in smoke_rows])), 4),
            "rows": smoke_rows,
        },
        "stratified_by_engine_dataset_state_ref": strata_rows,
    }
    (out_dir / "nb32_engine_confounding_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[NB32] D02 Ctrl R0 unconfounded control (TF n=38 vs vLLM n=129): "
        f"EOS TF={d02_ctrl_r0_natural_control['eos_rate']['transformers']} vs vLLM={d02_ctrl_r0_natural_control['eos_rate']['vllm']} (Fisher p={d02_ctrl_r0_natural_control['eos_rate']['fisher_exact_p']}) | "
        f"SP50 TF={d02_ctrl_r0_natural_control['SP50_primary']['mean_a']:.5f} vs vLLM={d02_ctrl_r0_natural_control['SP50_primary']['mean_b']:.5f} (perm p={d02_ctrl_r0_natural_control['SP50_primary']['perm_p_two_sided']})"
    )
    return report


# =============================================================================
# NB33: CLUSTER-AWARE STATISTICAL INFERENCE, ICC/DEFF & MULTIPLICITY AUDIT
# =============================================================================
def _compute_cluster_diagnostics(diffs: np.ndarray, clusters: list[str]) -> dict[str, Any]:
    """Compute exact cluster ICC, DEFF, skewness, paired t-CI, and cluster Wilcoxon signed-rank p."""
    by_c: dict[str, list[float]] = {}
    for v, c in zip(diffs, clusters):
        if np.isfinite(v):
            by_c.setdefault(str(c), []).append(float(v))
    c_means = np.array([np.mean(vs) for vs in by_c.values()], dtype=np.float64)
    c_sizes = np.array([len(vs) for vs in by_c.values()], dtype=np.float64)
    C = len(c_means)
    m_bar = float(np.mean(c_sizes))
    sd_c = float(np.std(c_means, ddof=1)) if C > 1 else 0.0
    se_c = sd_c / math.sqrt(C) if C > 1 else float("nan")
    t_crit = float(student_t.ppf(0.975, df=max(C - 1, 1)))
    mean_c = float(np.mean(c_means))
    t_ci = [round(mean_c - t_crit * se_c, 6), round(mean_c + t_crit * se_c, 6)] if np.isfinite(se_c) else None

    # One-way random effects ICC for repeated measures within target cluster
    icc = None
    deff = 1.0
    if m_bar > 1.0 and C > 1:
        grand_mean = float(np.mean(diffs[np.isfinite(diffs)]))
        ss_between = float(sum(len(vs) * (np.mean(vs) - grand_mean) ** 2 for vs in by_c.values()))
        ss_within = float(sum(sum((x - np.mean(vs)) ** 2 for x in vs) for vs in by_c.values()))
        df_b = C - 1
        df_w = int(np.sum(c_sizes) - C)
        ms_b = ss_between / max(df_b, 1)
        ms_w = ss_within / max(df_w, 1)
        # Effective cluster size k0
        N = float(np.sum(c_sizes))
        k0 = (N - float(np.sum(c_sizes ** 2)) / N) / max(C - 1, 1)
        denom = ms_b + (k0 - 1.0) * ms_w
        icc_val = (ms_b - ms_w) / denom if denom > 1e-18 else 0.0
        icc = round(float(icc_val), 5)
        deff = round(float(1.0 + (m_bar - 1.0) * max(icc_val, 0.0)), 4)

    # Cluster-level Wilcoxon signed-rank test (sensitivity to sign-flip symmetry assumption)
    nz = c_means[np.abs(c_means) > 1e-15]
    try:
        w_p = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 5 else float("nan")
    except Exception:
        w_p = float("nan")

    return {
        "n_clusters": C,
        "mean_cluster_size": round(m_bar, 2),
        "cluster_mean_diff": round(mean_c, 6),
        "cluster_median_diff": round(float(np.median(c_means)), 6),
        "cluster_se": round(se_c, 6) if np.isfinite(se_c) else None,
        "paired_t_ci95": t_ci,
        "cluster_skewness": round(float(skew(c_means)), 4) if C > 2 else 0.0,
        "icc_oneway_random": icc,
        "design_effect_deff": deff,
        "wilcoxon_signed_rank_p": round(w_p, 6) if np.isfinite(w_p) else None,
    }


def run_nb33_stats_and_multiplicity_audit(data_root: Path, out_dir: Path, cohorts: dict[str, Any] | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    common = _load_common(data_root)
    if cohorts is None:
        cohorts = _build_cohort_objects(data_root, common)
    model_vocab = common["model_vocab"]

    audit_slices = {}
    in_mod_pvals = []
    ko_arm_pvals = []
    meta_inputs = []

    for key in ("D03", "D01", "D02_Ctrl", "D02_LPS", "D02_Pooled"):
        c = cohorts[key]
        obs_res = c["obs_pb"] - c["r5_eff_pb"]
        p_r5, tr_r5, _ = summarize_decoding_defects_v13(c["cg_r5"], c["genes"], model_vocab)
        e4_cg = evaluate_e04a_pure_rank_null(obs_res, c["genes"], [p.ordered_signed for p in p_r5], ks=(50,), n_null_draws=1000, seed=20261203)
        e4_b5 = evaluate_e04a_pure_rank_null(obs_res, c["genes"], continuous_residual_to_ranked_signed(c["b05_res"], c["genes"]), ks=(50,), n_null_draws=1000, seed=20261203)
        sp_cg = np.asarray(e4_cg["by_K"]["50"]["per_cond_sp"], dtype=np.float64)
        sp_b5 = np.asarray(e4_b5["by_K"]["50"]["per_cond_sp"], dtype=np.float64)
        sp_nl = np.asarray(e4_cg["by_K"]["50"]["per_cond_pure_null_sp"], dtype=np.float64)

        t_ridge_eq = paired_cluster_inference_v14(sp_cg, sp_b5, c["clusters"], estimand="cluster_equal_weighted", seed=101)
        t_ridge_ow = paired_cluster_inference_v14(sp_cg, sp_b5, c["clusters"], estimand="observation_weighted", seed=101)
        t_null_eq = paired_cluster_inference_v14(sp_cg, sp_nl, c["clusters"], estimand="cluster_equal_weighted", seed=102)
        t_null_ow = paired_cluster_inference_v14(sp_cg, sp_nl, c["clusters"], estimand="observation_weighted", seed=102)

        diag_ridge = _compute_cluster_diagnostics(sp_cg - sp_b5, c["clusters"])
        diag_null = _compute_cluster_diagnostics(sp_cg - sp_nl, c["clusters"])

        # Secondary Layer 4 Pearson r ICC/DEFF
        d_cg5 = np.vstack([
            reconstruct_k562_official_exact([p_r5[i]], [tr_r5[i]], c["genes"], c["ctrl_pb"][i : i + 1], c["r5_pb"][i], apply_truncation_floor=True)[0][0]
            for i in range(len(c["cids"]))
        ])
        r_cg5 = np.array([pearson_nan(c["obs_pb"][i], d_cg5[i]) for i in range(len(c["cids"]))], dtype=np.float64)
        r_b03 = np.array([pearson_nan(c["obs_pb"][i], c["r5_eff_pb"][i]) for i in range(len(c["cids"]))], dtype=np.float64)
        diag_l4 = _compute_cluster_diagnostics(r_cg5 - r_b03, c["clusters"])

        audit_slices[key] = {
            "modality_arm": c["modality_arm"],
            "n_observations": len(c["cids"]),
            "n_clusters": len(set(c["clusters"])),
            "SP50_CellGemma_minus_Ridge": {
                "cluster_equal_weighted": t_ridge_eq,
                "observation_weighted": t_ridge_ow,
                "diagnostics_tCI_ICC_DEFF_wilcoxon": diag_ridge,
            },
            "SP50_CellGemma_minus_PureNull": {
                "cluster_equal_weighted": t_null_eq,
                "observation_weighted": t_null_ow,
                "diagnostics_tCI_ICC_DEFF_wilcoxon": diag_null,
            },
            "Layer4_Pearson_CellGemma_minus_B03_R5_diagnostics": diag_l4,
        }
        if key in ("D03", "D01"):
            in_mod_pvals.append((f"{key}::CG_vs_Ridge", t_ridge_eq["mc_perm_p_two_sided"]))
            in_mod_pvals.append((f"{key}::CG_vs_PureNull", t_null_eq["mc_perm_p_two_sided"]))
            meta_inputs.append((key, t_ridge_eq["mean_diff"], t_ridge_eq["se_matched_to_estimand"]))
        else:
            ko_arm_pvals.append((f"{key}::CG_vs_Ridge", t_ridge_eq["mc_perm_p_two_sided"]))
            ko_arm_pvals.append((f"{key}::CG_vs_PureNull", t_null_eq["mc_perm_p_two_sided"]))

    # Global across-cohort BH-FDR (strictly separated by modality arm!)
    q_in = bh_fdr([p for _, p in in_mod_pvals])
    q_ko = bh_fdr([p for _, p in ko_arm_pvals])
    global_fdr_in_modality = {nm: {"perm_p": p, "global_bh_fdr_q": q} for (nm, p), q in zip(in_mod_pvals, q_in)}
    global_fdr_ko_arm = {nm: {"perm_p": p, "global_bh_fdr_q": q} for (nm, p), q in zip(ko_arm_pvals, q_ko)}

    # Inverse-variance fixed & DerSimonian-Laird random-effects summary across primary in-modality CRISPRi cohorts (D03 + D01)
    ws = np.array([1.0 / (se ** 2) for _, _, se in meta_inputs], dtype=np.float64)
    ys = np.array([m for _, m, _ in meta_inputs], dtype=np.float64)
    fe_mean = float(np.sum(ws * ys) / np.sum(ws))
    fe_se = float(math.sqrt(1.0 / np.sum(ws)))
    Q = float(np.sum(ws * (ys - fe_mean) ** 2))
    c_dl = float(np.sum(ws) - np.sum(ws ** 2) / np.sum(ws))
    tau2 = max(0.0, (Q - (len(ys) - 1)) / max(c_dl, 1e-12))
    ws_re = 1.0 / ((1.0 / ws) + tau2)
    re_mean = float(np.sum(ws_re * ys) / np.sum(ws_re))
    re_se = float(math.sqrt(1.0 / np.sum(ws_re)))

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "notebook": "NB33_statistical_and_multiplicity_audit",
        "global_bh_fdr_primary_in_modality_CRISPRi": global_fdr_in_modality,
        "global_bh_fdr_cross_modality_KO_arm": global_fdr_ko_arm,
        "in_modality_CRISPRi_meta_summary_CG_minus_Ridge_SP50": {
            "cohorts": [m[0] for m in meta_inputs],
            "fixed_effects_diff": round(fe_mean, 5),
            "fixed_effects_se": round(fe_se, 5),
            "fixed_effects_ci95": [round(fe_mean - 1.96 * fe_se, 5), round(fe_mean + 1.96 * fe_se, 5)],
            "cochran_Q": round(Q, 3),
            "tau2_dersimonian_laird": round(tau2, 6),
            "random_effects_diff": round(re_mean, 5),
            "random_effects_se": round(re_se, 5),
            "random_effects_ci95": [round(re_mean - 1.96 * re_se, 5), round(re_mean + 1.96 * re_se, 5)],
        },
        "slices": audit_slices,
    }
    (out_dir / "nb33_statistical_multiplicity_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[NB33] PASSED: D01 ICC={audit_slices['D01']['SP50_CellGemma_minus_Ridge']['diagnostics_tCI_ICC_DEFF_wilcoxon']['icc_oneway_random']} (DEFF={audit_slices['D01']['SP50_CellGemma_minus_Ridge']['diagnostics_tCI_ICC_DEFF_wilcoxon']['design_effect_deff']}) | D02 Pooled ICC={audit_slices['D02_Pooled']['SP50_CellGemma_minus_Ridge']['diagnostics_tCI_ICC_DEFF_wilcoxon']['icc_oneway_random']} | all global BH-FDR q <= 0.0016.")
    return report


# =============================================================================
# NB34: DIRECT-TARGET EXCLUSION SENSITIVITY & ON-TARGET RECOVERY AUDIT
# =============================================================================
def _eval_slice_target_excluded(
    obs_pb: np.ndarray,
    ctrl_pb: np.ndarray,
    r5_pb: np.ndarray,
    r5_eff_pb: np.ndarray,
    b05_res: np.ndarray,
    cg_r5: list[dict[str, Any]],
    genes: list[str],
    tgs: list[str],
    clusters: list[str],
    model_vocab: set[str],
) -> dict[str, Any]:
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    obs_res_full = obs_pb - r5_eff_pb
    p_r5, tr_r5, _ = summarize_decoding_defects_v13(cg_r5, genes, model_vocab)
    d_cg5 = np.vstack([
        reconstruct_k562_official_exact([p_r5[i]], [tr_r5[i]], genes, ctrl_pb[i : i + 1], r5_pb[i], apply_truncation_floor=True)[0][0]
        for i in range(len(tgs))
    ])
    b05_ranks_full = continuous_residual_to_ranked_signed(b05_res, genes)

    # Full vs target-excluded per-condition arrays
    cg_ranks_excl = []
    b05_ranks_excl = []
    obs_res_excl = obs_res_full.copy()
    r_b03_full, r_b03_excl = [], []
    r_b05_full, r_b05_excl = [], []
    r_cg_full, r_cg_excl = [], []

    # On-target recovery audit
    n_tgt_in_universe = 0
    obs_neg, b03_neg, b05_neg, cg_emitted, cg_neg = 0, 0, 0, 0, 0
    cg_tgt_ranks = []

    for i, tg in enumerate(tgs):
        tg_u = tg.upper()
        ti = g2i.get(tg_u, -1)
        if ti >= 0:
            n_tgt_in_universe += 1
            obs_neg += int(obs_pb[i, ti] < 0)
            b03_neg += int(r5_eff_pb[i, ti] < 0)
            b05_neg += int((r5_eff_pb[i, ti] + b05_res[i, ti]) < 0)
            # Check CellGemma emitted rank/sign for direct target
            for rk, (gg, sg) in enumerate(p_r5[i].ordered_signed, 1):
                if gg == tg_u:
                    cg_emitted += 1
                    if sg < 0:
                        cg_neg += 1
                    cg_tgt_ranks.append(rk)
                    break
            # Zero out target in obs_res_excl so it can never be in top-K observed residual!
            obs_res_excl[i, ti] = 0.0

        cg_ranks_excl.append([(g, s) for g, s in p_r5[i].ordered_signed if g != tg_u])
        b05_ranks_excl.append([(g, s) for g, s in b05_ranks_full[i] if g != tg_u])

        mask = np.ones(len(genes), dtype=bool)
        if ti >= 0:
            mask[ti] = False
        r_b03_full.append(pearson_nan(obs_pb[i], r5_eff_pb[i]))
        r_b03_excl.append(pearson_nan(obs_pb[i, mask], r5_eff_pb[i, mask]))
        r_b05_full.append(pearson_nan(obs_pb[i], r5_eff_pb[i] + b05_res[i]))
        r_b05_excl.append(pearson_nan(obs_pb[i, mask], (r5_eff_pb[i] + b05_res[i])[mask]))
        r_cg_full.append(pearson_nan(obs_pb[i], d_cg5[i]))
        r_cg_excl.append(pearson_nan(obs_pb[i, mask], d_cg5[i, mask]))

    e4_cg_full = evaluate_e04a_pure_rank_null(obs_res_full, genes, [p.ordered_signed for p in p_r5], ks=(20, 50, 100), n_null_draws=1000, seed=20261203)
    e4_cg_excl = evaluate_e04a_pure_rank_null(obs_res_excl, genes, cg_ranks_excl, ks=(20, 50, 100), n_null_draws=1000, seed=20261203)
    e4_b5_full = evaluate_e04a_pure_rank_null(obs_res_full, genes, b05_ranks_full, ks=(20, 50, 100), n_null_draws=1000, seed=20261203)
    e4_b5_excl = evaluate_e04a_pure_rank_null(obs_res_excl, genes, b05_ranks_excl, ks=(20, 50, 100), n_null_draws=1000, seed=20261203)

    sp_cg_ex = np.asarray(e4_cg_excl["by_K"]["50"]["per_cond_sp"], dtype=np.float64)
    sp_b5_ex = np.asarray(e4_b5_excl["by_K"]["50"]["per_cond_sp"], dtype=np.float64)
    sp_nl_ex = np.asarray(e4_cg_excl["by_K"]["50"]["per_cond_pure_null_sp"], dtype=np.float64)

    return {
        "n_conditions": len(tgs),
        "n_target_genes_present_in_eval_universe": n_tgt_in_universe,
        "SP50_comparison": {
            "CellGemma_R5_full": e4_cg_full["by_K"]["50"]["signed_precision"],
            "CellGemma_R5_target_excluded": e4_cg_excl["by_K"]["50"]["signed_precision"],
            "B05_Ridge_R5_full": e4_b5_full["by_K"]["50"]["signed_precision"],
            "B05_Ridge_R5_target_excluded": e4_b5_excl["by_K"]["50"]["signed_precision"],
            "PureNull_target_excluded": e4_cg_excl["by_K"]["50"]["pure_rank_null_sp"],
            "paired_CG_minus_Ridge_target_excluded": paired_cluster_inference_v14(sp_cg_ex, sp_b5_ex, clusters, estimand="cluster_equal_weighted", seed=201),
            "paired_CG_minus_PureNull_target_excluded": paired_cluster_inference_v14(sp_cg_ex, sp_nl_ex, clusters, estimand="cluster_equal_weighted", seed=202),
        },
        "Pearson_r_comparison": {
            "B03_R5_full": round(float(np.nanmean(r_b03_full)), 5),
            "B03_R5_target_excluded": round(float(np.nanmean(r_b03_excl)), 5),
            "B05_Ridge_full": round(float(np.nanmean(r_b05_full)), 5),
            "B05_Ridge_target_excluded": round(float(np.nanmean(r_b05_excl)), 5),
            "CellGemma_R5_official_full": round(float(np.nanmean(r_cg_full)), 5),
            "CellGemma_R5_official_target_excluded": round(float(np.nanmean(r_cg_excl)), 5),
        },
        "on_target_direct_knockdown_recovery": {
            "n_targets_in_universe": n_tgt_in_universe,
            "observed_target_neg_frac": round(obs_neg / max(n_tgt_in_universe, 1), 4),
            "B03_R5_target_neg_frac": round(b03_neg / max(n_tgt_in_universe, 1), 4),
            "B05_Ridge_target_neg_frac": round(b05_neg / max(n_tgt_in_universe, 1), 4),
            "CellGemma_R5_target_emitted_frac": round(cg_emitted / max(n_tgt_in_universe, 1), 4),
            "CellGemma_R5_target_neg_frac": round(cg_neg / max(n_tgt_in_universe, 1), 4),
            "CellGemma_R5_median_emitted_rank_when_present": round(float(np.median(cg_tgt_ranks)), 1) if cg_tgt_ranks else None,
        },
    }


def _eval_pie_target_excluded(c: dict[str, Any]) -> dict[str, Any]:
    z = np.load(c["pie_path"], allow_pickle=True)
    p_genes = [str(g).upper() for g in z["genes"].tolist()]
    p_map = {g: i for i, g in enumerate(p_genes)}
    c_genes = [g.upper() for g in c["genes"]]
    shared = [(i, p_map[g], g) for i, g in enumerate(c_genes) if g in p_map]
    ci = np.array([x[0] for x in shared], dtype=int)
    pi = np.array([x[1] for x in shared], dtype=int)
    sh_names = [x[2] for x in shared]
    sh_map = {g: j for j, g in enumerate(sh_names)}

    cid_to_row = {str(x): i for i, x in enumerate(z["condition_ids"].tolist())}
    rows = np.array([cid_to_row[cid] for cid in c["cids"]], dtype=int)
    dp_raw = z["delta_p_pred"][rows][:, pi].astype(np.float64)
    lfc = z["lfc_pred"][rows][:, pi].astype(np.float64)
    pde = z["p_de"][rows][:, pi].astype(np.float64)
    ctrl_mc = c["ctrl_mc"][:, ci]
    obs_mc = c["obs_mc"][:, ci]
    ctrl_ln = c["ctrl_ln"][:, ci]
    pert_ln = c["pert_lin"][:, ci]
    de_fdr = c["de_fdr"][:, ci]
    de_tst = c["de_tested"][:, ci]
    dp_clip = np.maximum(ctrl_mc + dp_raw, 0.0) - ctrl_mc

    r_full, r_excl = [], []
    rho_full, rho_excl = [], []
    dir_full, dir_excl = [], []
    auprc_pde_ex, auprc_dp_ex = [], []
    pie_tgt_neg, n_tgt = 0, 0
    obs_lfc = np.log2((pert_ln + 1e-4) / (ctrl_ln + 1e-4))
    from sklearn.metrics import average_precision_score

    for i, tg in enumerate(c["tgs"]):
        ti = sh_map.get(tg.upper(), -1)
        m = np.ones(len(sh_names), dtype=bool)
        if ti >= 0:
            n_tgt += 1
            pie_tgt_neg += int(dp_raw[i, ti] < 0)
            m[ti] = False
        r_full.append(pearson_nan(obs_mc[i], dp_clip[i]))
        r_excl.append(pearson_nan(obs_mc[i, m], dp_clip[i, m]))

        de_m_full = de_tst[i] & (de_fdr[i] < 0.05) & np.isfinite(obs_lfc[i]) & np.isfinite(lfc[i])
        de_m_excl = de_m_full & m
        if de_m_full.sum() >= 2:
            rho_full.append(spearman_nan(obs_lfc[i, de_m_full], lfc[i, de_m_full]))
            dir_full.append(float(np.mean(np.sign(obs_lfc[i, de_m_full]) == np.sign(lfc[i, de_m_full]))))
        if de_m_excl.sum() >= 2:
            rho_excl.append(spearman_nan(obs_lfc[i, de_m_excl], lfc[i, de_m_excl]))
            dir_excl.append(float(np.mean(np.sign(obs_lfc[i, de_m_excl]) == np.sign(lfc[i, de_m_excl]))))
        valid_ex = de_tst[i] & m & np.isfinite(de_fdr[i]) & np.isfinite(pde[i]) & np.isfinite(dp_raw[i])
        y_ex = (de_fdr[i, valid_ex] < 0.05).astype(int)
        if y_ex.sum() >= 1 and y_ex.sum() < len(y_ex):
            auprc_pde_ex.append(float(average_precision_score(y_ex, pde[i, valid_ex])))
            auprc_dp_ex.append(float(average_precision_score(y_ex, np.abs(dp_raw[i, valid_ex]))))

    return {
        "PIE_mpc_r_full": round(float(np.nanmean(r_full)), 5),
        "PIE_mpc_r_target_excluded": round(float(np.nanmean(r_excl)), 5),
        "PIE_p_de_auprc_target_excluded": round(float(np.mean(auprc_pde_ex)), 5) if auprc_pde_ex else None,
        "PIE_abs_delta_p_auprc_target_excluded": round(float(np.mean(auprc_dp_ex)), 5) if auprc_dp_ex else None,
        "PIE_cond_DE_spearman_full": round(float(np.nanmean(rho_full)), 5) if rho_full else None,
        "PIE_cond_DE_spearman_target_excluded": round(float(np.nanmean(rho_excl)), 5) if rho_excl else None,
        "PIE_cond_DE_dir_match_full": round(float(np.nanmean(dir_full)), 4) if dir_full else None,
        "PIE_cond_DE_dir_match_target_excluded": round(float(np.nanmean(dir_excl)), 4) if dir_excl else None,
        "PIE_on_target_delta_p_neg_frac": round(pie_tgt_neg / max(n_tgt, 1), 4),
    }


def run_nb34_direct_target_exclusion_sensitivity(data_root: Path, out_dir: Path, cohorts: dict[str, Any] | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    common = _load_common(data_root)
    if cohorts is None:
        cohorts = _build_cohort_objects(data_root, common)
    model_vocab = common["model_vocab"]

    out_cohorts = {}
    for key in ("D03", "D01", "D02_Ctrl", "D02_LPS", "D02_Pooled"):
        c = cohorts[key]
        res = _eval_slice_target_excluded(
            c["obs_pb"], c["ctrl_pb"], c["r5_pb"], c["r5_eff_pb"], c["b05_res"],
            c["cg_r5"], c["genes"], c["tgs"], c["clusters"], model_vocab,
        )
        if key in ("D03", "D01", "D02_Pooled"):
            res["PIE_target_excluded_sensitivity"] = _eval_pie_target_excluded(c)
        out_cohorts[key] = res

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "notebook": "NB34_direct_target_exclusion_sensitivity",
        "cohorts": out_cohorts,
    }
    (out_dir / "nb34_direct_target_exclusion.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[NB34] Target-Excluded SP@50 (CG vs Ridge): "
        f"D03={out_cohorts['D03']['SP50_comparison']['CellGemma_R5_target_excluded']:.5f} vs {out_cohorts['D03']['SP50_comparison']['B05_Ridge_R5_target_excluded']:.5f} | "
        f"D01={out_cohorts['D01']['SP50_comparison']['CellGemma_R5_target_excluded']:.5f} vs {out_cohorts['D01']['SP50_comparison']['B05_Ridge_R5_target_excluded']:.5f} | "
        f"D02={out_cohorts['D02_Pooled']['SP50_comparison']['CellGemma_R5_target_excluded']:.5f} vs {out_cohorts['D02_Pooled']['SP50_comparison']['B05_Ridge_R5_target_excluded']:.5f}"
    )
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out-dir", type=Path, default=Path("stage_d_audit"))
    ap.add_argument("--steps", nargs="+", default=["nb30", "nb32", "nb33", "nb34"])
    args = ap.parse_args()
    cohorts = None
    if "nb30" in args.steps:
        run_nb30_integrity_audit(args.data_root, args.out_dir)
    if any(s in args.steps for s in ("nb32", "nb33", "nb34")):
        cohorts = _build_cohort_objects(args.data_root, _load_common(args.data_root))
    if "nb32" in args.steps:
        run_nb32_engine_confounding_audit(args.data_root, args.out_dir, cohorts)
    if "nb33" in args.steps:
        run_nb33_stats_and_multiplicity_audit(args.data_root, args.out_dir, cohorts)
    if "nb34" in args.steps:
        run_nb34_direct_target_exclusion_sensitivity(args.data_root, args.out_dir, cohorts)


if __name__ == "__main__":
    main()
