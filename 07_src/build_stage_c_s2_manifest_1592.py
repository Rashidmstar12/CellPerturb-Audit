"""Generate the EXACT 1,592-row Stage C S2 per-generation executable manifest (C23)
AND the 10-row Stage C.1 dev-only production smoke-test manifest.

Requires completed leakage-free assembly NPZs from NB08a/b/c in 09_analysis/stage_c_inputs/:
  - stage_c_gse273677_inputs_LEAKAGE_FREE.npz
  - stage_c_gse327644_inputs_LEAKAGE_FREE.npz
  - stage_c_gse314342_inputs_LEAKAGE_FREE.npz

STRICT GOVERNANCE:
  - NEVER touches or opens ANY CUSTODIAN_ONLY_* file!
  - Freezes exact 100 intermediate-reference stress-test condition pairs (seed=20261203):
      * All 22 D03_GSE273677 sealed test conditions
      * 50 deterministically sampled D02_GSE327644 Ctrl sealed test targets
      * 28 deterministically balanced D01_GSE314342 donor-target pairs (7 per donor D1..D4)
  - Computes exact CellGemma prompts (matching official Google engine.py byte-for-byte!)
    and records SHA256 hashes of control vectors, reference vectors, and prompts.
  - Emits exact batch_id & batch_position (batch_size=10, 160 batches total) with fixed seed=42.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
IN_DIR = ROOT / "09_analysis" / "stage_c_inputs"
OUT_SPLIT_DIR = ROOT / "04_splits"

CELLGEMMA_ID = "google/cellgemma-e4b"
CELLGEMMA_REV = "6212145e0131d3744171739ea5232afc6aaa7c76"
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def sha256_vec(v: np.ndarray) -> str:
    return hashlib.sha256(np.round(np.asarray(v, dtype=np.float64), 8).tobytes()).hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def top_genes_str(v: np.ndarray, genes: list[str], k: int = 1000, tie_break: str = "engine_default") -> str:
    """Rank top-k expressed genes.

    Default ``tie_break="engine_default"`` replicates Google's official CellGemma ``engine.py``
    line 674 (``np.argsort(v)[::-1]``) verbatim to preserve exact SHA256 parity with the frozen
    1,592-prompt A100 manifest. Pass ``tie_break="stable"`` for cross-CPU deterministic
    lexicographic tie breaking on exact float32 ties in future runs.
    """
    if tie_break == "stable":
        order = np.lexsort((np.asarray(genes), -np.asarray(v)))
    else:
        order = np.argsort(v)[::-1]
    ranked = [genes[i] for i in order if v[i] > 0]
    return " ".join(ranked[:k])


def build_cellgemma_prompt(
    kg_sentence: str,
    ctrl_vec: np.ndarray,
    ref_delta: np.ndarray,
    genes: list[str],
    tie_break: str = "engine_default",
) -> str:
    baseline = np.maximum(0.0, ctrl_vec.astype(np.float64) + ref_delta.astype(np.float64))
    return (
        f"{PREAMBLE}\n\nGene knockdown: {kg_sentence.strip()}\n\n"
        f"Source: {top_genes_str(ctrl_vec, genes, 1000, tie_break=tie_break)}\n\n"
        f"Mean Global prediction: {top_genes_str(baseline, genes, 1000, tie_break=tie_break)}\n"
        "Target: "
    )


def main():
    kg_path = Path(hf_hub_download(CELLGEMMA_ID, "kg_sentences.json", revision=CELLGEMMA_REV))
    kg_map = {k.upper(): v for k, v in json.loads(kg_path.read_text(encoding="utf-8")).items()}

    d03 = np.load(IN_DIR / "stage_c_gse273677_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    d02 = np.load(IN_DIR / "stage_c_gse327644_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    d01 = np.load(IN_DIR / "stage_c_gse314342_inputs_LEAKAGE_FREE.npz", allow_pickle=True)

    g03 = [str(g) for g in d03["genes"].tolist()]
    g02 = [str(g) for g in d02["genes"].tolist()]
    g01 = [str(g) for g in d01["genes"].tolist()]

    # Verify ZERO sealed outcome arrays leaked into *_LEAKAGE_FREE.npz!
    for name, npz in [("D03", d03), ("D02", d02), ("D01", d01)]:
        for k in npz.files:
            assert not k.startswith("obs_delta") and not k.startswith("de_"), f"LEAKAGE DETECTED in {name}: {k}"

    # Pre-cache top-1000 strings & vector SHA256s for every (cohort, control, ref) pair for speed!
    # Also pre-select exact 100 intermediate-reference stress-test conditions (seed=20261203)
    rng = np.random.default_rng(20261203)

    d03_sealed_cids = [str(c) for c in d03["sealed_test_cids"].tolist()]
    d02_sealed_genes = [str(g) for g in d02["sealed_test_genes"].tolist()]
    d01_frozen60 = [str(g) for g in d01["frozen60_genes"].tolist()]
    assert len(d03_sealed_cids) == 22 and len(d02_sealed_genes) == 167 and len(d01_frozen60) == 60

    # Exact 100 stress-curve condition pairs:
    # 1) All 22 D03_GSE273677 sealed conditions
    stress_d03 = list(d03_sealed_cids)
    # 2) 50 deterministically sampled D02_GSE327644 Ctrl sealed targets
    stress_d02_ctrl = sorted(rng.choice(d02_sealed_genes, size=50, replace=False).tolist())
    # 3) 28 deterministically sampled D01_GSE314342 pairs (7 targets per donor D1..D4, disjoint targets across donors!)
    perm_60 = list(d01_frozen60)
    rng.shuffle(perm_60)
    stress_d01_pairs = []
    for di, donor in enumerate(("D1", "D2", "D3", "D4")):
        for tgt in sorted(perm_60[di * 7 : (di + 1) * 7]):
            stress_d01_pairs.append((donor, tgt))
    assert len(stress_d03) + len(stress_d02_ctrl) + len(stress_d01_pairs) == 100

    # Freeze exact 100 stress-curve manifest separately for transparency!
    stress_rows = (
        [{"dataset_id": "D03_GSE273677", "condition_id": c, "donor": "EndoC_bH1", "stimulation_state": c.split("::")[1], "perturbation_gene": c.split("::")[2]} for c in stress_d03]
        + [{"dataset_id": "D02_GSE327644", "condition_id": f"D02_GSE327644::Ctrl::{g}::SLICeVLP", "donor": "RG5581", "stimulation_state": "Ctrl", "perturbation_gene": g} for g in stress_d02_ctrl]
        + [{"dataset_id": "D01_GSE314342", "condition_id": f"D01_GSE314342::{d}_Rest::{g}::CRISPRi", "donor": d, "stimulation_state": "Rest", "perturbation_gene": g} for d, g in stress_d01_pairs]
    )
    pd.DataFrame(stress_rows).to_csv(OUT_SPLIT_DIR / "stage_c_s2_frozen_100_stress_curve_conditions.tsv", sep="\t", index=False)

    # Helper to construct rows & prompts
    def make_jobs(spec_list: list[dict[str, Any]], batch_prefix: str, out_subdir: str, batch_size: int = 10):
        manifest_rows = []
        prompts_by_id = {}
        for idx, sp in enumerate(spec_list):
            b_idx = idx // batch_size
            b_pos = idx % batch_size
            batch_id = f"{batch_prefix}_B{b_idx:03d}"
            pred_id = f"{batch_prefix}_P{idx:04d}"
            prompt_txt = build_cellgemma_prompt(kg_map[sp["perturbation_gene"]], sp["ctrl_vec"], sp["ref_vec"], sp["genes"])
            p_sha = sha256_str(prompt_txt)
            prompts_by_id[pred_id] = prompt_txt
            manifest_rows.append({
                "prediction_id": pred_id,
                "dataset_id": sp["dataset_id"],
                "condition_id": sp["condition_id"],
                "perturbation_gene": sp["perturbation_gene"],
                "donor": sp["donor"],
                "stimulation_state": sp["stimulation_state"],
                "modality_arm": sp["modality_arm"],
                "eval_track": sp["eval_track"],
                "reference_level": sp["reference_level"],
                "input_representation": "pseudobulk_pool_primary",
                "control_profile_id": sp["control_profile_id"],
                "control_sha256": sha256_vec(sp["ctrl_vec"]),
                "reference_sha256": sha256_vec(sp["ref_vec"]),
                "prompt_sha256": p_sha,
                "prompt_chars": len(prompt_txt),
                "checkpoint_id": CELLGEMMA_ID,
                "checkpoint_revision": CELLGEMMA_REV,
                "batch_id": batch_id,
                "batch_position": b_pos,
                "batch_size_planned": batch_size,
                "random_seed": 42,
                "max_new_tokens": 8192,
                "temperature": 0.7,
                "do_sample": True,
                "dtype": "bfloat16",
                "output_path": f"{out_subdir}/{batch_id}.json",
            })
        return manifest_rows, prompts_by_id

    # 1. Build EXACT 1,592 S2 Confirmatory Specs!
    s2_specs: list[dict[str, Any]] = []

    # (a) D03_GSE273677: 22 x {R0, R5} = 44 core + 22 x {R1..R4} = 88 stress = 132
    for rlvl in ("R0", "R5", "R1", "R2", "R3", "R4"):
        ref_v = d03["ref_R0_external_pb"] if rlvl == "R0" else d03[f"ref_{rlvl}_pb"]
        for cid in d03_sealed_cids:
            _, lb, tg, _ = cid.split("::")
            s2_specs.append({
                "dataset_id": "D03_GSE273677", "condition_id": cid, "perturbation_gene": tg.upper(),
                "donor": "EndoC_bH1", "stimulation_state": lb, "modality_arm": "CRISPRi_in_modality_primary",
                "eval_track": "core_R0_R5" if rlvl in ("R0", "R5") else "stress_curve_R1_R4",
                "reference_level": rlvl, "control_profile_id": f"D03_ctrl_pb19_{lb}",
                "ctrl_vec": d03[f"ctrl_pb19_{lb}"], "ref_vec": ref_v, "genes": g03,
            })

    # (b) D02_GSE327644: 167 x 2 states x {R0, R5} = 668 core + 50 Ctrl x {R1..R4} = 200 stress = 868
    for st in ("Ctrl", "LPS"):
        c_vec = d02[f"ctrl_pb_{st}"]
        for rlvl in ("R0", "R5"):
            ref_v = d02["ref_R0_external_pb"] if rlvl == "R0" else d02[f"ref_{st}_R5_pb"]
            for tg in d02_sealed_genes:
                s2_specs.append({
                    "dataset_id": "D02_GSE327644", "condition_id": f"D02_GSE327644::{st}::{tg}::SLICeVLP",
                    "perturbation_gene": tg, "donor": "RG5581_single_donor", "stimulation_state": st,
                    "modality_arm": "CRISPR_KO_cross_modality_stress_arm", "eval_track": "core_R0_R5",
                    "reference_level": rlvl, "control_profile_id": f"D02_ctrl_pb_{st}",
                    "ctrl_vec": c_vec, "ref_vec": ref_v, "genes": g02,
                })
    for rlvl in ("R1", "R2", "R3", "R4"):
        ref_v = d02[f"ref_Ctrl_{rlvl}_pb"]
        c_vec = d02["ctrl_pb_Ctrl"]
        for tg in stress_d02_ctrl:
            s2_specs.append({
                "dataset_id": "D02_GSE327644", "condition_id": f"D02_GSE327644::Ctrl::{tg}::SLICeVLP",
                "perturbation_gene": tg, "donor": "RG5581_single_donor", "stimulation_state": "Ctrl",
                "modality_arm": "CRISPR_KO_cross_modality_stress_arm", "eval_track": "stress_curve_R1_R4",
                "reference_level": rlvl, "control_profile_id": "D02_ctrl_pb_Ctrl",
                "ctrl_vec": c_vec, "ref_vec": ref_v, "genes": g02,
            })

    # (c) D01_GSE314342: 60 x 4 donors x {R0, R5_LODO} = 480 core + 28 donor-pairs x {R1..R4} = 112 stress = 592
    for donor in ("D1", "D2", "D3", "D4"):
        c_vec = d01[f"ctrl_pb_{donor}"]
        for rlvl in ("R0", "R5"):
            ref_v = d01["ref_R0_external_pb"] if rlvl == "R0" else d01[f"ref_LODO_{donor}_R5_pb"]
            for tg in d01_frozen60:
                s2_specs.append({
                    "dataset_id": "D01_GSE314342", "condition_id": f"D01_GSE314342::{donor}_Rest::{tg}::CRISPRi",
                    "perturbation_gene": tg, "donor": donor, "stimulation_state": "Rest",
                    "modality_arm": "CRISPRi_in_modality_primary_TrackS4b", "eval_track": "core_R0_R5",
                    "reference_level": rlvl, "control_profile_id": f"D01_ctrl_pb_{donor}",
                    "ctrl_vec": c_vec, "ref_vec": ref_v, "genes": g01,
                })
    for rlvl in ("R1", "R2", "R3", "R4"):
        for donor, tg in stress_d01_pairs:
            s2_specs.append({
                "dataset_id": "D01_GSE314342", "condition_id": f"D01_GSE314342::{donor}_Rest::{tg}::CRISPRi",
                "perturbation_gene": tg, "donor": donor, "stimulation_state": "Rest",
                "modality_arm": "CRISPRi_in_modality_primary_TrackS4b", "eval_track": "stress_curve_R1_R4",
                "reference_level": rlvl, "control_profile_id": f"D01_ctrl_pb_{donor}",
                "ctrl_vec": d01[f"ctrl_pb_{donor}"], "ref_vec": d01[f"ref_LODO_{donor}_{rlvl}_pb"], "genes": g01,
            })

    assert len(s2_specs) == 1592, f"Expected exact 1,592 S2 prompts, got {len(s2_specs)}!"
    s2_rows, s2_prompts = make_jobs(s2_specs, "S2", "08_predictions/stage_c_s2_batches", batch_size=10)
    df_s2 = pd.DataFrame(s2_rows)
    s2_tsv = OUT_SPLIT_DIR / "stage_c_s2_executable_job_manifest_1592.tsv"
    df_s2.to_csv(s2_tsv, sep="\t", index=False)

    # Save exact pre-built prompts JSONL (zero sealed outcomes!) for Modal runner consumption
    prompts_dir = ROOT / "05_references" / "stage_c_prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    s2_prompt_path = prompts_dir / "stage_c_s2_prompts_1592_LEAKAGE_FREE.json"
    s2_prompt_path.write_text(json.dumps({"manifest": s2_rows, "prompts": s2_prompts}), encoding="utf-8")

    # 2. Build Stage C.1 Dev-Only Bounded Production Smoke-Test Manifest (10 dev conditions across all 3 cohorts!)
    d03_dev = [str(c) for c in d03["dev_cids"].tolist()][:2]
    d02_dev = [str(g) for g in d02["dev_genes"].tolist()][:2]
    d01_dev = [str(g) for g in d01["dev_genes"].tolist()][:4]
    c1_specs = []
    for cid in d03_dev:
        _, lb, tg, _ = cid.split("::")
        c1_specs.append({
            "dataset_id": "D03_GSE273677", "condition_id": cid, "perturbation_gene": tg.upper(),
            "donor": "EndoC_bH1", "stimulation_state": lb, "modality_arm": "DEV_SMOKE_ONLY",
            "eval_track": "stage_c1_smoke", "reference_level": "R5", "control_profile_id": f"D03_ctrl_pb19_{lb}",
            "ctrl_vec": d03[f"ctrl_pb19_{lb}"], "ref_vec": d03["ref_R5_pb"], "genes": g03,
        })
    for st in ("Ctrl", "LPS"):
        for tg in d02_dev:
            c1_specs.append({
                "dataset_id": "D02_GSE327644", "condition_id": f"D02_GSE327644::{st}::{tg}::SLICeVLP",
                "perturbation_gene": tg, "donor": "RG5581_single_donor", "stimulation_state": st,
                "modality_arm": "DEV_SMOKE_ONLY", "eval_track": "stage_c1_smoke", "reference_level": "R5",
                "control_profile_id": f"D02_ctrl_pb_{st}", "ctrl_vec": d02[f"ctrl_pb_{st}"],
                "ref_vec": d02[f"ref_{st}_R5_pb"], "genes": g02,
            })
    for donor, tg in zip(("D1", "D2", "D3", "D4"), d01_dev):
        c1_specs.append({
            "dataset_id": "D01_GSE314342", "condition_id": f"D01_GSE314342::{donor}_Rest::{tg}::CRISPRi",
            "perturbation_gene": tg, "donor": donor, "stimulation_state": "Rest",
            "modality_arm": "DEV_SMOKE_ONLY", "eval_track": "stage_c1_smoke", "reference_level": "R5",
            "control_profile_id": f"D01_ctrl_pb_{donor}", "ctrl_vec": d01[f"ctrl_pb_{donor}"],
            "ref_vec": d01[f"ref_LODO_{donor}_R5_pb"], "genes": g01,
        })
    assert len(c1_specs) == 10
    c1_rows, c1_prompts = make_jobs(c1_specs, "C1SMOKE", "08_predictions/stage_c1_smoke_batches", batch_size=10)
    pd.DataFrame(c1_rows).to_csv(OUT_SPLIT_DIR / "stage_c1_dev_smoke_manifest_10.tsv", sep="\t", index=False)
    (prompts_dir / "stage_c1_dev_smoke_prompts_10.json").write_text(
        json.dumps({"manifest": c1_rows, "prompts": c1_prompts}), encoding="utf-8"
    )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_s2_prompts": len(s2_rows),
        "total_s2_batches_bs10": int(df_s2["batch_id"].nunique()),
        "by_dataset_and_track": df_s2.groupby(["dataset_id", "eval_track"]).size().to_dict(),
        "s2_manifest_tsv_sha256": hashlib.sha256(s2_tsv.read_bytes()).hexdigest(),
        "s2_prompts_json_sha256": hashlib.sha256(s2_prompt_path.read_bytes()).hexdigest(),
        "c1_smoke_dev_only_prompts": len(c1_rows),
    }
    (OUT_SPLIT_DIR / "stage_c_s2_manifest_summary.json").write_text(
        json.dumps({k: (str(v) if isinstance(v, dict) else v) for k, v in summary.items()}, indent=2), encoding="utf-8"
    )
    print(f"BUILT EXACT 1,592-ROW S2 MANIFEST ({df_s2['batch_id'].nunique()} batches of 10) + 10-ROW DEV SMOKE MANIFEST!")
    print(df_s2.groupby(["dataset_id", "eval_track", "reference_level"]).size())


if __name__ == "__main__":
    main()
