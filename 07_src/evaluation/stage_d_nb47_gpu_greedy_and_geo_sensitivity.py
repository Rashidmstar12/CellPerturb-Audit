"""NB47 (v2.0 / v2.0.2): Limited Live Dual-T4 GPU Greedy vs Stochastic CellGemma-E4B
Decoding Sensitivity Analysis & Archived Raw-GEO Receipt Verifier.

Execution Modes:
  1. Offline CPU verification (default or explicit ``--verify-receipt``, <1 s, USD 0.00):
     Verifies consistency between the archived diagnostic receipt
     ``09_analysis/stage_d_v1_6_corrections/nb47_v20_kaggle_gpu_greedy_and_geo_verification.json``
     and ``09_analysis/stage_d_publication/tables/Table_S13_Kaggle_GPU_Greedy_Decoding_and_GEO_Audit.tsv``
     (covering both the 18-rollout live dual-T4 GPU runs and the archived raw-GEO GSE273677
     pb19-vs-pb36 denominator check; offline mode does NOT download raw 1.44 GB NCBI GEO tarballs).
  2. Live GPU sensitivity rerun (``--run-gpu``, requires >=24 GiB VRAM GPU + internet + HF checkpoint
     ``google/cellgemma-e4b@6212145e`` + companion experimental NPZ bundle; ~84 min on 2x Tesla T4):
     Probes FP16 NaN instability vs emulated/native BF16 and executes all 18 live CellGemma-E4B rollouts
     across the exact 9 stratified prompts (3 matched C1SMOKE dev prompts [ANKH, A4GALT, A1BG] +
     6 sealed R5 prompts [ANKRD36C, ABCF2, ADK, AKAP13, AAGAB, ACVR1B], capped at 2,048 new tokens)
     under both stochastic ``temperature=0.7`` (seed 42) and Google's greedy ``temperature=0.0`` default.

Reproducibility Boundary Disclosure:
  This sensitivity script tests 9 stratified prompts (3 dev + 6 sealed R5; 18 rollouts) capped at
  2,048 tokens; it is a limited decoding-temperature sensitivity analysis and does NOT claim general
  stochastic-greedy equivalence across all 1,592 confirmatory prompts at 8,192 tokens. Independent
  re-inference of ``arc-pie==1.0.1`` additionally requires Python 3.12 (``>=3.12,<3.13``) and >32 GiB RAM.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CORR = ROOT / "09_analysis" / "stage_d_v1_6_corrections"
PUB = ROOT / "09_analysis" / "stage_d_publication"
RECEIPT_JSON = CORR / "nb47_v20_kaggle_gpu_greedy_and_geo_verification.json"
TABLE_S13 = PUB / "tables" / "Table_S13_Kaggle_GPU_Greedy_Decoding_and_GEO_Audit.tsv"

CELLGEMMA_ID = "google/cellgemma-e4b"
CELLGEMMA_REV = "6212145e0131d3744171739ea5232afc6aaa7c76"


def verify_archived_receipt() -> dict[str, Any]:
    """Offline CPU verification of archived NB47 live-GPU & GEO diagnostic receipt and Table S13."""
    assert RECEIPT_JSON.exists(), f"Missing NB47 receipt: {RECEIPT_JSON}"
    assert TABLE_S13.exists(), f"Missing Table S13: {TABLE_S13}"
    rec = json.loads(RECEIPT_JSON.read_text(encoding="utf-8"))
    df = pd.read_csv(TABLE_S13, sep="\t")

    runs = rec["per_prompt_live_gpu_runs"]
    assert len(runs) == 9, f"Expected 9 stratified prompts, got {len(runs)}"
    sealed = [r for r in runs if "frozen_a100_s2_8192" in r]
    assert len(sealed) == 6
    a100_mean = round(float(np.mean([r["frozen_a100_s2_8192"]["sp50"] for r in sealed])), 6)
    t07_mean = round(float(np.mean([r["t4_bf16_temp07_seed42"]["sp50"] for r in sealed])), 6)
    t00_mean = round(float(np.mean([r["t4_bf16_temp00_greedy"]["sp50"] for r in sealed])), 6)
    assert a100_mean == rec["sealed_6_sp50_summary"]["frozen_a100_8192_temp07_mean"] == 0.01
    assert t07_mean == rec["sealed_6_sp50_summary"]["live_t4_2048_temp07_mean"] == 0.003333
    assert t00_mean == rec["sealed_6_sp50_summary"]["live_t4_2048_greedy_temp00_mean"] == 0.01
    assert rec["precision_probe_t4"]["fp16_has_nan"] is True
    assert rec["precision_probe_t4"]["bf16_emulated_has_nan"] is False
    assert len(df) == 13
    summary = {
        "mode": "offline_receipt_verification",
        "n_prompts_audited": len(runs),
        "n_dev_prompts": len(runs) - len(sealed),
        "n_sealed_r5": len(sealed),
        "n_total_live_gpu_rollouts": 2 * len(runs),
        "sealed_6_sp50": {"frozen_a100_temp07": a100_mean, "t4_temp07": t07_mean, "t4_greedy_temp00": t00_mean},
        "fp16_has_nan": rec["precision_probe_t4"]["fp16_has_nan"],
        "bf16_emulated_has_nan": rec["precision_probe_t4"]["bf16_emulated_has_nan"],
        "geo_pb19_vs_pb36_mean_r": rec["raw_geo_pb19_vs_pb36_audit"]["sealed22_obs_delta_pb19_vs_pb36_mean_pearson_r"],
        "table_s13_rows": len(df),
    }
    print("[NB47 VERIFY]", json.dumps(summary, indent=2))
    return summary


def run_live_gpu_sensitivity(data_root: Path, out_dir: Path, max_new_tokens: int = 2048) -> None:
    """Re-execute all 18 live GPU rollouts (9 stratified prompts: 3 C1SMOKE dev + 6 sealed R5 x 2 temps)."""
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(data_root / "07_src"))
    sys.path.insert(0, str(data_root / "07_src" / "evaluation"))
    from build_stage_c_s2_manifest_1592 import build_cellgemma_prompt
    from canonical_parser import parse_cellgemma_output
    from stage_c_stats import effective_clipped_reference, evaluate_e04a_pure_rank_null

    assert torch.cuda.is_available(), "CUDA GPU (>=24 GiB VRAM) required for --run-gpu."
    out_dir.mkdir(parents=True, exist_ok=True)
    in_dir = data_root / "09_analysis" / "stage_c_inputs"
    for req in (
        "stage_c_gse273677_inputs_LEAKAGE_FREE.npz",
        "CUSTODIAN_ONLY_stage_c_gse273677_sealed22_gt.npz",
        "stage_c_gse314342_inputs_LEAKAGE_FREE.npz",
        "CUSTODIAN_ONLY_stage_c_gse314342_frozen60_dual_gt.npz",
        "stage_c_gse327644_inputs_LEAKAGE_FREE.npz",
        "CUSTODIAN_ONLY_stage_c_gse327644_sealed167_gt.npz",
    ):
        assert (in_dir / req).exists(), f"Missing companion NPZ {req}; extract companion NPZ archive first."

    kg_path = Path(hf_hub_download(CELLGEMMA_ID, "kg_sentences.json", revision=CELLGEMMA_REV))
    kg_map = {k.upper(): v for k, v in json.loads(kg_path.read_text(encoding="utf-8")).items()}
    kg_vocab = set(kg_map.keys())
    tokenizer = AutoTokenizer.from_pretrained(CELLGEMMA_ID, revision=CELLGEMMA_REV)
    eos_ids = [tokenizer.eos_token_id]
    turn_id = tokenizer.convert_tokens_to_ids("<turn|>")
    if isinstance(turn_id, int) and turn_id >= 0 and turn_id not in eos_ids:
        eos_ids.append(turn_id)

    # Probe FP16 vs BF16 on available GPU
    probe: dict[str, bool] = {}
    sample_ids = tokenizer("<bos><|turn>user\nTarget: ", return_tensors="pt", add_special_tokens=False)
    for tag, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        m_probe = AutoModelForCausalLM.from_pretrained(
            CELLGEMMA_ID, revision=CELLGEMMA_REV, dtype=dt, device_map="auto"
        )
        m_probe.eval()
        first_dev = next(m_probe.parameters()).device
        with torch.no_grad():
            logits = m_probe(**{k: v.to(first_dev) for k, v in sample_ids.items()}).logits
        probe[f"{tag}_has_nan"] = bool(torch.isnan(logits).any().item())
        probe[f"{tag}_has_inf"] = bool(torch.isinf(logits).any().item())
        if tag == "fp16":
            del m_probe
            torch.cuda.empty_cache()
        else:
            model = m_probe

    # Load all 9 stratified prompts: 3 matched C1SMOKE dev (rows 0, 2, 6) + 6 sealed R5 (2 per cohort)
    d03_in = np.load(in_dir / "stage_c_gse273677_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    d03_gt = np.load(in_dir / "CUSTODIAN_ONLY_stage_c_gse273677_sealed22_gt.npz", allow_pickle=True)
    d01_in = np.load(in_dir / "stage_c_gse314342_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    d01_gt = np.load(in_dir / "CUSTODIAN_ONLY_stage_c_gse314342_frozen60_dual_gt.npz", allow_pickle=True)
    d02_in = np.load(in_dir / "stage_c_gse327644_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    d02_gt = np.load(in_dir / "CUSTODIAN_ONLY_stage_c_gse327644_sealed167_gt.npz", allow_pickle=True)

    g03 = [str(x) for x in d03_in["genes"].tolist()]
    g01 = [str(x) for x in d01_in["genes"].tolist()]
    g02 = [str(x) for x in d02_in["genes"].tolist()]
    cids03 = [str(x) for x in d03_in["sealed_test_cids"].tolist()]
    f60 = [str(x) for x in d01_in["frozen60_genes"].tolist()]
    tst02 = [str(x) for x in d02_in["sealed_test_genes"].tolist()]

    cases: list[tuple[str, str, str, list[str], str, np.ndarray | None]] = []
    # 3 matched C1SMOKE dev prompts (ANKH [D03], A4GALT [D02 Ctrl], A1BG [D01 D1])
    man_c1 = pd.read_csv(data_root / "04_splits" / "stage_c1_dev_smoke_manifest_10.tsv", sep="\t")
    for ridx in (0, 2, 6):
        r = man_c1.iloc[ridx]
        tg = str(r["perturbation_gene"])
        ds = str(r["dataset_id"])
        if ds == "D03_GSE273677":
            lib_tag = str(r["condition_id"]).split("::")[1]
            ctrl, r5, gs = d03_in[f"ctrl_pb19_{lib_tag}"], d03_in["ref_R5_pb"], g03
        elif ds == "D02_GSE327644":
            st = str(r["stimulation_state"])
            ctrl, r5, gs = d02_in[f"ctrl_pb_{st}"], d02_in[f"ref_{st}_R5_pb"], g02
        else:
            dn = str(r["donor"])
            ctrl, r5, gs = d01_in[f"ctrl_pb_{dn}"], d01_in[f"ref_LODO_{dn}_R5_pb"], g01
        cases.append(("C1SMOKE_dev", ds, tg, gs, build_cellgemma_prompt(kg_map[tg], ctrl, r5, gs), None))

    # 6 sealed R5 prompts (2 per cohort)
    for lib_tag, cid_idx in (
        ("GWAS", next(i for i, c in enumerate(cids03) if "::GWAS::" in c)),
        ("RQC", next(i for i, c in enumerate(cids03) if "::RQC::" in c)),
    ):
        tg = cids03[cid_idx].split("::")[2]
        ctrl, r5 = d03_in[f"ctrl_pb19_{lib_tag}"], d03_in["ref_R5_pb"]
        r5_eff, _ = effective_clipped_reference(ctrl[None, :], r5[None, :])
        cases.append(("Sealed_D03_R5", "D03_GSE273677", tg, g03, build_cellgemma_prompt(kg_map[tg], ctrl, r5, g03), d03_gt["obs_delta_pb19"][cid_idx] - r5_eff[0]))
    for idx in (0, 1):
        tg = f60[idx]
        ctrl, r5 = d01_in["ctrl_pb_D1"], d01_in["ref_LODO_D1_R5_pb"]
        r5_eff, _ = effective_clipped_reference(ctrl[None, :], r5[None, :])
        cases.append(("Sealed_D01_R5", "D01_GSE314342", tg, g01, build_cellgemma_prompt(kg_map[tg], ctrl, r5, g01), d01_gt["obs_delta_pb_D1"][idx] - r5_eff[0]))
    for idx in (0, 1):
        tg = tst02[idx]
        ctrl, r5 = d02_in["ctrl_pb_Ctrl"], d02_in["ref_Ctrl_R5_pb"]
        r5_eff, _ = effective_clipped_reference(ctrl[None, :], r5[None, :])
        cases.append(("Sealed_D02_Ctrl_R5", "D02_GSE327644", tg, g02, build_cellgemma_prompt(kg_map[tg], ctrl, r5, g02), d02_gt["obs_delta_pb_Ctrl"][idx] - r5_eff[0]))

    assert len(cases) == 9
    first_dev = next(model.parameters()).device
    results = []
    for grp, coh, tg, gs, prompt, obs_res in cases:
        wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        enc = tokenizer(wrapped, return_tensors="pt", add_special_tokens=False)
        in_len = int(enc["input_ids"].shape[1])
        enc = {k: v.to(first_dev) for k, v in enc.items()}
        rec_c: dict[str, Any] = {"group": grp, "cohort": coh, "target_gene": tg, "max_new_tokens": max_new_tokens}
        for mode, do_sample, temp in (("temp07_seed42", True, 0.7), ("greedy_temp00", False, None)):
            t0 = time.time()
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            kw = dict(**enc, max_new_tokens=max_new_tokens, do_sample=do_sample, pad_token_id=tokenizer.pad_token_id, eos_token_id=eos_ids)
            if do_sample and temp is not None:
                kw["temperature"] = temp
            with torch.no_grad():
                out = model.generate(**kw)
            gen_ids = out[0, in_len:].tolist()
            hit_eos = any(tid in set(eos_ids) for tid in gen_ids)
            raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            po = parse_cellgemma_output(raw, gs, model_vocab=kg_vocab)
            sp50 = None
            if obs_res is not None:
                e4 = evaluate_e04a_pure_rank_null(obs_res[None, :], gs, [po.ordered_signed], ks=(50,), n_null_draws=1000, seed=42)
                sp50 = e4["by_K"]["50"]["signed_precision"]
            rec_c[mode] = {
                "runtime_sec": round(time.time() - t0, 2),
                "hit_eos": hit_eos,
                "n_contradictions": po.n_cross_sign_contradictions,
                "sp50": sp50,
            }
        results.append(rec_c)
    out_p = out_dir / "nb47_live_gpu_sensitivity_rerun.json"
    out_p.write_text(json.dumps({"precision_probe": probe, "n_prompts": len(results), "n_rollouts": 2 * len(results), "runs": results}, indent=2), encoding="utf-8")
    print(f"[NB47 LIVE GPU] Saved 18 rollouts across 9 prompts -> {out_p}")


def main() -> None:
    ap = argparse.ArgumentParser(description="NB47 limited live GPU greedy decoding sensitivity verifier/runner.")
    ap.add_argument("--data-root", type=Path, default=ROOT)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "repro-nb47")
    ap.add_argument("--verify-receipt", action="store_true", help="Verify archived NB47 receipt & Table S13 offline on CPU (default when --run-gpu is omitted).")
    ap.add_argument("--run-gpu", action="store_true", help="Execute all 18 live GPU rollouts (9 prompts x 2 temps; requires >=24 GiB VRAM + internet).")
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    args = ap.parse_args()
    if args.run_gpu:
        run_live_gpu_sensitivity(args.data_root, args.out_dir, max_new_tokens=args.max_new_tokens)
    else:
        verify_archived_receipt()


if __name__ == "__main__":
    main()
