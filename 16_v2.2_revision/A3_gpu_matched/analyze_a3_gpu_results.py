"""Stage A3 GPU Post-Analysis (CellPerturb-Audit v2.2):
Compare matched FULL-8192 Kaggle Dual-T4 runs:
  - Kernel 1: T4 emulated-BF16 Transformers GREEDY (T=0.0, do_sample=False)
  - Kernel 2: T4 emulated-BF16 Transformers SAMPLED (T=0.7, seed=42)
  - Optional Kernel 3: T4 emulated-BF16 Transformers SAMPLED (T=0.7, seed=123)
  - Reference: Frozen A100 native-BF16 runs (Transformers on D03/C1SMOKE, vLLM on D01/D02/C1SMOKE)

Computes exact paired metrics: EOS/truncation, cross-sign contradictions, duplicate looping (>30%),
bare-sign bursts, sign balance, cross-target mode collapse, SP@50 (raw + z-scored), top-50 signed
Jaccard agreement between greedy/sampled/A100, and exact cluster-bootstrap 95% CIs + sign-flip p.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "07_src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluation.canonical_parser import parse_cellgemma_output
from evaluation.stage_c_stats import (
    effective_clipped_reference,
    paired_cluster_inference_v14,
)
from evaluation.stage_d_nb45_v19_second_depth_remediation import sp50_from_signed_lists
from evaluation.stage_d_part1_integrity_engine_stats import (
    _build_cohort_objects,
    _load_common,
)


def _signed_jaccard(a: list[tuple[str, int]], b: list[tuple[str, int]], k: int = 50) -> float:
    sa = set(a[:k])
    sb = set(b[:k])
    u = len(sa | sb)
    return len(sa & sb) / float(u) if u > 0 else 0.0


def _dev_sd_map(repo: Path) -> dict[str, np.ndarray]:
    in_dir = repo / "09_analysis" / "stage_c_inputs"
    out: dict[str, np.ndarray] = {}
    z3 = np.load(in_dir / "stage_c_gse273677_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    dev_libs = [str(x).split("::")[1] for x in z3["dev_cids"].tolist()]
    dc3 = np.vstack([z3[f"ctrl_pb19_{lb}"].astype(np.float64) for lb in dev_libs])
    out["D03_GSE273677"] = (z3["dev_delta_pb19"].astype(np.float64) - effective_clipped_reference(dc3, z3["ref_R5_pb"].astype(np.float64))[0]).std(axis=0)
    z2 = np.load(in_dir / "stage_c_gse327644_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    for st in ("Ctrl", "LPS"):
        dc2 = np.tile(z2[f"ctrl_pb_{st}"].astype(np.float64), (len(z2["dev_genes"]), 1))
        out[f"D02_{st}"] = (z2[f"dev_delta_pb_{st}"].astype(np.float64) - effective_clipped_reference(dc2, z2[f"ref_{st}_R5_pb"].astype(np.float64))[0]).std(axis=0)
    z1 = np.load(in_dir / "stage_c_gse314342_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    for d in ("D1", "D2", "D3", "D4"):
        tds = [td for td in ("D1", "D2", "D3", "D4") if td != d]
        tc = np.tile(np.mean([z1[f"ctrl_pb_{td}"].astype(np.float64) for td in tds], axis=0), (len(z1["dev_genes"]), 1))
        out[f"D01_{d}"] = (z1[f"dev3_pb_holdout_{d}"].astype(np.float64) - effective_clipped_reference(tc, z1[f"ref_LODO_{d}_R5_pb"].astype(np.float64))[0]).std(axis=0)
    return out


def _score_one(rec: dict[str, Any], genes: list[str], model_vocab: set[str], obs_res: np.ndarray | None, obs_res_z: np.ndarray | None) -> dict[str, Any]:
    po = parse_cellgemma_output(rec["raw_text"], genes, model_vocab=model_vocab)
    sl = list(po.ordered_signed)
    denom = max(po.n_valid_signed_emissions, 1)
    dup_ratio = po.n_same_sign_duplicates / float(denom)
    top50 = sl[:50]
    up_frac = (sum(1 for _, s in top50 if s > 0) / float(len(top50))) if top50 else np.nan
    sp_raw = sp50_from_signed_lists(obs_res[None, :], genes, [sl])[0] if obs_res is not None else None
    sp_z = sp50_from_signed_lists(obs_res_z[None, :], genes, [sl])[0] if obs_res_z is not None else None
    return {
        "prediction_id": rec["prediction_id"],
        "dataset_id": rec["dataset_id"],
        "condition_id": rec["condition_id"],
        "perturbation_gene": rec["perturbation_gene"],
        "donor": rec["donor"],
        "stimulation_state": rec["stimulation_state"],
        "new_tokens": rec["new_tokens"],
        "hit_eos": bool(rec["hit_eos"]),
        "truncated": bool(rec["truncated"]),
        "n_unique_resolved": po.n_unique_resolved,
        "n_contradictions": po.n_cross_sign_contradictions,
        "has_contradiction": po.has_contradiction,
        "dup_ratio": round(dup_ratio, 4),
        "severe_dup_gt30pct": bool(dup_ratio > 0.30),
        "n_bare_sign": po.n_bare_sign_tokens,
        "n_true_vocab_viol": po.n_true_model_vocab_violations,
        "top50_up_frac": round(float(up_frac), 4) if np.isfinite(up_frac) else None,
        "sp50_raw": sp_raw,
        "sp50_z": sp_z,
        "signed_list_top50": top50,
    }


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--greedy-json",
        type=Path,
        default=here / "outputs_greedy_t00" / "greedy_t00_predictions.json",
    )
    ap.add_argument(
        "--temp07-json",
        type=Path,
        default=here / "outputs_temp07_s42" / "temp07_s42_predictions.json",
    )
    ap.add_argument("--seed123-json", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=here / "results")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    common = _load_common(REPO)
    cohorts = _build_cohort_objects(REPO, common)
    model_vocab = common["model_vocab"]
    sds = _dev_sd_map(REPO)

    # Index obs residuals & frozen A100 predictions by (dataset_id, condition_id)
    gt_map: dict[tuple[str, str], tuple[list[str], np.ndarray, np.ndarray, dict[str, Any]]] = {}
    for ck in ("D03", "D01", "D02_Ctrl", "D02_LPS"):
        c = cohorts[ck]
        genes = c["genes"]
        obs_res = c["obs_pb"] - c["r5_eff_pb"]
        for i, cid in enumerate(c["cids"]):
            if ck == "D03":
                sd = sds["D03_GSE273677"]
            elif ck == "D01":
                sd = sds[f"D01_{c['donors'][i]}"]
            else:
                sd = sds[ck]
            sd_f = np.maximum(sd, 1e-4)
            act = sd > 1e-4
            oz = np.where(act, obs_res[i] / sd_f, 0.0)
            gt_map[(c["dataset_id"], cid)] = (genes, obs_res[i], oz, c["cg_r5"][i])

    # Load C1SMOKE frozen A100 TF + vLLM if available
    c1_tf_map, c1_vl_map = {}, {}
    p_tf = REPO / "08_predictions" / "raw" / "stage_c1_dev_smoke_verified.json"
    p_vl = REPO / "08_predictions" / "raw" / "stage_c1_vllm_bench_verified.json"
    if not p_tf.exists():
        # Fallback search
        cand = list((REPO / "08_predictions").rglob("*c1*smoke*.json"))
        if cand:
            p_tf = cand[0]
    for p, mp in ((p_tf, c1_tf_map), (p_vl, c1_vl_map)):
        if p.exists():
            obj = json.loads(p.read_text(encoding="utf-8"))
            for r in obj.get("predictions", []):
                mp[r["prediction_id"]] = r

    greedy_d = json.loads(args.greedy_json.read_text(encoding="utf-8"))
    temp07_d = json.loads(args.temp07_json.read_text(encoding="utf-8"))
    g_by_pid = {r["prediction_id"]: r for r in greedy_d["predictions"]}
    t_by_pid = {r["prediction_id"]: r for r in temp07_d["predictions"]}
    s_by_pid = {}
    if args.seed123_json and args.seed123_json.exists():
        s_by_pid = {r["prediction_id"]: r for r in json.loads(args.seed123_json.read_text(encoding="utf-8"))["predictions"]}

    paired_pids = sorted(set(g_by_pid.keys()) & set(t_by_pid.keys()))
    sealed_rows = []
    dev_rows = []
    for pid in paired_pids:
        gr, tr = g_by_pid[pid], t_by_pid[pid]
        key = (gr["dataset_id"], gr["condition_id"])
        if key in gt_map:
            genes, oraw, oz, a100r = gt_map[key]
            sg = _score_one(gr, genes, model_vocab, oraw, oz)
            st = _score_one(tr, genes, model_vocab, oraw, oz)
            sa = _score_one(a100r, genes, model_vocab, oraw, oz)
            row = {
                "prediction_id": pid,
                "dataset_id": gr["dataset_id"],
                "stratum": f"{gr['dataset_id'][:3]}_{gr['stimulation_state']}",
                "donor": gr["donor"],
                "perturbation_gene": gr["perturbation_gene"],
                "frozen_a100_engine": a100r.get("inference_engine", "unknown"),
                "greedy_eos": sg["hit_eos"], "temp07_eos": st["hit_eos"], "a100_eos": sa["hit_eos"],
                "greedy_trunc": sg["truncated"], "temp07_trunc": st["truncated"], "a100_trunc": sa["truncated"],
                "greedy_toks": sg["new_tokens"], "temp07_toks": st["new_tokens"], "a100_toks": sa["new_tokens"],
                "greedy_contra": sg["n_contradictions"], "temp07_contra": st["n_contradictions"], "a100_contra": sa["n_contradictions"],
                "greedy_dup_ratio": sg["dup_ratio"], "temp07_dup_ratio": st["dup_ratio"], "a100_dup_ratio": sa["dup_ratio"],
                "greedy_severe_dup": sg["severe_dup_gt30pct"], "temp07_severe_dup": st["severe_dup_gt30pct"], "a100_severe_dup": sa["severe_dup_gt30pct"],
                "greedy_sp50_raw": sg["sp50_raw"], "temp07_sp50_raw": st["sp50_raw"], "a100_sp50_raw": sa["sp50_raw"],
                "greedy_sp50_z": sg["sp50_z"], "temp07_sp50_z": st["sp50_z"], "a100_sp50_z": sa["sp50_z"],
                "jacc_greedy_vs_temp07": round(_signed_jaccard(sg["signed_list_top50"], st["signed_list_top50"]), 4),
                "jacc_greedy_vs_a100": round(_signed_jaccard(sg["signed_list_top50"], sa["signed_list_top50"]), 4),
                "jacc_temp07_vs_a100": round(_signed_jaccard(st["signed_list_top50"], sa["signed_list_top50"]), 4),
            }
            if pid in s_by_pid:
                ss = _score_one(s_by_pid[pid], genes, model_vocab, oraw, oz)
                row["seed123_sp50_raw"] = ss["sp50_raw"]
                row["seed123_eos"] = ss["hit_eos"]
                row["jacc_temp07_s42_vs_s123"] = round(_signed_jaccard(st["signed_list_top50"], ss["signed_list_top50"]), 4)
            sealed_rows.append(row)
        else:
            dev_rows.append({"prediction_id": pid, "dataset_id": gr["dataset_id"], "gene": gr["perturbation_gene"], "greedy_eos": gr["hit_eos"], "temp07_eos": tr["hit_eos"], "greedy_toks": gr["new_tokens"], "temp07_toks": tr["new_tokens"]})

    df = pd.DataFrame(sealed_rows)
    summary: dict[str, Any] = {
        "stage": "A3_gpu_matched_analysis_v2.2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_paired_sealed_r5": len(df),
        "n_paired_c1smoke_dev": len(dev_rows),
    }
    if len(df) > 0:
        clusters = df["perturbation_gene"].tolist()
        ci_raw = paired_cluster_inference_v14(df["greedy_sp50_raw"].to_numpy(), df["temp07_sp50_raw"].to_numpy(), clusters, n_resamples=5000, seed=42)
        ci_z = paired_cluster_inference_v14(df["greedy_sp50_z"].to_numpy(), df["temp07_sp50_z"].to_numpy(), clusters, n_resamples=5000, seed=42)
        summary["overall_sealed_r5"] = {
            "greedy_mean_sp50_raw": round(float(df["greedy_sp50_raw"].mean()), 5),
            "temp07_mean_sp50_raw": round(float(df["temp07_sp50_raw"].mean()), 5),
            "a100_mean_sp50_raw": round(float(df["a100_sp50_raw"].mean()), 5),
            "greedy_mean_sp50_z": round(float(df["greedy_sp50_z"].mean()), 5),
            "temp07_mean_sp50_z": round(float(df["temp07_sp50_z"].mean()), 5),
            "a100_mean_sp50_z": round(float(df["a100_sp50_z"].mean()), 5),
            "greedy_eos_rate": round(float(df["greedy_eos"].mean()), 4),
            "temp07_eos_rate": round(float(df["temp07_eos"].mean()), 4),
            "a100_eos_rate": round(float(df["a100_eos"].mean()), 4),
            "greedy_trunc_rate": round(float(df["greedy_trunc"].mean()), 4),
            "temp07_trunc_rate": round(float(df["temp07_trunc"].mean()), 4),
            "a100_trunc_rate": round(float(df["a100_trunc"].mean()), 4),
            "greedy_contra_rate": round(float((df["greedy_contra"] > 0).mean()), 4),
            "temp07_contra_rate": round(float((df["temp07_contra"] > 0).mean()), 4),
            "a100_contra_rate": round(float((df["a100_contra"] > 0).mean()), 4),
            "greedy_severe_dup_rate": round(float(df["greedy_severe_dup"].mean()), 4),
            "temp07_severe_dup_rate": round(float(df["temp07_severe_dup"].mean()), 4),
            "a100_severe_dup_rate": round(float(df["a100_severe_dup"].mean()), 4),
            "mean_jacc_greedy_vs_temp07": round(float(df["jacc_greedy_vs_temp07"].mean()), 4),
            "mean_jacc_greedy_vs_a100": round(float(df["jacc_greedy_vs_a100"].mean()), 4),
            "mean_jacc_temp07_vs_a100": round(float(df["jacc_temp07_vs_a100"].mean()), 4),
            "paired_greedy_minus_temp07_raw": ci_raw,
            "paired_greedy_minus_temp07_z": ci_z,
        }
        by_ds = {}
        for ds, sub in df.groupby("dataset_id"):
            by_ds[ds] = {
                "n": len(sub),
                "greedy_sp50_raw": round(float(sub["greedy_sp50_raw"].mean()), 5),
                "temp07_sp50_raw": round(float(sub["temp07_sp50_raw"].mean()), 5),
                "a100_sp50_raw": round(float(sub["a100_sp50_raw"].mean()), 5),
                "greedy_eos": round(float(sub["greedy_eos"].mean()), 4),
                "temp07_eos": round(float(sub["temp07_eos"].mean()), 4),
                "a100_eos": round(float(sub["a100_eos"].mean()), 4),
                "greedy_contra_rate": round(float((sub["greedy_contra"] > 0).mean()), 4),
                "temp07_contra_rate": round(float((sub["temp07_contra"] > 0).mean()), 4),
                "greedy_severe_dup": round(float(sub["greedy_severe_dup"].mean()), 4),
                "temp07_severe_dup": round(float(sub["temp07_severe_dup"].mean()), 4),
            }
        summary["by_cohort"] = by_ds
        df.to_csv(args.out_dir / "Table_S17_A3_Matched_Full8192_Greedy_vs_Temp07.tsv", sep="\t", index=False)

    (args.out_dir / "stage_a3_gpu_matched_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
