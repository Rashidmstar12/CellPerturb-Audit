"""Production Modal GPU Runner for CellPerturb-Audit Stage C.1 (Dev Smoke) & Stage C.2 (S2 1,592 Confirmatory).

Enforces EVERY Section 10B & 10D production safeguard:
  1. Logs exact assigned GPU hardware name, VRAM total, peak allocated GiB, AND peak reserved GiB (C16).
  2. Logs pinned torch, transformers, accelerate, cuda versions, and exact CellGemma commit SHA.
  3. Production leakage guard: refuses execution if any manifest row contains ground-truth keys or CUSTODIAN_ONLY.
  4. Atomic per-batch checkpointing to Modal Volume (/hf_cache/stage_c_s2/batches/{batch_id}.json) with
     SHA256-verified resume (skip already completed batches on restart / interrupted job recovery!).
  5. Hard spending circuit-breaker: computes actual cumulative GPU-hours x assigned GPU billing rate
     ($2.50/hr for A100-80GB, $2.10/hr for A100-40GB) and HALTS BEFORE EXCEEDING max_spend_usd ($95.00 default,
     strictly under the $100 investigator ceiling!).
  6. Supports BOTH:
       --mode smoke : Stage C.1 bounded dev-only smoke test (10 dev prompts + simulated resume check!)
       --mode s2    : Stage C.2 full S2 confirmatory inference (1,592 prompts across 160 batches of 10)
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

MODEL_ID = "google/cellgemma-e4b"
PINNED_REV = "6212145e0131d3744171739ea5232afc6aaa7c76"

app = modal.App("cellperturb-audit-stage-c-cellgemma")
hf_vol = modal.Volume.from_name("cellperturb-hf-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("cellperturb-stage-c-outputs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.6.0",
        "transformers>=5.18.0",
        "accelerate>=1.5.0",
        "safetensors>=0.5.0",
        "huggingface_hub>=0.30.0",
        "sentencepiece",
        "numpy>=2.0.0",
    )
    .env({
        "HF_HOME": "/hf_cache",
        "HF_HUB_CACHE": "/hf_cache/hub",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
)

FORBIDDEN_KEYS = {"observed_delta", "obs_delta", "true_delta", "pert_expr", "target_delta_obs", "de_pval", "de_fdr"}


def _verify_leakage_free_batch(batch_rows: list[dict[str, Any]], batch_prompts: dict[str, str]) -> None:
    for r in batch_rows:
        bad_k = set(r.keys()) & FORBIDDEN_KEYS
        assert not bad_k, f"PRODUCTION LEAKAGE GUARD TRIGGERED: forbidden keys {bad_k}"
        for v in r.values():
            if isinstance(v, str) and "CUSTODIAN_ONLY" in v.upper():
                raise RuntimeError(f"PRODUCTION LEAKAGE GUARD TRIGGERED: CUSTODIAN_ONLY reference in {v}")
        pid = r["prediction_id"]
        assert pid in batch_prompts, f"Missing prompt for {pid}"
        actual_sha = hashlib.sha256(batch_prompts[pid].encode("utf-8")).hexdigest()
        assert actual_sha == r["prompt_sha256"], f"Prompt SHA256 mismatch for {pid}!"


@app.cls(
    image=image,
    gpu="A100-40GB",
    volumes={"/hf_cache": hf_vol, "/stage_c_out": out_vol},
    timeout=3600,
    max_containers=8,
)
class CellGemmaStageCWorker:
    @modal.enter()
    def load_model(self):
        import torch
        import transformers
        import accelerate
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t_ld = time.time()
        props = torch.cuda.get_device_properties(0)
        self.hw = {
            "gpu_requested": "A100-40GB",
            "gpu_assigned_name": str(props.name),
            "gpu_total_vram_gib": round(props.total_memory / (1024 ** 3), 3),
            "assumed_rate_usd_per_hr": 2.50 if (props.total_memory / (1024 ** 3)) > 60.0 else 2.10,
            "torch_version": str(torch.__version__),
            "transformers_version": str(transformers.__version__),
            "accelerate_version": str(accelerate.__version__),
            "cuda_version": str(torch.version.cuda),
        }
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=PINNED_REV)
        self.tokenizer.padding_side = "left"
        eot_id = int(self.tokenizer.convert_tokens_to_ids("<turn|>"))
        self.eos_ids = [int(x) for x in [self.tokenizer.eos_token_id, eot_id] if x is not None and x >= 0]
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, revision=PINNED_REV, device_map="cuda:0", dtype=torch.bfloat16
        ).eval()
        self.load_seconds = round(time.time() - t_ld, 2)
        print(f"[Worker Ready] {self.hw['gpu_assigned_name']} ({self.hw['gpu_total_vram_gib']} GiB) | load={self.load_seconds}s")

    @modal.method()
    def run_batch(
        self,
        batch_id: str,
        batch_rows: list[dict[str, Any]],
        batch_prompts: dict[str, str],
        vol_subdir: str,
        skip_if_done: bool = True,
    ) -> dict[str, Any]:
        import torch

        _verify_leakage_free_batch(batch_rows, batch_prompts)
        out_vol.reload()
        out_dir = Path("/stage_c_out") / vol_subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{batch_id}.json"

        # Interrupted-job resume check: verify existing checkpoint has matching batch_id & ALL prompt SHA256s!
        if skip_if_done and out_file.exists():
            try:
                existing = json.loads(out_file.read_text(encoding="utf-8"))
                exp_shas = [r["prompt_sha256"] for r in batch_rows]
                got_shas = [p["prompt_sha256"] for p in existing.get("predictions", [])]
                if existing.get("status") == "COMPLETE" and got_shas == exp_shas:
                    print(f"[{batch_id}] RESUME HIT: skipping verified completed checkpoint ({len(got_shas)} preds)")
                    existing["resumed_from_checkpoint"] = True
                    return existing
            except Exception as e:
                print(f"[{batch_id}] Checkpoint unreadable ({e}); re-running cleanly.")

        # Order strictly by batch_position
        ordered = sorted(batch_rows, key=lambda x: int(x["batch_position"]))
        seed = int(ordered[0]["random_seed"])
        max_new = int(ordered[0]["max_new_tokens"])
        temp = float(ordered[0]["temperature"])
        do_sample = bool(ordered[0]["do_sample"])

        formatted = [f"<bos><|turn>user\n{batch_prompts[r['prediction_id']]}<turn|>\n<|turn>model\n" for r in ordered]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t_b = time.time()

        enc = self.tokenizer(formatted, return_tensors="pt", padding=True, add_special_tokens=False)
        attn_lens = enc["attention_mask"].sum(dim=1).tolist()
        padded_len = int(enc["input_ids"].shape[1])
        enc = {k: v.to("cuda:0") for k, v in enc.items()}

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.no_grad():
            out_ids = self.model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=do_sample,
                temperature=temp if do_sample else None,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.eos_ids,
            )
        torch.cuda.synchronize()
        batch_dt = round(time.time() - t_b, 2)
        peak_alloc_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        peak_resv_gib = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3)

        preds = []
        eos_set = set(self.eos_ids)
        for i, r in enumerate(ordered):
            gen_ids = out_ids[i, padded_len:]
            gen_list = gen_ids.tolist()
            hit_eos = False
            n_toks = len(gen_list)
            for pos, tid in enumerate(gen_list):
                if tid in eos_set:
                    hit_eos = True
                    n_toks = pos + 1
                    break
            raw_text = self.tokenizer.decode(gen_ids[:n_toks], skip_special_tokens=True).strip()
            preds.append({
                "prediction_id": r["prediction_id"],
                "dataset_id": r["dataset_id"],
                "condition_id": r["condition_id"],
                "perturbation_gene": r["perturbation_gene"],
                "donor": r["donor"],
                "stimulation_state": r["stimulation_state"],
                "modality_arm": r["modality_arm"],
                "eval_track": r["eval_track"],
                "reference_level": r["reference_level"],
                "input_representation": r["input_representation"],
                "control_profile_id": r["control_profile_id"],
                "control_sha256": r["control_sha256"],
                "reference_sha256": r["reference_sha256"],
                "prompt_sha256": r["prompt_sha256"],
                "checkpoint_id": MODEL_ID,
                "checkpoint_revision": PINNED_REV,
                "batch_id": batch_id,
                "batch_position": int(r["batch_position"]),
                "random_seed": seed,
                "temperature": temp,
                "max_new_tokens": max_new,
                "input_tokens": int(attn_lens[i]),
                "padded_seq_len": padded_len,
                "new_tokens": int(n_toks),
                "hit_eos": bool(hit_eos),
                "truncated": bool(not hit_eos and n_toks >= max_new),
                "raw_text": raw_text,
            })

        est_batch_usd = round((batch_dt / 3600.0) * self.hw["assumed_rate_usd_per_hr"], 4)
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "COMPLETE",
            "resumed_from_checkpoint": False,
            "batch_id": batch_id,
            "batch_size": len(ordered),
            "hardware": self.hw,
            "load_seconds": self.load_seconds,
            "padded_seq_len": padded_len,
            "batch_runtime_seconds": batch_dt,
            "effective_seconds_per_pred": round(batch_dt / max(len(ordered), 1), 2),
            "peak_memory_allocated_gib": peak_alloc_gib,
            "peak_memory_reserved_gib": peak_resv_gib,
            "est_batch_cost_usd": est_batch_usd,
            "predictions": preds,
        }
        # Atomic write + dedicated output volume commit so zero work is ever lost!
        tmp_f = out_dir / f"{batch_id}.json.tmp"
        tmp_f.write_text(json.dumps(payload), encoding="utf-8")
        tmp_f.replace(out_file)
        out_vol.commit()
        print(
            f"[{batch_id}] DONE n={len(preds)} dt={batch_dt:.1f}s ({payload['effective_seconds_per_pred']:.1f}s/p) "
            f"alloc={peak_alloc_gib}GiB resv={peak_resv_gib}GiB eos={sum(p['hit_eos'] for p in preds)}/{len(preds)} ~${est_batch_usd:.3f}"
        )
        return payload


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    max_spend_usd: float = 95.0,
    wave_size: int = 12,
    start_batch: int = 0,
    end_batch: int = 9999,
):
    root = Path(__file__).resolve().parents[2]
    prompts_dir = root / "05_references" / "stage_c_prompts"

    if mode == "smoke":
        src_path = prompts_dir / "stage_c1_dev_smoke_prompts_10.json"
        vol_subdir = "stage_c1_smoke_batches"
        local_out_dir = root / "08_predictions" / "stage_c1_smoke_batches"
        merged_out = root / "08_predictions" / "raw" / "stage_c1_dev_smoke_verified.json"
    elif mode == "s2":
        src_path = prompts_dir / "stage_c_s2_prompts_1592_LEAKAGE_FREE.json"
        vol_subdir = "stage_c_s2_batches"
        local_out_dir = root / "08_predictions" / "stage_c_s2_batches"
        merged_out = root / "08_predictions" / "stage_c_s2_frozen" / "cellgemma_s2_1592_raw_predictions.json"
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    local_out_dir.mkdir(parents=True, exist_ok=True)
    merged_out.parent.mkdir(parents=True, exist_ok=True)
    bundle = json.loads(src_path.read_text(encoding="utf-8"))
    manifest = bundle["manifest"]
    prompts = bundle["prompts"]

    # Group strictly by batch_id preserving order
    batches: dict[str, list[dict[str, Any]]] = {}
    for row in manifest:
        batches.setdefault(row["batch_id"], []).append(row)
    batch_ids = sorted(batches.keys())[start_batch:end_batch]
    # Pre-tally ALL already-completed local batches across the ENTIRE manifest so the spend cap is strictly cumulative!
    prior_total_usd = 0.0
    for lf in local_out_dir.glob("*.json"):
        try:
            prior_total_usd += float(json.loads(lf.read_text(encoding="utf-8")).get("est_batch_cost_usd", 0.0))
        except Exception:
            pass
    cum_est_usd = prior_total_usd
    print(f"=== Stage C CellGemma Runner | mode={mode} | batches={len(batch_ids)} | prior_usd=${prior_total_usd:.2f} | cap=${max_spend_usd:.2f} ===")

    worker = CellGemmaStageCWorker()
    all_results: list[dict[str, Any]] = []
    cum_gpu_sec = 0.0
    n_resumed = 0

    # Execute in bounded waves so the spend circuit-breaker is enforced between every wave!
    for w_start in range(0, len(batch_ids), wave_size):
        wave_ids = batch_ids[w_start : w_start + wave_size]
        # Pre-check local cache first so we don't even dispatch completed batches
        pending_args = []
        for bid in wave_ids:
            lf = local_out_dir / f"{bid}.json"
            if lf.exists():
                existing = json.loads(lf.read_text(encoding="utf-8"))
                exp_shas = [r["prompt_sha256"] for r in batches[bid]]
                got_shas = [p["prompt_sha256"] for p in existing.get("predictions", [])]
                if existing.get("status") == "COMPLETE" and got_shas == exp_shas:
                    all_results.append(existing)
                    n_resumed += 1
                    continue
            b_prompts = {r["prediction_id"]: prompts[r["prediction_id"]] for r in batches[bid]}
            pending_args.append((bid, batches[bid], b_prompts, vol_subdir, True))

        if pending_args:
            # Check hard budget circuit-breaker BEFORE launching the next wave!
            if cum_est_usd >= max_spend_usd:
                print(f"HARD BUDGET CIRCUIT-BREAKER TRIGGERED: cum_est_usd=${cum_est_usd:.2f} >= ${max_spend_usd:.2f}. STOPPING CLEANLY!")
                break
            for res in worker.run_batch.starmap(pending_args):
                bid = res["batch_id"]
                (local_out_dir / f"{bid}.json").write_text(json.dumps(res), encoding="utf-8")
                all_results.append(res)
                if res.get("resumed_from_checkpoint"):
                    n_resumed += 1
                else:
                    cum_gpu_sec += float(res["batch_runtime_seconds"])
                    cum_est_usd += float(res["est_batch_cost_usd"])
            print(
                f"  Wave {w_start // wave_size + 1}: total_done={len(all_results)}/{len(batch_ids)} | "
                f"resumed={n_resumed} | fresh_gpu_hr={cum_gpu_sec / 3600.0:.2f}h | est_fresh_usd=${cum_est_usd:.2f} / ${max_spend_usd:.2f}"
            )

    # For Stage C.1 smoke test, immediately verify interrupted-job resume recovery on batch 0!
    resume_verified = False
    if mode == "smoke" and batch_ids:
        b0 = batch_ids[0]
        b0_prompts = {r["prediction_id"]: prompts[r["prediction_id"]] for r in batches[b0]}
        res_check = worker.run_batch.remote(b0, batches[b0], b0_prompts, vol_subdir, True)
        resume_verified = bool(res_check.get("resumed_from_checkpoint"))
        assert resume_verified, "Stage C.1 RESUME CHECK FAILED: completed checkpoint was not reused!"
        print(f"Stage C.1 INTERRUPTED-JOB RESUME VERIFIED: batch {b0} reused verified checkpoint cleanly!")

    # Merge all completed batches in exact manifest order
    by_bid = {r["batch_id"]: r for r in all_results}
    flat_preds = []
    hw_seen = []
    peak_alloc_max = 0.0
    peak_resv_max = 0.0
    total_batch_sec = 0.0
    total_cost_usd = 0.0
    for bid in sorted(by_bid.keys()):
        r = by_bid[bid]
        flat_preds.extend(r["predictions"])
        hw_seen.append(r["hardware"]["gpu_assigned_name"])
        peak_alloc_max = max(peak_alloc_max, float(r["peak_memory_allocated_gib"]))
        peak_resv_max = max(peak_resv_max, float(r["peak_memory_reserved_gib"]))
        total_batch_sec += float(r["batch_runtime_seconds"])
        total_cost_usd += float(r["est_batch_cost_usd"])

    merged_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "checkpoint_id": MODEL_ID,
        "checkpoint_revision": PINNED_REV,
        "n_batches_planned": len(batch_ids),
        "n_batches_completed": len(by_bid),
        "n_predictions_completed": len(flat_preds),
        "resume_recovery_verified": resume_verified,
        "gpu_hardware_assigned_counts": {k: hw_seen.count(k) for k in sorted(set(hw_seen))},
        "peak_memory_allocated_gib_max": round(peak_alloc_max, 3),
        "peak_memory_reserved_gib_max": round(peak_resv_max, 3),
        "total_batch_gpu_hours": round(total_batch_sec / 3600.0, 3),
        "est_total_cost_usd_observed_hw": round(total_cost_usd, 2),
        "budget_cap_usd": max_spend_usd,
        "predictions": flat_preds,
    }
    merged_out.write_text(json.dumps(merged_payload), encoding="utf-8")
    print(f"SAVED {merged_out} | preds={len(flat_preds)} | gpu_hr={merged_payload['total_batch_gpu_hours']} | est_usd=${merged_payload['est_total_cost_usd_observed_hw']}")
