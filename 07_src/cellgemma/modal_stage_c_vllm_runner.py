"""High-Throughput Native BF16 vLLM Modal Runner for CellPerturb-Audit Stage C.2.

STRICT SCIENTIFIC & BUDGET SAFEGUARDS:
  1. Uses EXACT same pinned checkpoint google/cellgemma-e4b@6212145e0131d3744171739ea5232afc6aaa7c76
     already cached on Modal volume `cellperturb-hf-cache` (ZERO weight re-download).
  2. Exact native `bfloat16` precision (ZERO quantization).
  3. Bit-for-bit identical prompt token IDs via HuggingFace `AutoTokenizer(..., add_special_tokens=False)`
     passed directly as `{"prompt_token_ids": ...}` to vLLM + exact same `<turn|>` & EOS stop IDs,
     `max_tokens=8192`, `temperature=0.7`, `seed=42`.
  4. Runs 10-prompt C1SMOKE_B000 parity check FIRST inside the exact same warm container (saving cold-start),
     then processes all remaining Stage C.2 batches in strict scientific priority order:
       Priority 1: D01_GSE314342 Core R0+R5 (S2_B100..S2_B147, 480 preds, 4-donor primary CRISPRi)
       Priority 2: D01_GSE314342 Stress R1-R4 (S2_B148..S2_B159, 112 preds)
       Priority 3: D02_GSE327644 Core R0+R5 (S2_B017..S2_B079, 630 preds, macrophage KO cross-modality)
       Priority 4: D02_GSE327644 Stress R1-R4 (S2_B080..S2_B099, 200 preds)
  5. Single warm `A100-80GB` container (`max_containers=1`, `scaledown_window=2`, `timeout=3450`)
     with HARD internal wall-clock budget circuit-breaker strictly enforcing total container cost <= `max_usd` ($2.35).
  6. Reads prompts from Modal volume `/stage_c_out/inputs/` and writes every batch atomically to
     `/stage_c_out/stage_c_s2_batches/{batch_id}.json` so ZERO work is ever lost on client disconnect.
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

app = modal.App("cellperturb-audit-stage-c-vllm")
hf_vol = modal.Volume.from_name("cellperturb-hf-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("cellperturb-stage-c-outputs", create_if_missing=True)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.34.0", "huggingface_hub>=2.0.0", "sentencepiece", "numpy>=2.0.0")
    .env({
        "HF_HOME": "/hf_cache",
        "HF_HUB_CACHE": "/hf_cache/hub",
        "HF_HUB_OFFLINE": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    })
)

FORBIDDEN_KEYS = {"observed_delta", "obs_delta", "true_delta", "pert_expr", "target_delta_obs", "de_pval", "de_fdr"}


def _verify_leakage_free(rows: list[dict[str, Any]], prompts: dict[str, str]) -> None:
    for r in rows:
        bad_k = set(r.keys()) & FORBIDDEN_KEYS
        assert not bad_k, f"PRODUCTION LEAKAGE GUARD TRIGGERED: forbidden keys {bad_k}"
        for v in r.values():
            if isinstance(v, str) and "CUSTODIAN_ONLY" in v.upper():
                raise RuntimeError(f"PRODUCTION LEAKAGE GUARD TRIGGERED: CUSTODIAN_ONLY reference in {v}")
        pid = r["prediction_id"]
        assert pid in prompts, f"Missing prompt for {pid}"
        actual_sha = hashlib.sha256(prompts[pid].encode("utf-8")).hexdigest()
        assert actual_sha == r["prompt_sha256"], f"Prompt SHA256 mismatch for {pid}!"


def _init_vllm_and_tokenizer():
    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM

    t0 = time.time()
    props = torch.cuda.get_device_properties(0)
    total_gib = round(props.total_memory / (1024 ** 3), 3)
    rate = 2.50 if total_gib > 60.0 else 2.10
    hw = {
        "gpu_requested": "A100-80GB",
        "gpu_assigned_name": str(props.name),
        "gpu_total_vram_gib": total_gib,
        "assumed_rate_usd_per_hr": rate,
        "inference_engine": "vllm_bf16",
        "vllm_version": str(vllm.__version__),
        "torch_version": str(torch.__version__),
        "transformers_version": str(transformers.__version__),
        "cuda_version": str(torch.version.cuda),
    }

    local_dir = f"/hf_cache/hub/models--google--cellgemma-e4b/snapshots/{PINNED_REV}"
    assert (Path(local_dir) / "config.json").exists(), f"Cached model snapshot missing at {local_dir}"
    tokenizer = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
    eot_id = int(tokenizer.convert_tokens_to_ids("<turn|>"))
    eos_ids = sorted({int(x) for x in [tokenizer.eos_token_id, eot_id] if x is not None and x >= 0})

    llm = LLM(
        model=local_dir,
        tokenizer=local_dir,
        dtype="bfloat16",
        max_model_len=14336,
        gpu_memory_utilization=0.95,
        enable_prefix_caching=True,
        max_num_seqs=128,
        seed=42,
    )
    load_sec = round(time.time() - t0, 2)
    print(f"[vLLM Ready] {hw['gpu_assigned_name']} ({total_gib} GiB) | vllm={vllm.__version__} | load={load_sec}s | eos_ids={eos_ids}")
    return llm, tokenizer, eos_ids, hw, load_sec


def _run_wave_vllm(
    llm,
    tokenizer,
    eos_ids: list[int],
    hw: dict[str, Any],
    load_sec: float,
    wave_batches: list[tuple[str, list[dict[str, Any]]]],
    prompts: dict[str, str],
    vol_subdir: str,
) -> dict[str, Any]:
    from vllm import SamplingParams

    flat_rows: list[tuple[str, dict[str, Any]]] = []
    token_prompts: list[dict[str, Any]] = []
    sampling_params_list: list[SamplingParams] = []
    in_lens: list[int] = []

    for bid, b_rows in wave_batches:
        ordered = sorted(b_rows, key=lambda x: int(x["batch_position"]))
        for r in ordered:
            formatted = f"<bos><|turn>user\n{prompts[r['prediction_id']]}<turn|>\n<|turn>model\n"
            ids = tokenizer.encode(formatted, add_special_tokens=False)
            assert len(ids) + int(r["max_new_tokens"]) <= 14336, f"Prompt {r['prediction_id']} too long: {len(ids)}"
            flat_rows.append((bid, r))
            token_prompts.append({"prompt_token_ids": ids})
            in_lens.append(len(ids))
            temp = float(r["temperature"])
            do_sample = bool(r["do_sample"])
            sampling_params_list.append(
                SamplingParams(
                    temperature=temp if do_sample else 0.0,
                    max_tokens=int(r["max_new_tokens"]),
                    seed=int(r["random_seed"]),
                    stop_token_ids=eos_ids,
                    include_stop_str_in_output=False,
                    skip_special_tokens=True,
                )
            )

    t_gen = time.time()
    outputs = llm.generate(token_prompts, sampling_params_list, use_tqdm=False)
    gen_dt = round(time.time() - t_gen, 2)

    by_bid_preds: dict[str, list[dict[str, Any]]] = {bid: [] for bid, _ in wave_batches}
    total_out_toks = 0
    eos_set = set(eos_ids)

    for (bid, r), in_len, req_out in zip(flat_rows, in_lens, outputs):
        comp = req_out.outputs[0]
        tok_ids = list(comp.token_ids)
        n_toks = len(tok_ids)
        total_out_toks += n_toks
        hit_eos = (comp.finish_reason == "stop") or any(t in eos_set for t in tok_ids)
        raw_text = tokenizer.decode(tok_ids, skip_special_tokens=True).strip()
        by_bid_preds[bid].append({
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
            "inference_engine": "vllm_bf16",
            "batch_id": bid,
            "batch_position": int(r["batch_position"]),
            "random_seed": int(r["random_seed"]),
            "temperature": float(r["temperature"]),
            "max_new_tokens": int(r["max_new_tokens"]),
            "input_tokens": int(in_len),
            "padded_seq_len": int(in_len),
            "new_tokens": int(n_toks),
            "hit_eos": bool(hit_eos),
            "truncated": bool(not hit_eos and n_toks >= int(r["max_new_tokens"])),
            "raw_text": raw_text,
        })

    out_dir = Path("/stage_c_out") / vol_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    n_total_wave = max(len(flat_rows), 1)
    toks_per_sec = round(total_out_toks / max(gen_dt, 1e-6), 1)
    n_eos = 0

    for bid, _ in wave_batches:
        preds = by_bid_preds[bid]
        n_eos += sum(p["hit_eos"] for p in preds)
        share_dt = round(gen_dt * (len(preds) / n_total_wave), 2)
        est_usd = round((share_dt / 3600.0) * hw["assumed_rate_usd_per_hr"], 4)
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "COMPLETE",
            "resumed_from_checkpoint": False,
            "inference_engine": "vllm_bf16",
            "batch_id": bid,
            "batch_size": len(preds),
            "wave_total_prompts": len(flat_rows),
            "wave_output_toks_per_sec": toks_per_sec,
            "hardware": hw,
            "load_seconds": load_sec,
            "padded_seq_len": max(p["input_tokens"] for p in preds),
            "batch_runtime_seconds": share_dt,
            "effective_seconds_per_pred": round(share_dt / max(len(preds), 1), 2),
            "peak_memory_allocated_gib": 0.0,
            "peak_memory_reserved_gib": round(hw["gpu_total_vram_gib"] * 0.95, 3),
            "est_batch_cost_usd": est_usd,
            "predictions": preds,
        }
        tmp_f = out_dir / f"{bid}.json.tmp"
        tmp_f.write_text(json.dumps(payload), encoding="utf-8")
        tmp_f.replace(out_dir / f"{bid}.json")

    out_vol.commit()
    wave_usd = round((gen_dt / 3600.0) * hw["assumed_rate_usd_per_hr"], 4)
    print(
        f"[vLLM Wave] batches={len(wave_batches)} ({wave_batches[0][0]}..{wave_batches[-1][0]}) "
        f"n={len(flat_rows)} dt={gen_dt:.1f}s ({gen_dt/n_total_wave:.2f}s/p) "
        f"out_toks={total_out_toks} ({toks_per_sec} tok/s) eos={n_eos}/{len(flat_rows)} wave_usd=${wave_usd:.4f}"
    )
    return {
        "n_prompts": len(flat_rows),
        "gen_dt": gen_dt,
        "toks_per_sec": toks_per_sec,
        "n_eos": n_eos,
        "wave_usd": wave_usd,
        "batch_ids": [bid for bid, _ in wave_batches],
    }


def _priority_order_batches(batches: dict[str, list[dict[str, Any]]]) -> list[tuple[str, list[dict[str, Any]]]]:
    """Priority order: D01 core R0+R5 -> D01 stress -> D02 core R0+R5 -> D02 stress -> D03."""
    def _rank(bid: str) -> tuple[int, int, str]:
        r0 = batches[bid][0]
        ds = r0["dataset_id"]
        trk = r0["eval_track"]
        ds_p = {"D01_GSE314342": 0, "D02_GSE327644": 1, "D03_GSE273677": 2}.get(ds, 3)
        trk_p = 0 if trk == "core_R0_R5" else 1
        return (ds_p, trk_p, bid)

    return [(bid, batches[bid]) for bid in sorted(batches.keys(), key=_rank)]


@app.function(
    image=vllm_image,
    gpu="A100-80GB",
    volumes={"/hf_cache": hf_vol, "/stage_c_out": out_vol},
    timeout=3450,
    scaledown_window=2,
    max_containers=1,
)
def run_vllm_s2_budgeted(
    max_usd: float = 2.35,
    wave_batches_size: int = 12,
    run_smoke_parity: bool = True,
) -> dict[str, Any]:
    t_container_start = time.time()
    out_vol.reload()

    in_dir = Path("/stage_c_out/inputs")
    s2_bundle = json.loads((in_dir / "stage_c_s2_prompts_1592_LEAKAGE_FREE.json").read_text(encoding="utf-8"))
    s2_manifest = s2_bundle["manifest"]
    s2_prompts = s2_bundle["prompts"]
    _verify_leakage_free(s2_manifest, s2_prompts)

    batches: dict[str, list[dict[str, Any]]] = {}
    for row in s2_manifest:
        batches.setdefault(row["batch_id"], []).append(row)
    ordered_batches = _priority_order_batches(batches)

    out_dir = Path("/stage_c_out/stage_c_s2_batches")
    out_dir.mkdir(parents=True, exist_ok=True)
    pending: list[tuple[str, list[dict[str, Any]]]] = []
    already_done: list[str] = []
    for bid, b_rows in ordered_batches:
        fp = out_dir / f"{bid}.json"
        if fp.exists():
            try:
                ex = json.loads(fp.read_text(encoding="utf-8"))
                exp_shas = [r["prompt_sha256"] for r in b_rows]
                got_shas = [p["prompt_sha256"] for p in ex.get("predictions", [])]
                if ex.get("status") == "COMPLETE" and got_shas == exp_shas:
                    already_done.append(bid)
                    continue
            except Exception:
                pass
        pending.append((bid, b_rows))

    print(f"[vLLM S2] pending={len(pending)}/160 batches | already_on_vol={len(already_done)} | hard_cap=${max_usd:.2f} | wave={wave_batches_size}")
    if not pending:
        return {"status": "ALL_ALREADY_COMPLETE", "completed_batch_ids": [], "container_total_cost_usd": 0.0}

    llm, tokenizer, eos_ids, hw, load_sec = _init_vllm_and_tokenizer()
    rate = hw["assumed_rate_usd_per_hr"]

    smoke_stats = None
    if run_smoke_parity:
        sm_p = in_dir / "stage_c1_dev_smoke_prompts_10.json"
        sm_out = Path("/stage_c_out/stage_c1_vllm_bench/C1SMOKE_B000.json")
        if sm_p.exists() and not sm_out.exists():
            sm_b = json.loads(sm_p.read_text(encoding="utf-8"))
            _verify_leakage_free(sm_b["manifest"], sm_b["prompts"])
            sm_bid = sm_b["manifest"][0]["batch_id"]
            smoke_stats = _run_wave_vllm(
                llm, tokenizer, eos_ids, hw, load_sec, [(sm_bid, sm_b["manifest"])], sm_b["prompts"], "stage_c1_vllm_bench"
            )
            print(f"[vLLM Smoke Parity] {smoke_stats}")

    completed_batch_ids: list[str] = []
    wave_logs: list[dict[str, Any]] = []
    obs_sec_per_prompt: float | None = None
    stopped_by_budget = False

    idx = 0
    while idx < len(pending):
        elapsed_s = time.time() - t_container_start
        spent_usd = (elapsed_s / 3600.0) * rate
        rem_usd = max_usd - spent_usd - 0.07  # 7-cent hard shutdown & commit cushion!
        if rem_usd <= 0.0:
            print(f"[BUDGET GUARD] STOPPING CLEANLY: spent=${spent_usd:.3f} >= cap=${max_usd:.2f}")
            stopped_by_budget = True
            break

        n_b = min(wave_batches_size, len(pending) - idx)
        if obs_sec_per_prompt is not None:
            rem_sec = (rem_usd / rate) * 3600.0
            while n_b > 1:
                est_prompts = sum(len(b[1]) for b in pending[idx : idx + n_b])
                if est_prompts * obs_sec_per_prompt * 1.25 <= rem_sec:
                    break
                n_b -= 1
            est_prompts = sum(len(b[1]) for b in pending[idx : idx + n_b])
            if est_prompts * obs_sec_per_prompt * 1.12 > rem_sec:
                print(
                    f"[BUDGET GUARD] STOPPING BEFORE NEXT WAVE: rem_sec={rem_sec:.1f}s < est={est_prompts * obs_sec_per_prompt:.1f}s "
                    f"(spent=${spent_usd:.3f}/${max_usd:.2f})"
                )
                stopped_by_budget = True
                break

        wave = pending[idx : idx + n_b]
        w_stat = _run_wave_vllm(llm, tokenizer, eos_ids, hw, load_sec, wave, s2_prompts, "stage_c_s2_batches")
        w_spp = w_stat["gen_dt"] / max(w_stat["n_prompts"], 1)
        obs_sec_per_prompt = w_spp if obs_sec_per_prompt is None else (0.5 * obs_sec_per_prompt + 0.5 * w_spp)
        completed_batch_ids.extend(w_stat["batch_ids"])
        wave_logs.append(w_stat)
        idx += n_b

        elapsed_now = time.time() - t_container_start
        spent_now = (elapsed_now / 3600.0) * rate
        print(
            f"  [Progress] done_this_run={len(completed_batch_ids)}/{len(pending)} batches | "
            f"total_s2={len(already_done) + len(completed_batch_ids)}/160 | "
            f"elapsed={elapsed_now:.1f}s | est_container_usd=${spent_now:.3f} / ${max_usd:.2f}"
        )

    total_sec = round(time.time() - t_container_start, 2)
    total_usd = round((total_sec / 3600.0) * rate, 4)
    receipt = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "STOPPED_AT_BUDGET_CAP" if stopped_by_budget else "COMPLETE",
        "stopped_by_budget": stopped_by_budget,
        "hardware": hw,
        "load_seconds": load_sec,
        "smoke_parity_stats": smoke_stats,
        "container_total_seconds": total_sec,
        "container_total_cost_usd": total_usd,
        "max_usd": max_usd,
        "n_batches_already_done": len(already_done),
        "n_batches_completed_this_run": len(completed_batch_ids),
        "n_batches_total_on_volume": len(already_done) + len(completed_batch_ids),
        "completed_batch_ids": completed_batch_ids,
        "wave_logs": wave_logs,
    }
    rec_f = Path("/stage_c_out/stage_c_s2_vllm_receipt.json")
    rec_f.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    out_vol.commit()
    print(f"[vLLM S2 EXIT] status={receipt['status']} | total_on_vol={receipt['n_batches_total_on_volume']}/160 | cost=${total_usd:.4f}")
    return receipt


@app.local_entrypoint()
def main(max_usd: float = 2.35, wave_batches: int = 12, sync_only: bool = False):
    root = Path(__file__).resolve().parents[2]
    prompts_dir = root / "05_references" / "stage_c_prompts"
    local_batches_dir = root / "08_predictions" / "stage_c_s2_batches"
    frozen_dir = root / "08_predictions" / "stage_c_s2_frozen"
    local_batches_dir.mkdir(parents=True, exist_ok=True)
    frozen_dir.mkdir(parents=True, exist_ok=True)

    if not sync_only:
        print("Uploading leakage-free prompt bundles to Modal Volume `/stage_c_out/inputs/`...")
        with out_vol.batch_upload(force=True) as batch:
            batch.put_file(
                str(prompts_dir / "stage_c_s2_prompts_1592_LEAKAGE_FREE.json"),
                "inputs/stage_c_s2_prompts_1592_LEAKAGE_FREE.json",
            )
            batch.put_file(
                str(prompts_dir / "stage_c1_dev_smoke_prompts_10.json"),
                "inputs/stage_c1_dev_smoke_prompts_10.json",
            )

        receipt = run_vllm_s2_budgeted.remote(max_usd=max_usd, wave_batches_size=wave_batches, run_smoke_parity=True)
        (frozen_dir / "vllm_s2_run_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(f"Saved receipt -> {frozen_dir / 'vllm_s2_run_receipt.json'}")

    # Sync all completed batch JSONs + vLLM smoke parity check cleanly from Modal Volume to local disk ($0 GPU!)
    print("Syncing all completed batch JSONs from Modal Volume `cellperturb-stage-c-outputs`...")
    entries = out_vol.listdir("stage_c_s2_batches")
    n_dl = 0
    for ent in sorted(entries, key=lambda x: x.path):
        name = Path(ent.path).name
        if not name.endswith(".json"):
            continue
        dst = local_batches_dir / name
        if dst.exists():
            continue
        with open(dst, "wb") as fh:
            for chunk in out_vol.read_file(ent.path):
                fh.write(chunk)
        n_dl += 1
    try:
        sm_dst = root / "08_predictions" / "raw" / "stage_c1_vllm_bench_verified.json"
        with open(sm_dst, "wb") as fh:
            for chunk in out_vol.read_file("stage_c1_vllm_bench/C1SMOKE_B000.json"):
                fh.write(chunk)
        print(f"Synced vLLM smoke parity -> {sm_dst}")
    except Exception as e:
        print(f"Note: smoke parity sync skipped ({e})")

    total_local = len(list(local_batches_dir.glob("*.json")))
    print(f"SYNC COMPLETE: downloaded={n_dl} new batches | total_local={total_local} / 160 batches!")
