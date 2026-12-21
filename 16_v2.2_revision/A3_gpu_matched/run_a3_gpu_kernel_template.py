"""CellPerturb-Audit v2.2 Stage A3 — Matched Full-8192 Kaggle Dual-T4 GPU Runner.

Designed for matched engine/hardware/precision comparison:
  - Kernel 1 (MODE='greedy_t00'): do_sample=False (pure argmax, Google studio default)
  - Kernel 2 (MODE='sampled_t07'): do_sample=True, temperature=0.7, seed=42
  - Optional Kernel 3 (MODE='sampled_t07_s123'): do_sample=True, temperature=0.7, seed=123

Strictly outcome-blind: reads ONLY leakage-free prompt JSON verified by SHA256.
Saves atomically after EVERY batch and enforces a 5.5h clean wall-clock exit.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---- KERNEL CONFIGURATION (replaced per kernel build) ----
RUN_TAG = "__RUN_TAG__"
MODE = "__MODE__"  # 'greedy_t00' | 'sampled_t07' | 'sampled_t07_s123'
SEED = __SEED__
MAX_NEW_TOKENS = 8192
MAX_WALL_SEC = int(5.5 * 3600)  # Clean exit at 5.5h (well inside 7h quota expiry)
ALLOW_WAVE3_C1SMOKE = True
# ----------------------------------------------------------

MODEL_ID = "google/cellgemma-e4b"
PINNED_REV = "6212145e0131d3744171739ea5232afc6aaa7c76"
EXPECTED_BUNDLE_SHA256 = "9d10cdfc2184a05e6eca1d7c3db9d1984eafcfeacbe13265e223a23c98a6b9c2"
OUT_ROOT = Path("/kaggle/working")
BATCH_DIR = OUT_ROOT / "a3_batches"
BATCH_DIR.mkdir(parents=True, exist_ok=True)


def ensure_deps() -> None:
    need_install = False
    try:
        from transformers import Gemma4ForCausalLM  # noqa: F401
        import accelerate  # noqa: F401
        import sentencepiece  # noqa: F401
    except Exception as e:
        print(f"[deps] Need install/upgrade ({e})")
        need_install = True
    if need_install:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q", "--upgrade",
            "transformers>=5.18.0", "accelerate>=1.0.0", "huggingface_hub>=1.0.0", "sentencepiece",
        ])


def find_dataset_dir() -> Path:
    candidates = [
        Path("/kaggle/input/cellperturb-v22-a3-prompts"),
        Path("/kaggle/input/datasets/<user>/cellperturb-v22-a3-prompts"),
    ]
    for c in candidates:
        if (c / "stage_a3_matched_36_r5_plus_10_dev_LEAKAGE_FREE.json").exists():
            return c
    # Recursive fallback
    for p in Path("/kaggle/input").rglob("stage_a3_matched_36_r5_plus_10_dev_LEAKAGE_FREE.json"):
        return p.parent
    raise FileNotFoundError("Could not locate stage_a3_matched_36_r5_plus_10_dev_LEAKAGE_FREE.json under /kaggle/input")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def build_gen_kwargs(mode: str, eos_ids: list[int], pad_id: int, max_new: int) -> dict[str, Any]:
    if mode == "greedy_t00":
        return {
            "max_new_tokens": max_new,
            "do_sample": False,
            "pad_token_id": pad_id,
            "eos_token_id": eos_ids,
            "use_cache": True,
        }
    return {
        "max_new_tokens": max_new,
        "do_sample": True,
        "temperature": 0.7,
        "pad_token_id": pad_id,
        "eos_token_id": eos_ids,
        "use_cache": True,
    }


def make_chunked_batches(rows: list[dict[str, Any]], bs: int) -> list[tuple[str, list[dict[str, Any]]]]:
    """Group by (wave, dataset_id) in strict priority order, chunk into size <= bs."""
    wave_order = {"W1_core18": 0, "W2_ext36": 1, "W3_c1smoke10": 2}
    ds_order = {"D01_GSE314342": 0, "D03_GSE273677": 1, "D02_GSE327644": 2}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        if not ALLOW_WAVE3_C1SMOKE and r["a3_wave"] == "W3_c1smoke10":
            continue
        key = (r["a3_wave"], r["dataset_id"])
        grouped.setdefault(key, []).append(r)
    out = []
    bidx = 0
    for (wave, ds) in sorted(grouped.keys(), key=lambda k: (wave_order[k[0]], ds_order[k[1]])):
        grp = sorted(grouped[(wave, ds)], key=lambda x: (x.get("prompt_chars", 0), x["prediction_id"]))
        for i in range(0, len(grp), bs):
            chunk = grp[i : i + bs]
            bidx += 1
            out.append((f"{RUN_TAG}_B{bidx:02d}_{wave}_{ds[:3]}", chunk))
    return out


def save_merged(all_preds: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    tmp_p = OUT_ROOT / f"{RUN_TAG}_predictions.json.tmp"
    dst_p = OUT_ROOT / f"{RUN_TAG}_predictions.json"
    tmp_p.write_text(json.dumps({"metadata": meta, "predictions": all_preds}), encoding="utf-8")
    tmp_p.replace(dst_p)

    tmp_r = OUT_ROOT / f"{RUN_TAG}_receipt.json.tmp"
    dst_r = OUT_ROOT / f"{RUN_TAG}_receipt.json"
    tmp_r.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp_r.replace(dst_r)


def main() -> None:
    t_start = time.time()
    ensure_deps()

    import accelerate
    import torch
    import transformers
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ds_dir = find_dataset_dir()
    bundle_path = ds_dir / "stage_a3_matched_36_r5_plus_10_dev_LEAKAGE_FREE.json"
    got_sha = sha256_file(bundle_path)
    assert got_sha == EXPECTED_BUNDLE_SHA256, f"Bundle SHA256 mismatch: {got_sha} != {EXPECTED_BUNDLE_SHA256}"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    manifest = bundle["manifest"]
    prompts = bundle["prompts"]

    # Verify every prompt SHA256 before loading model
    for r in manifest:
        pid = r["prediction_id"]
        assert hashlib.sha256(prompts[pid].encode("utf-8")).hexdigest() == r["prompt_sha256"], f"Prompt SHA mismatch {pid}"

    # Optional canonical parser for live diagnostics
    sys.path.insert(0, str(ds_dir))
    try:
        from canonical_parser import parse_cellgemma_output
    except Exception:
        parse_cellgemma_output = None

    devices = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        devices.append({
            "index": i,
            "name": str(p.name),
            "vram_gib": round(p.total_memory / (1024 ** 3), 2),
            "cc": [int(p.major), int(p.minor)],
        })
    hw = {
        "run_tag": RUN_TAG,
        "mode": MODE,
        "seed": SEED,
        "max_new_tokens": MAX_NEW_TOKENS,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
        "accelerate": str(accelerate.__version__),
        "cuda": str(torch.version.cuda),
        "devices": devices,
        "bf16_native": bool(torch.cuda.is_bf16_supported(including_emulation=False)) if torch.cuda.is_available() else False,
        "bf16_emulated": bool(torch.cuda.is_bf16_supported(including_emulation=True)) if torch.cuda.is_available() else False,
        "bundle_sha256": got_sha,
    }
    print(f"[A3 INIT] {json.dumps(hw, indent=2)}", flush=True)
    assert torch.cuda.is_available(), "CUDA GPU required!"

    t_ld = time.time()
    kg_path = Path(hf_hub_download(MODEL_ID, "kg_sentences.json", revision=PINNED_REV))
    kg_vocab = {k.upper() for k in json.loads(kg_path.read_text(encoding="utf-8")).keys()}
    kg_vocab_list = sorted(kg_vocab)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=PINNED_REV)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0
    eot_id = int(tokenizer.convert_tokens_to_ids("<turn|>"))
    eos_ids = sorted({int(x) for x in [tokenizer.eos_token_id, eot_id] if x is not None and x >= 0})

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=PINNED_REV, dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    # Explicitly strip sampling params on generation_config when greedy so generate() does pure argmax
    if MODE == "greedy_t00" and hasattr(model, "generation_config"):
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)
        model.generation_config.do_sample = False
    first_dev = next(model.parameters()).device
    load_sec = round(time.time() - t_ld, 2)
    free_mem_info = []
    for i in range(torch.cuda.device_count()):
        fr, tot = torch.cuda.mem_get_info(i)
        free_mem_info.append({"gpu": i, "free_gib": round(fr / 1024**3, 2), "total_gib": round(tot / 1024**3, 2)})
    print(f"[A3 MODEL READY] load={load_sec}s | eos_ids={eos_ids} | pad_id={tokenizer.pad_token_id} | mem={free_mem_info}", flush=True)

    # Finite-logits probe
    sample_enc = tokenizer("<bos><|turn>user\nTarget: ", return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        logits = model(**{k: v.to(first_dev) for k, v in sample_enc.items()}).logits
    has_nan = bool(torch.isnan(logits).any().item())
    has_inf = bool(torch.isinf(logits).any().item())
    print(f"[A3 PROBE] bf16_has_nan={has_nan} bf16_has_inf={has_inf}", flush=True)
    assert not has_nan and not has_inf, "Non-finite logits in bf16 probe!"
    del logits, sample_enc
    gc.collect()
    torch.cuda.empty_cache()

    # Fast pilot throughput benchmark (max_new_tokens=48) to pick fastest safe batch_size
    pilot_prompt = f"<bos><|turn>user\n{prompts[manifest[0]['prediction_id']]}<turn|>\n<|turn>model\n"
    min_free_gib = min(x["free_gib"] for x in free_mem_info)
    total_free_gib = sum(x["free_gib"] for x in free_mem_info)
    cand_bs = [6, 4, 2, 1] if total_free_gib >= 10.0 else ([4, 2, 1] if total_free_gib >= 6.0 else [2, 1])
    pilot_results = []
    chosen_bs = 1
    best_tps = -1.0
    for bs in cand_bs:
        try:
            gc.collect()
            torch.cuda.empty_cache()
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
            batch_txt = [pilot_prompt] * bs
            enc = tokenizer(batch_txt, return_tensors="pt", padding=True, add_special_tokens=False)
            in_len = int(enc["input_ids"].shape[1])
            enc = {k: v.to(first_dev) for k, v in enc.items()}
            t0 = time.time()
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            kw = build_gen_kwargs(MODE, eos_ids, int(tokenizer.pad_token_id), 48)
            with torch.no_grad():
                out = model.generate(**enc, **kw)
            torch.cuda.synchronize()
            dt = time.time() - t0
            gen_toks = int(out.shape[1] - in_len) * bs
            tps = gen_toks / max(dt, 1e-6)
            peaks = [round(torch.cuda.max_memory_allocated(i) / 1024**3, 2) for i in range(torch.cuda.device_count())]
            pr = {"bs": bs, "sec": round(dt, 2), "gen_toks": gen_toks, "tps": round(tps, 2), "peak_alloc_gib": peaks}
            pilot_results.append(pr)
            print(f"[A3 PILOT] {pr}", flush=True)
            del out, enc
            gc.collect()
            torch.cuda.empty_cache()
            if tps > best_tps:
                best_tps = tps
                chosen_bs = bs
        except torch.cuda.OutOfMemoryError:
            print(f"[A3 PILOT] bs={bs} OOM -> skipping", flush=True)
            pilot_results.append({"bs": bs, "error": "OOM"})
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"[A3 PILOT] bs={bs} ERR={e}", flush=True)
            pilot_results.append({"bs": bs, "error": str(e)})
            gc.collect()
            torch.cuda.empty_cache()

    # Keep KV cache safety buffer: require ~0.5 GB free per seq across total GPUs at 13k tokens
    # (Gemma4 uses shared KV + 512 sliding window -> ~0.41 GB/seq at 13k tokens)
    safe_cap = max(1, int((total_free_gib - 1.5) / 0.65))
    chosen_bs = min(chosen_bs, safe_cap, 6)
    est_hrs_46 = round((46 * 6500 / max(best_tps, 1.0)) / 3600.0, 2)
    print(f"[A3 PLAN] chosen_bs={chosen_bs} (safe_cap={safe_cap}, best_tps={best_tps:.2f} tok/s, est_hrs_46={est_hrs_46}h)", flush=True)

    # Execute batches with recursive OOM split fallback down to bs=1
    batches = make_chunked_batches(manifest, chosen_bs)
    eos_set = set(eos_ids)
    all_preds: list[dict[str, Any]] = []
    batch_logs: list[dict[str, Any]] = []
    stopped_by_wall = False

    def run_chunk(chunk_tag: str, chunk: list[dict[str, Any]]) -> list[dict[str, Any]]:
        formatted = [f"<bos><|turn>user\n{prompts[r['prediction_id']]}<turn|>\n<|turn>model\n" for r in chunk]
        try:
            gc.collect()
            torch.cuda.empty_cache()
            enc = tokenizer(formatted, return_tensors="pt", padding=True, add_special_tokens=False)
            attn_lens = [int(x) for x in enc["attention_mask"].sum(dim=1).tolist()]
            padded_len = int(enc["input_ids"].shape[1])
            enc = {k: v.to(first_dev) for k, v in enc.items()}
            t0 = time.time()
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            kw = build_gen_kwargs(MODE, eos_ids, int(tokenizer.pad_token_id), MAX_NEW_TOKENS)
            with torch.no_grad():
                out_ids = model.generate(**enc, **kw)
            torch.cuda.synchronize()
            dt = round(time.time() - t0, 2)
            out_cpu = out_ids[:, padded_len:].cpu().tolist()
            del out_ids, enc
            gc.collect()
            torch.cuda.empty_cache()

            recs = []
            for r, in_len, gen_toks in zip(chunk, attn_lens, out_cpu):
                # Trim at first EOS token if present (batched decode pads after EOS)
                hit_eos = False
                trimmed = []
                for tid in gen_toks:
                    if tid in eos_set:
                        hit_eos = True
                        break
                    trimmed.append(tid)
                n_toks = len(trimmed) + (1 if hit_eos else 0)
                raw_text = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
                n_contra = None
                n_valid = None
                dup_ratio = None
                if parse_cellgemma_output is not None:
                    try:
                        po = parse_cellgemma_output(raw_text, kg_vocab_list, model_vocab=kg_vocab)
                        n_contra = int(po.n_cross_sign_contradictions)
                        n_valid = int(po.n_unique_resolved)
                        denom = max(int(po.n_valid_signed_emissions), 1)
                        dup_ratio = round(float(po.n_same_sign_duplicates) / denom, 4)
                    except Exception:
                        pass
                recs.append({
                    "prediction_id": r["prediction_id"],
                    "a3_wave": r["a3_wave"],
                    "a3_group": r["a3_group"],
                    "dataset_id": r["dataset_id"],
                    "condition_id": r["condition_id"],
                    "perturbation_gene": r["perturbation_gene"],
                    "donor": r["donor"],
                    "stimulation_state": r["stimulation_state"],
                    "modality_arm": r["modality_arm"],
                    "reference_level": r["reference_level"],
                    "control_sha256": r["control_sha256"],
                    "reference_sha256": r["reference_sha256"],
                    "prompt_sha256": r["prompt_sha256"],
                    "frozen_a100_engine": r.get("frozen_a100_engine", "unknown"),
                    "checkpoint_id": MODEL_ID,
                    "checkpoint_revision": PINNED_REV,
                    "inference_engine": "transformers_bf16_emulated_t4",
                    "a3_run_tag": RUN_TAG,
                    "a3_mode": MODE,
                    "do_sample": bool(MODE != "greedy_t00"),
                    "temperature": 0.0 if MODE == "greedy_t00" else 0.7,
                    "random_seed": int(SEED),
                    "batch_tag": chunk_tag,
                    "batch_size_actual": len(chunk),
                    "batch_runtime_sec": dt,
                    "input_tokens": int(in_len),
                    "padded_seq_len": int(padded_len),
                    "max_new_tokens": int(MAX_NEW_TOKENS),
                    "new_tokens": int(n_toks),
                    "hit_eos": bool(hit_eos),
                    "truncated": bool(not hit_eos and n_toks >= MAX_NEW_TOKENS),
                    "diag_n_unique_resolved": n_valid,
                    "diag_n_contradictions": n_contra,
                    "diag_dup_ratio": dup_ratio,
                    "raw_text": raw_text,
                })
            return recs
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if len(chunk) <= 1:
                raise
            mid = len(chunk) // 2
            print(f"[A3 OOM SPLIT] {chunk_tag} bs={len(chunk)} -> splitting into {mid} + {len(chunk)-mid}", flush=True)
            return run_chunk(chunk_tag + "a", chunk[:mid]) + run_chunk(chunk_tag + "b", chunk[mid:])

    for bi, (btag, b_rows) in enumerate(batches, 1):
        elapsed = time.time() - t_start
        if elapsed >= MAX_WALL_SEC:
            print(f"[A3 WALL CAP] Stopping cleanly at {elapsed/3600:.2f}h before batch {btag}", flush=True)
            stopped_by_wall = True
            break
        t_b = time.time()
        recs = run_chunk(btag, b_rows)
        dt_b = round(time.time() - t_b, 2)
        b_toks = sum(x["new_tokens"] for x in recs)
        b_eos = sum(1 for x in recs if x["hit_eos"])
        b_trunc = sum(1 for x in recs if x["truncated"])
        b_tps = round(b_toks / max(dt_b, 1e-6), 2)
        # Save atomic batch file
        bp_tmp = BATCH_DIR / f"{btag}.json.tmp"
        bp = BATCH_DIR / f"{btag}.json"
        b_log = {
            "batch_tag": btag,
            "batch_index": bi,
            "total_batches": len(batches),
            "wave": b_rows[0]["a3_wave"],
            "dataset_id": b_rows[0]["dataset_id"],
            "n_prompts": len(recs),
            "runtime_sec": dt_b,
            "out_tokens": b_toks,
            "toks_per_sec": b_tps,
            "n_eos": b_eos,
            "n_truncated": b_trunc,
        }
        bp_tmp.write_text(json.dumps({"log": b_log, "predictions": recs}), encoding="utf-8")
        bp_tmp.replace(bp)
        all_preds.extend(recs)
        batch_logs.append(b_log)

        elapsed_now = time.time() - t_start
        meta = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "RUNNING",
            "stopped_by_wall_cap": False,
            "hardware": hw,
            "model_load_sec": load_sec,
            "bf16_probe": {"has_nan": has_nan, "has_inf": has_inf},
            "mem_after_load": free_mem_info,
            "pilot_results": pilot_results,
            "chosen_batch_size": chosen_bs,
            "n_completed": len(all_preds),
            "n_total_planned": len(manifest) if ALLOW_WAVE3_C1SMOKE else 36,
            "elapsed_sec": round(elapsed_now, 1),
            "batch_logs": batch_logs,
        }
        save_merged(all_preds, meta)
        print(
            f"[A3 BATCH {bi}/{len(batches)}] {btag} n={len(recs)} dt={dt_b}s ({b_tps} tok/s) "
            f"eos={b_eos}/{len(recs)} trunc={b_trunc} | total={len(all_preds)}/{meta['n_total_planned']} "
            f"elapsed={elapsed_now/3600:.2f}h",
            flush=True,
        )

    final_elapsed = round(time.time() - t_start, 1)
    final_meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "STOPPED_WALL_CAP" if stopped_by_wall else "COMPLETE",
        "stopped_by_wall_cap": stopped_by_wall,
        "hardware": hw,
        "model_load_sec": load_sec,
        "bf16_probe": {"has_nan": has_nan, "has_inf": has_inf},
        "mem_after_load": free_mem_info,
        "pilot_results": pilot_results,
        "chosen_batch_size": chosen_bs,
        "n_completed": len(all_preds),
        "n_total_planned": len(manifest) if ALLOW_WAVE3_C1SMOKE else 36,
        "elapsed_sec": final_elapsed,
        "batch_logs": batch_logs,
    }
    save_merged(all_preds, final_meta)
    print(f"[A3 DONE] status={final_meta['status']} n={len(all_preds)} elapsed={final_elapsed/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
