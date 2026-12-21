"""Fast Batched Modal A100-40GB runner for CellPerturb-Audit CellGemma Validation & Pilot (Steps G01-G05).
STRICT LEAKAGE GUARD: Only leakage-free prompt JSON (zero observed outcomes) is passed to Modal.
Reuses cached HF weights from Modal Volume `cellperturb-hf-cache` (~8s load time!).
Uses left-padded batched generation on A100-40GB (1.55 TB/s HBM2e, native BF16) for ~10-15x speedup over serial L4.
Supports:
  --mode g01_g04 : Official CellGemma repro (BF16 vs FP16 vs 4-bit NF4) + 5-condition GSE273677 pilot (R0 & R5)
  --mode g05_25  : Full 25-condition GSE273677 pilot (50 generations: R0 + R5) in batched native GPU BF16
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

MODEL_ID = "google/cellgemma-e4b"
PINNED_REV = "6212145e0131d3744171739ea5232afc6aaa7c76"

app = modal.App("cellperturb-audit-cellgemma-a100")
hf_vol = modal.Volume.from_name("cellperturb-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.6.0",
        "transformers>=5.18.0",
        "accelerate>=1.5.0",
        "safetensors>=0.5.0",
        "huggingface_hub>=0.30.0",
        "bitsandbytes>=0.45.0",
        "sentencepiece",
        "numpy>=2.0.0",
    )
    .env({
        "HF_HOME": "/hf_cache",
        "HF_HUB_CACHE": "/hf_cache/hub",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
)

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def _parse_tokens(text: str, valid_set: set[str]):
    toks = text.split()
    seen_u, up, dup_u = set(), [], 0
    seen_d, dn, dup_d = set(), [], 0
    inv, oov = 0, 0
    for t in toks:
        if t.startswith("+"):
            g = t[1:].upper()
            if g in valid_set:
                if g in seen_u: dup_u += 1
                else: seen_u.add(g); up.append(g)
            else: oov += 1
        elif t.startswith("-"):
            g = t[1:].upper()
            if g in valid_set:
                if g in seen_d: dup_d += 1
                else: seen_d.add(g); dn.append(g)
            else: oov += 1
        else:
            inv += 1
    return up, dn, inv, dup_u + dup_d, oov


@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/hf_cache": hf_vol},
    timeout=3600,
)
def run_g01_g04_a100(pilot_5_prompts: list[dict[str, Any]], shared_genes: list[str]) -> dict[str, Any]:
    import gc
    import numpy as np
    import safetensors.torch
    import torch
    from torch import nn
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    for item in pilot_5_prompts:
        for bad_k in ("observed_delta", "obs_delta", "pert_expr", "true_delta"):
            assert bad_k not in item, f"LEAKAGE STOP: {bad_k}"

    gpu_props = torch.cuda.get_device_properties(0)
    hw_info = {
        "gpu_name": gpu_props.name,
        "vram_gb": round(gpu_props.total_memory / 1024**3, 2),
        "compute_capability": [gpu_props.major, gpu_props.minor],
        "bf16_native_supported": bool(gpu_props.major >= 8),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
    }
    print("Modal GPU hardware:", json.dumps(hw_info))

    class ExpressionDecoder(nn.Module):
        def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
            super().__init__()
            self.input_dim = input_dim
            self.max_exp_arg = max_exp_arg
            self.bn0 = nn.BatchNorm1d(input_dim + 1)
            layers, d = [self.bn0], input_dim + 1
            for h in hidden_dims:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

        def forward(self, features, control_expression):
            eps, ctrl = 1e-6, control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x > 0, x, neg_delta) + eps

    def load_hf_json(fn: str):
        return json.loads(Path(hf_hub_download(MODEL_ID, fn, revision=PINNED_REV)).read_text(encoding="utf-8"))

    def load_decoder(name: str):
        cfg = load_hf_json(f"decoders/{name}/config.json")
        dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
        dec.load_state_dict(safetensors.torch.load_file(hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors", revision=PINNED_REV)))
        md = {k.upper(): float(v) for k, v in load_hf_json(f"decoders/{name}/mean_delta_global.json").items()}
        return dec.eval(), md

    def load_ctrl(controls_all: dict, ds: str, idx: int, md: dict):
        c = controls_all[ds]
        genes = [g.upper() for g in c["genes"]]
        expr = np.array(c["cells"][idx]["expression"], dtype=np.float32)
        base = np.maximum(0.0, expr + np.array([md[g] for g in genes], dtype=np.float32))
        return genes, expr, base

    def top_g(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
        return " ".join([genes[i] for i in np.argsort(v)[::-1] if v[i] > 0][:k])

    def build_p(pert_txt: str, genes: list[str], ctrl: np.ndarray, base: np.ndarray) -> str:
        return f"{PREAMBLE}\n\n{pert_txt}\n\nSource: {top_g(ctrl, genes)}\n\nMean Global prediction: {top_g(base, genes)}\nTarget: "

    def reconstruct(up: list[str], dn: list[str], genes: list[str], ctrl: np.ndarray, base: np.ndarray, dec: nn.Module):
        g2i = {g: i for i, g in enumerate(genes)}
        res = np.zeros_like(base)
        if up or dn:
            task_oh = [0.0] * 7 + [1.0]
            feats, cvals, idxs = [], [], []
            for is_up, glist in ((1.0, up), (0.0, dn)):
                for rank, g in enumerate(glist):
                    idx = g2i[g]
                    feats.append([is_up, float(rank), float(len(up)), float(len(dn))] + task_oh)
                    cvals.append(base[idx])
                    idxs.append(idx)
            with torch.no_grad():
                deltas = dec(torch.tensor(feats, dtype=torch.float32), torch.tensor(cvals, dtype=torch.float32))
            res[idxs] = deltas.numpy().flatten()
        pe = base + res
        return pe, pe - ctrl

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=PINNED_REV)
    tokenizer.padding_side = "left"
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids = [x for x in [tokenizer.eos_token_id, eot_id] if x is not None and x >= 0]

    controls_all = load_hf_json("controls_sample.json")
    kg = load_hf_json("kg_sentences.json")
    dec_k562, md_k562 = load_decoder("k562")
    dec_tahoe, md_tahoe = load_decoder("tahoe")
    g_k562, ctrl_k562, base_k562 = load_ctrl(controls_all, "k562", 0, md_k562)
    g_tahoe, ctrl_tahoe, base_tahoe = load_ctrl(controls_all, "tahoe", 0, md_tahoe)

    official_greedy = [
        {"case_id": "official_k562_MYC_greedy", "dataset": "k562", "pert": "MYC",
         "prompt": build_p(f"Gene knockdown: {kg['MYC'].strip()}", g_k562, ctrl_k562, base_k562),
         "genes": g_k562, "ctrl": ctrl_k562, "base": base_k562, "dec": dec_k562},
    ]
    official_sampled = [
        {"case_id": "official_k562_MYC_seed42", "dataset": "k562", "pert": "MYC",
         "prompt": build_p(f"Gene knockdown: {kg['MYC'].strip()}", g_k562, ctrl_k562, base_k562),
         "genes": g_k562, "ctrl": ctrl_k562, "base": base_k562, "dec": dec_k562},
        {"case_id": "official_k562_DNMT1_seed42", "dataset": "k562", "pert": "DNMT1",
         "prompt": build_p(f"Gene knockdown: {kg['DNMT1'].strip()}", g_k562, ctrl_k562, base_k562),
         "genes": g_k562, "ctrl": ctrl_k562, "base": base_k562, "dec": dec_k562},
        {"case_id": "official_tahoe_Panobinostat_seed42", "dataset": "tahoe", "pert": "Panobinostat",
         "prompt": build_p("Drug name: Panobinostat\nDrug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\nConcentration: 0.5 uM", g_tahoe, ctrl_tahoe, base_tahoe),
         "genes": g_tahoe, "ctrl": ctrl_tahoe, "base": base_tahoe, "dec": dec_tahoe},
    ]

    shared_gene_set = set(shared_genes)

    def run_batch(model, prompts_list: list[str], temp: float, seed: int, max_tok: int = 4096):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        wrapped = [f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n" for p in prompts_list]
        inp = tokenizer(wrapped, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        pad_len = int(inp["input_ids"].shape[1])
        true_in_lens = [int(m.sum().item()) for m in inp["attention_mask"]]
        t0 = time.time()
        gkw = {"max_new_tokens": max_tok, "pad_token_id": tokenizer.pad_token_id, "eos_token_id": eos_ids}
        if temp > 0:
            gkw["do_sample"] = True
            gkw["temperature"] = temp
        else:
            gkw["do_sample"] = False
        with torch.no_grad():
            out_ids = model.generate(**inp, **gkw)
        dt = time.time() - t0
        peak_gb = round(torch.cuda.max_memory_allocated(0) / 1024**3, 3)

        results_b = []
        for i in range(len(prompts_list)):
            gen = out_ids[i, pad_len:].tolist()
            # Trim after first eos_id or pad_token_id
            hit_eos = False
            cut = len(gen)
            for j, tid in enumerate(gen):
                if tid in eos_ids:
                    hit_eos = True
                    cut = j + 1
                    break
                if tid == tokenizer.pad_token_id:
                    cut = j
                    break
            gen_trim = gen[:cut]
            n_new = len(gen_trim)
            txt = tokenizer.decode(gen_trim, skip_special_tokens=True).strip()
            results_b.append((true_in_lens[i], n_new, hit_eos, round(dt, 2), round(dt / len(prompts_list), 2), peak_gb, txt))
        return results_b

    def run_suite(prec_name: str, load_kwargs: dict, do_sampled_off: bool, ext_prompts: list[dict]) -> dict:
        print(f"\n=== Modal A100-40GB Suite: {prec_name} ===")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        t_ld = time.time()
        cfg_out = {"precision": prec_name, "status": "INIT", "official_cases": [], "external_pilot_cases": []}
        try:
            model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=PINNED_REV, **load_kwargs).eval()
            cfg_out["load_seconds"] = round(time.time() - t_ld, 2)
            cfg_out["load_vram_gb"] = round(torch.cuda.memory_allocated(0) / 1024**3, 3)
            print(f"Loaded {prec_name} in {cfg_out['load_seconds']}s | VRAM={cfg_out['load_vram_gb']} GB")

            # Forward NaN/Inf check
            probe = tokenizer(f"<bos><|turn>user\n{official_greedy[0]['prompt'][:500]}<turn|>\n<|turn>model\n", return_tensors="pt", add_special_tokens=False).to("cuda")
            with torch.no_grad():
                logits = model(input_ids=probe["input_ids"]).logits
            has_nan = bool(torch.isnan(logits).any().item())
            has_inf = bool(torch.isinf(logits).any().item())
            cfg_out["forward_has_nan"] = has_nan
            cfg_out["forward_has_inf"] = has_inf
            if has_nan or has_inf:
                cfg_out["status"] = "NUMERIC_INSTABILITY"
                print(f"[!] {prec_name} NUMERIC_INSTABILITY: nan={has_nan}, inf={has_inf}")
                del model; gc.collect(); torch.cuda.empty_cache()
                return cfg_out

            # 1. Greedy MYC official (exact comparison against Kaggle CPU BF16 reference!)
            b_res = run_batch(model, [official_greedy[0]["prompt"]], temp=0.0, seed=42, max_tok=4096)
            for tc, (in_l, n_new, eos, b_dt, eff_dt, pgb, txt) in zip(official_greedy, b_res):
                up, dn, inv, dup, oov = _parse_tokens(txt, set(tc["genes"]))
                pe, plfc = reconstruct(up, dn, tc["genes"], tc["ctrl"], tc["base"], tc["dec"])
                cfg_out["official_cases"].append({
                    "case_id": tc["case_id"], "dataset": tc["dataset"], "perturbation": tc["pert"],
                    "input_tokens": in_l, "new_tokens": n_new, "hit_eos": eos,
                    "truncated": bool(n_new >= 4096 and not eos),
                    "batch_runtime_seconds": b_dt, "effective_seconds_per_pred": eff_dt,
                    "tokens_per_sec_single": round(n_new / max(b_dt, 1e-6), 2),
                    "peak_vram_gb": pgb, "n_up_valid": len(up), "n_down_valid": len(dn),
                    "n_invalid_tokens": inv, "n_duplicate_tokens": dup, "n_oov_tokens": oov,
                    "pred_up": up, "pred_down": dn,
                    "decoder_has_nan": bool(np.isnan(pe).any()),
                    "decoder_lfc_min": round(float(np.min(plfc)), 4),
                    "decoder_lfc_max": round(float(np.max(plfc)), 4),
                    "raw_text_prefix": txt[:350],
                })
                print(f"  [OFFICIAL] {tc['case_id']}: new={n_new} eos={eos} {b_dt}s ({round(n_new/max(b_dt,1e-6),2)} tok/s) vram={pgb}GB up={len(up)} dn={len(dn)} dup={dup} inv={inv}")

            # 2. Batched sampled official cases (MYC, DNMT1, Panobinostat all in ONE batch of 3!)
            if do_sampled_off:
                b_res2 = run_batch(model, [c["prompt"] for c in official_sampled], temp=0.7, seed=42, max_tok=4096)
                for tc, (in_l, n_new, eos, b_dt, eff_dt, pgb, txt) in zip(official_sampled, b_res2):
                    up, dn, inv, dup, oov = _parse_tokens(txt, set(tc["genes"]))
                    pe, plfc = reconstruct(up, dn, tc["genes"], tc["ctrl"], tc["base"], tc["dec"])
                    cfg_out["official_cases"].append({
                        "case_id": tc["case_id"], "dataset": tc["dataset"], "perturbation": tc["pert"],
                        "input_tokens": in_l, "new_tokens": n_new, "hit_eos": eos,
                        "truncated": bool(n_new >= 4096 and not eos),
                        "batch_runtime_seconds": b_dt, "effective_seconds_per_pred": eff_dt,
                        "tokens_per_sec_effective": round(n_new / max(eff_dt, 1e-6), 2),
                        "peak_vram_gb": pgb, "n_up_valid": len(up), "n_down_valid": len(dn),
                        "n_invalid_tokens": inv, "n_duplicate_tokens": dup, "n_oov_tokens": oov,
                        "pred_up": up, "pred_down": dn,
                        "decoder_has_nan": bool(np.isnan(pe).any()),
                        "decoder_lfc_min": round(float(np.min(plfc)), 4),
                        "decoder_lfc_max": round(float(np.max(plfc)), 4),
                        "raw_text_prefix": txt[:350],
                    })
                    print(f"  [OFFICIAL-B3] {tc['case_id']}: new={n_new} eos={eos} batch={b_dt}s eff={eff_dt}s up={len(up)} dn={len(dn)} dup={dup} inv={inv}")

            # 3. Batched external 5-condition GSE273677 pilot (chunks of 5 -> 2 batches for 10 prompts!)
            bs = 5
            for start in range(0, len(ext_prompts), bs):
                chunk = ext_prompts[start : start + bs]
                b_ext = run_batch(model, [c["prompt"] for c in chunk], temp=0.7, seed=42, max_tok=4096)
                for item, (in_l, n_new, eos, b_dt, eff_dt, pgb, txt) in zip(chunk, b_ext):
                    up, dn, inv, dup, oov = _parse_tokens(txt, shared_gene_set)
                    cfg_out["external_pilot_cases"].append({
                        "condition_id": item["condition_id"], "perturbation_gene": item["perturbation_gene"],
                        "library": item["library"], "reference_level": item["reference_level"],
                        "reference_type": item["reference_type"], "precision": prec_name, "random_seed": 42,
                        "input_tokens": in_l, "new_tokens": n_new, "hit_eos": eos,
                        "truncated": bool(n_new >= 4096 and not eos),
                        "batch_runtime_seconds": b_dt, "effective_seconds_per_pred": eff_dt,
                        "peak_vram_gb": pgb, "n_up_valid": len(up), "n_down_valid": len(dn),
                        "n_invalid_tokens": inv, "n_duplicate_tokens": dup, "n_oov_tokens": oov,
                        "pred_up_genes": up, "pred_down_genes": dn, "raw_text": txt,
                        "prediction_status": "COMPLETE",
                    })
                    print(f"  [EXT] {item['perturbation_gene']} ({item['reference_type']}): new={n_new} eos={eos} eff={eff_dt}s up={len(up)} dn={len(dn)} dup={dup} inv={inv}")

            cfg_out["status"] = "COMPLETE"
            del model; gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            import traceback
            cfg_out["status"] = "FAILED"
            cfg_out["error"] = f"{type(e).__name__}: {e}"
            cfg_out["traceback"] = traceback.format_exc()
            print(f"[FAIL] {prec_name}: {cfg_out['error']}")
        return cfg_out

    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID, "pinned_revision": PINNED_REV, "hardware": hw_info,
        "suites": [],
    }
    # 1. Native GPU BF16 (full official + 5 conditions x R0/R5 = 10 external prompts)
    results["suites"].append(run_suite("gpu_bfloat16_native_A100", {"device_map": "cuda:0", "dtype": torch.bfloat16}, True, pilot_5_prompts))
    # 2. GPU FP16 (tests FP16 numerical stability / overflow on Gemma 4 E4B!)
    results["suites"].append(run_suite("gpu_float16_A100", {"device_map": "cuda:0", "dtype": torch.float16}, False, []))
    # 3. GPU 4-bit NF4 (tests quantization accuracy drift on greedy MYC + 4 external prompts!)
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    results["suites"].append(run_suite("gpu_nf4_4bit_A100", {"device_map": "cuda:0", "quantization_config": bnb_cfg}, False, pilot_5_prompts[:4]))

    Path("/hf_cache/g01_g04_a100_backup.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    hf_vol.commit()
    return results


@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/hf_cache": hf_vol},
    timeout=3600,
)
def run_g05_batch_a100(prompts: list[dict[str, Any]], shared_genes: list[str], batch_size: int = 5) -> dict[str, Any]:
    """Step G05: Batched native GPU BF16 inference across all 25 GSE273677 pilot conditions (R0 & R5 = 50 prompts)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    for item in prompts:
        for bad_k in ("observed_delta", "obs_delta", "pert_expr", "true_delta"):
            assert bad_k not in item, f"LEAKAGE STOP: {bad_k}"

    t_ld = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=PINNED_REV)
    tokenizer.padding_side = "left"
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids = [x for x in [tokenizer.eos_token_id, eot_id] if x is not None and x >= 0]
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=PINNED_REV, device_map="cuda:0", dtype=torch.bfloat16).eval()
    load_sec = round(time.time() - t_ld, 2)
    shared_set = set(shared_genes)
    torch.cuda.reset_peak_memory_stats(0)

    preds = []
    t_loop = time.time()
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        torch.manual_seed(42 + start)
        torch.cuda.manual_seed_all(42 + start)
        wrapped = [f"<bos><|turn>user\n{c['prompt']}<turn|>\n<|turn>model\n" for c in chunk]
        inp = tokenizer(wrapped, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        pad_len = int(inp["input_ids"].shape[1])
        true_lens = [int(m.sum().item()) for m in inp["attention_mask"]]
        t0 = time.time()
        with torch.no_grad():
            out_ids = model.generate(
                **inp, max_new_tokens=4096, do_sample=True, temperature=0.7,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=eos_ids,
            )
        b_dt = round(time.time() - t0, 2)
        eff_dt = round(b_dt / len(chunk), 2)
        peak_gb = round(torch.cuda.max_memory_allocated(0) / 1024**3, 3)

        for i, item in enumerate(chunk):
            gen = out_ids[i, pad_len:].tolist()
            hit_eos, cut = False, len(gen)
            for j, tid in enumerate(gen):
                if tid in eos_ids:
                    hit_eos, cut = True, j + 1
                    break
                if tid == tokenizer.pad_token_id:
                    cut = j
                    break
            gen_trim = gen[:cut]
            txt = tokenizer.decode(gen_trim, skip_special_tokens=True).strip()
            up, dn, inv, dup, oov = _parse_tokens(txt, shared_set)
            preds.append({
                "prediction_id": f"cg_a100_g05_{start+i:04d}",
                "run_id": "modal_a100_g05_gse273677_pilot25_bf16",
                "model_name": "CellGemma", "model_revision": PINNED_REV,
                "dataset_id": item["dataset_id"],
                "evaluation_track": "Track_A" if item["reference_level"] == "R0" else "Track_B",
                "split_id": "S5_pilot", "condition_id": item["condition_id"],
                "perturbation_gene": item["perturbation_gene"], "library": item["library"],
                "reference_level": item["reference_level"], "reference_type": item["reference_type"],
                "random_seed": 42 + start, "precision": "gpu_bfloat16_native_A100",
                "input_tokens": true_lens[i], "new_tokens": len(gen_trim), "max_new_tokens": 4096,
                "hit_eos": hit_eos, "truncated": bool(len(gen_trim) >= 4096 and not hit_eos),
                "batch_runtime_seconds": b_dt, "runtime_seconds": eff_dt,
                "tokens_per_sec_effective": round(len(gen_trim) / max(eff_dt, 1e-6), 2),
                "peak_vram_gb": peak_gb, "n_up_valid": len(up), "n_down_valid": len(dn),
                "n_invalid_tokens": inv, "n_duplicate_tokens": dup, "n_oov_tokens": oov,
                "pred_up_genes": up, "pred_down_genes": dn, "raw_text": txt,
                "prediction_status": "COMPLETE",
            })
        print(f"[G05 Batch {start+len(chunk)}/{len(prompts)}] batch={b_dt}s ({eff_dt}s/pred) vram={peak_gb}GB")
        # Incremental crash-safe checkpoint on Modal Volume after every batch
        Path("/hf_cache/g05_a100_pilot25_backup.json").write_text(
            json.dumps({
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_revision": PINNED_REV, "gpu": "A100-40GB", "batch_size": batch_size,
                "load_seconds": load_sec, "total_loop_seconds": round(time.time() - t_loop, 2),
                "mean_seconds_per_prediction": round((time.time() - t_loop) / max(len(preds), 1), 2),
                "n_predictions": len(preds), "predictions": preds,
            }, indent=2),
            encoding="utf-8",
        )
        hf_vol.commit()

    # 2-prompt greedy (temp=0.0) sensitivity check (1 GWAS + 1 RQC under R5) to isolate sampling vs OOD non-termination!
    greedy_checks = []
    g_targets = [p for p in prompts if p["reference_type"] == "R5_target_dev_mean" and p["perturbation_gene"] in ("ABCC8", "ABCE1")]
    if g_targets:
        wrapped_g = [f"<bos><|turn>user\n{c['prompt']}<turn|>\n<|turn>model\n" for c in g_targets]
        inp_g = tokenizer(wrapped_g, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        pad_g = int(inp_g["input_ids"].shape[1])
        t0_g = time.time()
        with torch.no_grad():
            out_g = model.generate(
                **inp_g, max_new_tokens=4096, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=eos_ids,
            )
        dt_g = round(time.time() - t0_g, 2)
        for i, item in enumerate(g_targets):
            gen = out_g[i, pad_g:].tolist()
            hit_eos, cut = False, len(gen)
            for j, tid in enumerate(gen):
                if tid in eos_ids:
                    hit_eos, cut = True, j + 1
                    break
                if tid == tokenizer.pad_token_id:
                    cut = j
                    break
            txt = tokenizer.decode(gen[:cut], skip_special_tokens=True).strip()
            up, dn, inv, dup, oov = _parse_tokens(txt, shared_set)
            greedy_checks.append({
                "condition_id": item["condition_id"], "perturbation_gene": item["perturbation_gene"],
                "library": item["library"], "reference_type": item["reference_type"], "temperature": 0.0,
                "new_tokens": len(gen[:cut]), "hit_eos": hit_eos, "truncated": bool(len(gen[:cut]) >= 4096 and not hit_eos),
                "batch_runtime_seconds": dt_g, "n_up_valid": len(up), "n_down_valid": len(dn),
                "n_invalid_tokens": inv, "n_duplicate_tokens": dup, "pred_up_genes": up, "pred_down_genes": dn,
            })
            print(f"[G05 Greedy Check] {item['perturbation_gene']} ({item['library']}): new={len(gen[:cut])} eos={hit_eos} up={len(up)} dn={len(dn)} dup={dup} inv={inv}")

    res = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_revision": PINNED_REV, "gpu": "A100-40GB", "batch_size": batch_size,
        "load_seconds": load_sec, "total_loop_seconds": round(time.time() - t_loop, 2),
        "mean_seconds_per_prediction": round((time.time() - t_loop) / max(len(preds), 1), 2),
        "n_predictions": len(preds), "predictions": preds,
        "greedy_sensitivity_checks": greedy_checks,
    }
    Path("/hf_cache/g05_a100_pilot25_backup.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    hf_vol.commit()
    return res


@app.local_entrypoint()
def main(mode: str = "g01_g04"):
    root = Path(__file__).resolve().parents[2]
    bundle = json.loads((root / "05_references" / "pilot_prompts_gse273677.json").read_text(encoding="utf-8"))
    shared_genes = bundle["genes"]
    r0_r5 = [p for p in bundle["prompts"] if p["reference_type"] in ("R0_external_crispri_mean", "R5_target_dev_mean")]

    out_dir = root / "08_predictions" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "g01_g04":
        first5 = []
        for p in r0_r5:
            if p["condition_id"] not in first5:
                first5.append(p["condition_id"])
            if len(first5) == 5:
                break
        pilot_5 = [p for p in r0_r5 if p["condition_id"] in first5]
        print(f"Launching batched A100-40GB G01-G04 ({len(pilot_5)} external prompts)...")
        res = run_g01_g04_a100.remote(pilot_5, shared_genes)
        out_path = out_dir / "modal_cellgemma_g01_g04_report.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved {out_path}")
    elif mode == "g05_25":
        print(f"Launching batched A100-40GB G05 full 25-condition pilot ({len(r0_r5)} prompts, batch_size=10)...")
        res = run_g05_batch_a100.remote(r0_r5, shared_genes, 10)
        out_path = out_dir / "modal_cellgemma_g05_pilot25_raw.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        jsonl_path = out_dir / "cellgemma_pilot_raw_predictions.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for rec in res["predictions"]:
                f.write(json.dumps(rec) + "\n")
        print(f"Saved {out_path} and {jsonl_path} ({len(res['predictions'])} predictions)")
