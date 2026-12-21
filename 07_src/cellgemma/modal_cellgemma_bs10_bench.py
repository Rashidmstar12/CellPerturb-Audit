"""Single-batch Modal A100-40GB bs=10 benchmark at max_new_tokens=8192 (Stage B.3 Section 9 / F3).

Measures ACTUAL A100-40GB peak VRAM, sec/pred throughput, and output behavior of batch_size=10
at max_new_tokens=8192 on the exact 5 prespecified diagnostic conditions x {R0, R5} = 10 prompts,
directly comparable to Arm 3 (bs=5, 138.04s/pred).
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

app = modal.App("cellperturb-audit-stage-b3-bs10-bench")
hf_vol = modal.Volume.from_name("cellperturb-hf-cache", create_if_missing=True)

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
        "anndata>=0.11.0",
        "scipy>=1.14.0",
        "pandas>=2.2.0",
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

DIAG_5_SPECS = [
    ("D03_GSE273677::GWAS::ABCC8::CRISPRi", "GWAS", "ABCC8"),
    ("D03_GSE273677::GWAS::ARAP1::CRISPRi", "GWAS", "ARAP1"),
    ("D03_GSE273677::GWAS::CAMK2B::CRISPRi", "GWAS", "CAMK2B"),
    ("D03_GSE273677::RQC::ABCE1::CRISPRi", "RQC", "ABCE1"),
    ("D03_GSE273677::RQC::ASCC1::CRISPRi", "RQC", "ASCC1"),
]


@app.function(image=image, gpu="A100-40GB", volumes={"/hf_cache": hf_vol}, timeout=2400)
def run_bs10_8192_bench(shared_genes, ctrl_gwas_pb, ctrl_rqc_pb, ref_r0, ref_r5) -> dict[str, Any]:
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0_all = time.time()
    props = torch.cuda.get_device_properties(0)
    hw = {
        "gpu_name": str(props.name),
        "vram_gb": round(props.total_memory / 1024**3, 2),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
    }

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=PINNED_REV)
    tokenizer.padding_side = "left"
    eot_id = int(tokenizer.convert_tokens_to_ids("<turn|>"))
    eos_ids = [int(x) for x in [tokenizer.eos_token_id, eot_id] if x is not None and x >= 0]

    t_ld = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=PINNED_REV, device_map="cuda:0", dtype=torch.bfloat16
    ).eval()
    load_sec = round(time.time() - t_ld, 2)

    kg = {k.upper(): v for k, v in json.loads(Path(hf_hub_download(MODEL_ID, "kg_sentences.json", revision=PINNED_REV)).read_text(encoding="utf-8")).items()}
    v_pb = {"GWAS": np.asarray(ctrl_gwas_pb, dtype=np.float32), "RQC": np.asarray(ctrl_rqc_pb, dtype=np.float32)}
    v_refs = {"R0": np.asarray(ref_r0, dtype=np.float32), "R5": np.asarray(ref_r5, dtype=np.float32)}

    jobs = []
    for cid, lib, gene in DIAG_5_SPECS:
        for rlvl in ("R0", "R5"):
            ctrl = v_pb[lib]
            base = np.maximum(0.0, ctrl + v_refs[rlvl])
            src_g = [shared_genes[i] for i in np.argsort(ctrl)[::-1] if ctrl[i] > 0][:1000]
            mean_g = [shared_genes[i] for i in np.argsort(base)[::-1] if base[i] > 0][:1000]
            p = f"{PREAMBLE}\n\nGene knockdown: {kg[gene].strip()}\n\nSource: {' '.join(src_g)}\n\nMean Global prediction: {' '.join(mean_g)}\nTarget: "
            jobs.append({"condition_id": cid, "library": lib, "perturbation_gene": gene, "reference_level": rlvl, "prompt": p})

    wrapped = [f"<bos><|turn>user\n{j['prompt']}<turn|>\n<|turn>model\n" for j in jobs]
    inp = tokenizer(wrapped, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    pad_len = int(inp["input_ids"].shape[1])
    true_lens = [int(m.sum().item()) for m in inp["attention_mask"]]

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.reset_peak_memory_stats(0)
    t_gen = time.time()
    oom_err = None
    preds = []
    try:
        with torch.no_grad():
            out_ids = model.generate(
                **inp, max_new_tokens=8192, do_sample=True, temperature=0.7,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=eos_ids,
            )
        b_dt = round(time.time() - t_gen, 2)
        peak_gb = round(torch.cuda.max_memory_allocated(0) / 1024**3, 3)
        for i, item in enumerate(jobs):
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
            preds.append({
                "condition_id": item["condition_id"], "library": item["library"],
                "perturbation_gene": item["perturbation_gene"], "reference_level": item["reference_level"],
                "input_tokens": true_lens[i], "padded_seq_len": pad_len,
                "new_tokens": len(gen_trim), "max_new_tokens": 8192,
                "hit_eos": hit_eos, "truncated": bool(len(gen_trim) >= 8192 and not hit_eos),
                "batch_size": 10, "batch_runtime_seconds": b_dt,
                "effective_seconds_per_pred": round(b_dt / 10.0, 2),
                "peak_vram_gb": peak_gb, "temperature": 0.7, "seed": 42,
                "prompt_sha256": hashlib.sha256(item["prompt"].encode("utf-8")).hexdigest(),
                "raw_text": txt,
            })
        status = "COMPLETE"
        print(f"[BS10-8192] COMPLETE: batch_dt={b_dt}s ({b_dt/10:.2f}s/pred) peak_vram={peak_gb}GB eos={sum(r['hit_eos'] for r in preds)}/10")
    except Exception as e:
        b_dt = round(time.time() - t_gen, 2)
        peak_gb = round(torch.cuda.max_memory_allocated(0) / 1024**3, 3)
        oom_err = f"{type(e).__name__}: {e}"
        status = "FAILED"
        print(f"[BS10-8192] FAILED: {oom_err} (peak_vram={peak_gb}GB)")

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "Stage_B3_BS10_8192_Benchmark",
        "status": status,
        "error": oom_err,
        "hardware": hw,
        "load_seconds": load_sec,
        "batch_size": 10,
        "max_new_tokens": 8192,
        "padded_seq_len": pad_len,
        "batch_runtime_seconds": b_dt,
        "effective_seconds_per_pred": round(b_dt / 10.0, 2),
        "peak_vram_gb": peak_gb,
        "total_elapsed_seconds": round(time.time() - t0_all, 2),
        "predictions": preds,
    }
    Path("/hf_cache/stage_b3_bs10_8192_bench.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    hf_vol.commit()
    return payload


@app.local_entrypoint()
def main():
    import numpy as np

    root = Path(__file__).resolve().parents[2]
    refs = np.load(root / "05_references" / "pilot_references_gse273677.npz", allow_pickle=True)
    res = run_bs10_8192_bench.remote(
        [str(g) for g in refs["genes"].tolist()],
        refs["ctrl_GWAS"].astype(float).tolist(),
        refs["ctrl_RQC"].astype(float).tolist(),
        refs["ref_R0_external_crispri_mean"].astype(float).tolist(),
        refs["ref_R5_target_dev_mean"].astype(float).tolist(),
    )
    out_p = root / "08_predictions" / "raw" / "stage_b3_bs10_8192_bench.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_p} | status={res['status']} | eff_s={res['effective_seconds_per_pred']} | vram={res['peak_vram_gb']}GB")
