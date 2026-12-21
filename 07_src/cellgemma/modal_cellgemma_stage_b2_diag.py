"""Modal A100-40GB Checkpointed Parallel Diagnostic Runner for CellPerturb-Audit Stage B.2 (C01, C02, A1-A7).

Directly resolves critical methodological confounds BEFORE Protocol v1.2 lock or Stage C:
  - Worker 1 (--mode w1_parity_myc):
      * Arm 2 (Serial bs=1 vs Batched bs=4, left-padded, greedy temp=0.0, max_tok=2048)
      * MYC Greedy 4096 vs 8192 Root-Cause Probe (tests max_new_tokens=4096 vs 8192 AND clean GenerationConfig)
      * Saves tokenizer/gen_config/source_overlap audit AND stage_b2_10_real_ntc_cells.npz
  - Worker 2 (--mode w2_official8192):
      * Arm 1 Official In-Distribution Controls at max_new_tokens=8192 (serial bs=1, temp=0.7):
        k562 MYC, k562 DNMT1, tahoe Panobinostat
  - Worker 3 (--mode w3_pb8192_sc0samp):
      * Arm 3 External Pseudobulk at max_new_tokens=8192 (5 conditions x {R0, R5} = 10 prompts, bs=5, temp=0.7)
      * Arm 5b External Real Single-Cell #0 at max_new_tokens=8192 (5 conditions x {R0, R5} = 10 prompts, bs=5, temp=0.7)
  - Worker 4 (--mode w4_sc0_greedy8192):
      * Arm 5a External Real Single-Cell #0 Greedy (temp=0.0, serial bs=1, max_new_tokens=8192, 5 conditions x R5)
  - Worker 5 (--mode part2_5cells --half 0|1|2 --batch-size N):
      * Arm 4 Full 5 conditions x 5 real individual EndoC-betaH1 NTC cells x {R0, R5} = 50 prompts at max_new_tokens=8192
        (supports --half 1 for first 25 prompts and --half 2 for last 25 prompts in parallel!)
  - Merge (--mode merge):
      * Combines all completed local/volume worker JSONs into unified stage_b2_part1_diag.json & stage_b2_arm4_5cells_8192.json.

Every worker writes crash-safe JSON checkpoints + hf_vol.commit() after EVERY single prompt or batch.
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

app = modal.App("cellperturb-audit-stage-b2-diag")
hf_vol = modal.Volume.from_name("cellperturb-hf-cache", create_if_missing=True)
comp_vol = modal.Volume.from_name("cellperturb-comparators-cache", create_if_missing=True)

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

# Pre-specified, outcome-blind 5 diagnostic conditions: first 3 alphabetical GWAS + first 2 alphabetical RQC
DIAG_5_SPECS = [
    ("D03_GSE273677::GWAS::ABCC8::CRISPRi", "GWAS", "ABCC8"),
    ("D03_GSE273677::GWAS::ARAP1::CRISPRi", "GWAS", "ARAP1"),
    ("D03_GSE273677::GWAS::CAMK2B::CRISPRi", "GWAS", "CAMK2B"),
    ("D03_GSE273677::RQC::ABCE1::CRISPRi", "RQC", "ABCE1"),
    ("D03_GSE273677::RQC::ASCC1::CRISPRi", "RQC", "ASCC1"),
]


def _canonical_quick_audit(raw_text: str, valid_set: set[str]) -> dict[str, Any]:
    """Emission-order-preserving canonical audit matching canonical_parser.py."""
    raw_toks = raw_text.split() if raw_text else []
    first_sign: dict[str, int] = {}
    all_signs: dict[str, set[int]] = {}
    n_same_dup, n_oov, n_bare, n_inv = 0, 0, 0, 0
    for tok in raw_toks:
        if tok in ("+", "-"):
            n_bare += 1
        elif len(tok) >= 2 and tok[0] in ("+", "-"):
            sgn = +1 if tok[0] == "+" else -1
            g = tok[1:].upper()
            if g not in valid_set:
                n_oov += 1
            elif g not in first_sign:
                first_sign[g] = sgn
                all_signs[g] = {sgn}
            else:
                if sgn in all_signs[g]:
                    n_same_dup += 1
                else:
                    all_signs[g].add(sgn)
        else:
            n_inv += 1
    n_contra = sum(1 for sgns in all_signs.values() if len(sgns) > 1)
    n_up = sum(1 for s in first_sign.values() if s > 0)
    n_dn = sum(1 for s in first_sign.values() if s < 0)
    return {
        "n_up_resolved": n_up,
        "n_down_resolved": n_dn,
        "n_same_sign_duplicates": n_same_dup,
        "n_cross_sign_contradictions": n_contra,
        "n_oov_signed_tokens": n_oov,
        "n_bare_sign_tokens": n_bare,
        "n_invalid_nonsigned_tokens": n_inv,
    }


def _build_top_genes_str(vec, genes: list[str], k: int = 1000) -> str:
    import numpy as np
    order = np.argsort(vec)[::-1]
    return " ".join([genes[i] for i in order if vec[i] > 0][:k])


def _build_prompt(kg_sentence: str, genes: list[str], ctrl_vec, ref_delta) -> tuple[str, list[str], int]:
    import numpy as np
    base = np.maximum(0.0, ctrl_vec + ref_delta)
    src_genes = [genes[i] for i in np.argsort(ctrl_vec)[::-1] if ctrl_vec[i] > 0][:1000]
    mean_genes = [genes[i] for i in np.argsort(base)[::-1] if base[i] > 0][:1000]
    prompt = (
        f"{PREAMBLE}\n\nGene knockdown: {kg_sentence.strip()}\n\n"
        f"Source: {' '.join(src_genes)}\n\n"
        f"Mean Global prediction: {' '.join(mean_genes)}\n"
        "Target: "
    )
    return prompt, src_genes, int(np.sum(ctrl_vec > 0))


def _extract_5_real_ntc_cells_per_lib(shared_genes: list[str]) -> dict[str, list[dict[str, Any]]]:
    """Select 5 real individual QC-passing EndoC-bH1 NTC cells per library from comp_vol controls-only .h5ad."""
    import anndata as ad
    import numpy as np

    ctrl_dir = Path("/comp_cache/gse273677_controls_only")
    rng = np.random.default_rng(20261203)
    out: dict[str, list[dict[str, Any]]] = {}

    for lib in ("GWAS", "RQC"):
        ad_log = ad.read_h5ad(ctrl_dir / f"EndoC_bH1_{lib}_log1p.h5ad")
        ad_raw = ad.read_h5ad(ctrl_dir / f"EndoC_bH1_{lib}_raw.h5ad")
        assert (ad_log.obs["gene"] == "non-targeting").all(), "LEAKAGE GUARD FAILED"

        vmap = {str(g).upper(): i for i, g in enumerate(ad_log.var_names)}
        idx_map = np.array([vmap[g] for g in shared_genes], dtype=int)
        X_log = ad_log.X[:, idx_map]
        X_raw = ad_raw.X[:, idx_map]
        X_log_d = X_log.toarray() if hasattr(X_log, "toarray") else np.asarray(X_log)
        X_raw_d = X_raw.toarray() if hasattr(X_raw, "toarray") else np.asarray(X_raw)

        n_det = (X_log_d > 0).sum(axis=1)
        tot_umi = X_raw_d.sum(axis=1)
        eligible = np.where(n_det >= 1000)[0]
        if len(eligible) < 5:
            eligible = np.argsort(n_det)[::-1][: max(5, len(n_det))]
        chosen = np.sort(rng.choice(eligible, size=5, replace=False))
        cells_list = []
        for rank_c, ci in enumerate(chosen):
            cells_list.append({
                "cell_slot": rank_c,
                "barcode": str(ad_log.obs_names[ci]),
                "gem_group": str(ad_log.obs["gem_group"].iloc[ci]),
                "n_detected_kg_genes": int(n_det[ci]),
                "total_kg_umi": float(tot_umi[ci]),
                "expr_log1p": X_log_d[ci].astype(np.float32),
            })
        out[lib] = cells_list
        print(f"Selected 5 real NTC cells for {lib}: n_det={[c['n_detected_kg_genes'] for c in cells_list]}, umi={[int(c['total_kg_umi']) for c in cells_list]}")
    return out


def _init_model_and_assets():
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    props = torch.cuda.get_device_properties(0)
    hw = {
        "gpu_name": str(props.name),
        "vram_gb": round(props.total_memory / 1024**3, 2),
        "compute_capability": [int(props.major), int(props.minor)],
        "bf16_native": bool(props.major >= 8),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
    }
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=PINNED_REV)
    eot_id = int(tokenizer.convert_tokens_to_ids("<turn|>"))
    eos_ids = [int(x) for x in [tokenizer.eos_token_id, eot_id] if x is not None and x >= 0]

    t_ld = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=PINNED_REV, device_map="cuda:0", dtype=torch.bfloat16
    ).eval()
    load_sec = round(time.time() - t_ld, 2)
    gen_cfg_dict = model.generation_config.to_dict() if hasattr(model, "generation_config") else {}

    tok_audit = {
        "bos_token_id": int(tokenizer.bos_token_id) if tokenizer.bos_token_id is not None else None,
        "eos_token_id": int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None,
        "pad_token_id": int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else None,
        "eot_turn_token_id": eot_id,
        "eos_ids_passed": eos_ids,
        "default_padding_side": str(tokenizer.padding_side),
        "model_generation_config": gen_cfg_dict,
    }

    def load_hf_json(fn: str):
        return json.loads(Path(hf_hub_download(MODEL_ID, fn, revision=PINNED_REV)).read_text(encoding="utf-8"))

    kg = {k.upper(): v for k, v in load_hf_json("kg_sentences.json").items()}
    controls_all = load_hf_json("controls_sample.json")
    md_k562 = {k.upper(): float(v) for k, v in load_hf_json("decoders/k562/mean_delta_global.json").items()}
    md_tahoe = {k.upper(): float(v) for k, v in load_hf_json("decoders/tahoe/mean_delta_global.json").items()}

    def make_official_prompt(ds: str, pert_txt: str, md: dict):
        c = controls_all[ds]
        genes = [g.upper() for g in c["genes"]]
        expr = np.array(c["cells"][0]["expression"], dtype=np.float32)
        base = np.maximum(0.0, expr + np.array([md[g] for g in genes], dtype=np.float32))
        p = f"{PREAMBLE}\n\n{pert_txt}\n\nSource: {_build_top_genes_str(expr, genes)}\n\nMean Global prediction: {_build_top_genes_str(base, genes)}\nTarget: "
        return p, set(genes), int(np.sum(expr > 0))

    p_myc, v_k562, k562_det = make_official_prompt("k562", f"Gene knockdown: {kg['MYC'].strip()}", md_k562)
    p_dnmt1, _, _ = make_official_prompt("k562", f"Gene knockdown: {kg['DNMT1'].strip()}", md_k562)
    p_pano, v_tahoe, tahoe_det = make_official_prompt(
        "tahoe",
        "Drug name: Panobinostat\nDrug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\nConcentration: 0.5 uM",
        md_tahoe,
    )
    official = {
        "p_myc": p_myc, "p_dnmt1": p_dnmt1, "p_pano": p_pano,
        "v_k562": v_k562, "v_tahoe": v_tahoe,
        "k562_det": k562_det, "tahoe_det": tahoe_det,
    }
    return hw, load_sec, tok_audit, tokenizer, model, eos_ids, kg, official


def _generate_one_or_batch(
    model,
    tokenizer,
    eos_ids: list[int],
    prompts_list: list[str],
    temp: float,
    seed: int,
    max_tok: int,
    use_left_pad: bool = True,
    clean_greedy_cfg: bool = False,
) -> list[dict[str, Any]]:
    import torch
    from transformers import GenerationConfig

    tokenizer.padding_side = "left" if use_left_pad else "right"
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    wrapped = [f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n" for p in prompts_list]
    if len(wrapped) == 1:
        inp = tokenizer(wrapped[0], return_tensors="pt", add_special_tokens=False).to("cuda")
    else:
        inp = tokenizer(wrapped, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    pad_len = int(inp["input_ids"].shape[1])
    true_lens = [int(m.sum().item()) for m in inp["attention_mask"]]
    first_ids = [inp["input_ids"][i, :6].tolist() for i in range(len(wrapped))]
    last_ids = [inp["input_ids"][i, -6:].tolist() for i in range(len(wrapped))]

    torch.cuda.reset_peak_memory_stats(0)
    t0 = time.time()
    gkw: dict[str, Any] = {
        "max_new_tokens": max_tok,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": eos_ids,
    }
    if temp > 0.0:
        gkw["do_sample"] = True
        gkw["temperature"] = temp
    else:
        if clean_greedy_cfg:
            gkw["generation_config"] = GenerationConfig(
                do_sample=False,
                max_new_tokens=max_tok,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_ids,
                bos_token_id=tokenizer.bos_token_id,
            )
            gkw.pop("max_new_tokens", None)
            gkw.pop("pad_token_id", None)
            gkw.pop("eos_token_id", None)
        else:
            gkw["do_sample"] = False

    with torch.no_grad():
        out_ids = model.generate(**inp, **gkw)
    b_dt = round(time.time() - t0, 2)
    peak_gb = round(torch.cuda.max_memory_allocated(0) / 1024**3, 3)

    outs = []
    for i in range(len(wrapped)):
        gen = out_ids[i, pad_len:].tolist()
        hit_eos, eos_tid, cut = False, None, len(gen)
        for j, tid in enumerate(gen):
            if tid in eos_ids:
                hit_eos, eos_tid, cut = True, int(tid), j + 1
                break
            if tid == tokenizer.pad_token_id:
                cut = j
                break
        gen_trim = gen[:cut]
        txt = tokenizer.decode(gen_trim, skip_special_tokens=True).strip()
        outs.append({
            "prompt_sha256": hashlib.sha256(prompts_list[i].encode("utf-8")).hexdigest(),
            "input_tokens": true_lens[i],
            "padded_seq_len": pad_len,
            "first6_input_ids": first_ids[i],
            "last6_input_ids": last_ids[i],
            "first40_gen_ids": [int(x) for x in gen_trim[:40]],
            "new_tokens": len(gen_trim),
            "max_new_tokens": max_tok,
            "hit_eos": hit_eos,
            "eos_token_id_hit": eos_tid,
            "truncated": bool(len(gen_trim) >= max_tok and not hit_eos),
            "batch_size": len(wrapped),
            "batch_runtime_seconds": b_dt,
            "effective_seconds_per_pred": round(b_dt / len(wrapped), 2),
            "peak_vram_gb": peak_gb,
            "temperature": temp,
            "clean_greedy_cfg": clean_greedy_cfg,
            "seed": seed,
            "raw_text": txt,
        })
    return outs


def _build_diag5_prompts(shared_genes, ctrl_gwas_pb, ctrl_rqc_pb, ref_r0, ref_r5, kg, real_cells):
    import numpy as np
    v_pb = {"GWAS": np.asarray(ctrl_gwas_pb, dtype=np.float32), "RQC": np.asarray(ctrl_rqc_pb, dtype=np.float32)}
    v_refs = {"R0": np.asarray(ref_r0, dtype=np.float32), "R5": np.asarray(ref_r5, dtype=np.float32)}
    pb_prompts_10, sc0_r5_prompts_5, sc0_r0_prompts_5 = [], [], []
    for cid, lib, gene in DIAG_5_SPECS:
        for rlvl in ("R0", "R5"):
            ptxt, _, n_nz = _build_prompt(kg[gene], shared_genes, v_pb[lib], v_refs[rlvl])
            pb_prompts_10.append({
                "condition_id": cid, "library": lib, "perturbation_gene": gene,
                "reference_level": rlvl, "input_mode": "pseudobulk", "cell_barcode": f"PSEUDOBULK_{lib}",
                "n_nonzero_ctrl_genes": n_nz, "prompt": ptxt,
            })
            c0 = real_cells[lib][0]
            ptxt_sc, _, n_nz_sc = _build_prompt(kg[gene], shared_genes, c0["expr_log1p"], v_refs[rlvl])
            rec_sc = {
                "condition_id": cid, "library": lib, "perturbation_gene": gene,
                "reference_level": rlvl, "input_mode": "single_cell_real_ntc", "cell_slot": 0,
                "cell_barcode": c0["barcode"], "gem_group": c0["gem_group"],
                "n_nonzero_ctrl_genes": n_nz_sc, "prompt": ptxt_sc,
            }
            if rlvl == "R5":
                sc0_r5_prompts_5.append(rec_sc)
            else:
                sc0_r0_prompts_5.append(rec_sc)
    return v_pb, pb_prompts_10, sc0_r5_prompts_5, sc0_r0_prompts_5


def _save_ckpt(path_str: str, payload: dict[str, Any]):
    Path(path_str).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    hf_vol.commit()


# ==============================================================================
# WORKER 1: Arm 2 Serial-vs-Batched Parity + MYC Greedy 4096-vs-8192 Probe
# ==============================================================================
@app.function(image=image, gpu="A100-40GB", volumes={"/hf_cache": hf_vol, "/comp_cache": comp_vol}, timeout=5400)
def run_w1_parity_myc(shared_genes, ctrl_gwas_pb, ctrl_rqc_pb, ref_r0, ref_r5) -> dict[str, Any]:
    import numpy as np

    t_start = time.time()
    hw, load_sec, tok_audit, tokenizer, model, eos_ids, kg, off = _init_model_and_assets()
    shared_set = set(shared_genes)
    real_cells = _extract_5_real_ntc_cells_per_lib(shared_genes)
    v_pb, pb_prompts_10, sc0_r5_prompts_5, sc0_r0_prompts_5 = _build_diag5_prompts(
        shared_genes, ctrl_gwas_pb, ctrl_rqc_pb, ref_r0, ref_r5, kg, real_cells
    )

    # Save exact 10 real NTC cell vectors immediately so local evaluation always has them!
    save_npz = {"genes": np.array(shared_genes)}
    for lib in ("GWAS", "RQC"):
        for c in real_cells[lib]:
            save_npz[f"{lib}_cell_{c['cell_slot']}"] = c["expr_log1p"]
    np.savez_compressed("/hf_cache/stage_b2_10_real_ntc_cells.npz", **save_npz)
    hf_vol.commit()

    src_overlap_audit = {}
    for lib in ("GWAS", "RQC"):
        pb_top = set(_build_top_genes_str(v_pb[lib], shared_genes).split())
        overlaps = []
        for c in real_cells[lib]:
            sc_top = set(_build_top_genes_str(c["expr_log1p"], shared_genes).split())
            overlaps.append({
                "cell_slot": c["cell_slot"], "barcode": c["barcode"], "gem_group": c["gem_group"],
                "n_detected_kg_genes": c["n_detected_kg_genes"], "total_kg_umi": round(c["total_kg_umi"], 1),
                "top1000_jaccard_vs_pseudobulk": round(len(pb_top & sc_top) / max(len(pb_top | sc_top), 1), 4),
            })
        src_overlap_audit[lib] = {
            "pseudobulk_n_nonzero_kg_genes": int(np.sum(v_pb[lib] > 0)),
            "official_k562_cell0_n_nonzero_genes": off["k562_det"],
            "official_tahoe_cell0_n_nonzero_genes": off["tahoe_det"],
            "selected_5_real_ntc_cells": overlaps,
        }

    ckpt_path = "/hf_cache/stage_b2_w1_parity_myc.json"
    out: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "worker": "w1_parity_myc",
        "model_id": MODEL_ID,
        "pinned_revision": PINNED_REV,
        "hardware": hw,
        "load_seconds": load_sec,
        "tokenizer_and_generation_audit": tok_audit,
        "source_representation_audit": src_overlap_audit,
        "arm2_serial_vs_batched_parity": [],
        "myc_greedy_4096_vs_8192_probe": [],
        "exact_prompt_manifest": {
            "official_k562_MYC_sha256": hashlib.sha256(off["p_myc"].encode("utf-8")).hexdigest(),
            "official_k562_DNMT1_sha256": hashlib.sha256(off["p_dnmt1"].encode("utf-8")).hexdigest(),
            "official_tahoe_Panobinostat_sha256": hashlib.sha256(off["p_pano"].encode("utf-8")).hexdigest(),
            "pseudobulk_prompts": pb_prompts_10,
            "single_cell_0_prompts": sc0_r0_prompts_5 + sc0_r5_prompts_5,
        },
    }
    _save_ckpt(ckpt_path, out)

    # 1. ARM 2 FIRST (~12 min): Serial (bs=1) vs Batched (bs=4, left-padded) greedy parity at max_tok=2048
    print("\n=== [W1] ARM 2: Serial (bs=1) vs Batched (bs=4, left-padded) Greedy Parity (max_tok=2048) ===")
    parity_specs = [
        ("parity_k562_MYC", off["p_myc"], off["v_k562"]),
        ("parity_ABCC8_R5_pseudobulk", [x for x in pb_prompts_10 if x["perturbation_gene"] == "ABCC8" and x["reference_level"] == "R5"][0]["prompt"], shared_set),
        ("parity_ABCE1_R5_pseudobulk", [x for x in pb_prompts_10 if x["perturbation_gene"] == "ABCE1" and x["reference_level"] == "R5"][0]["prompt"], shared_set),
        ("parity_ABCC8_R5_singlecell0", [x for x in sc0_r5_prompts_5 if x["perturbation_gene"] == "ABCC8"][0]["prompt"], shared_set),
    ]
    serial_outs = []
    for name, p, _ in parity_specs:
        sr = _generate_one_or_batch(model, tokenizer, eos_ids, [p], temp=0.0, seed=42, max_tok=2048)[0]
        serial_outs.append(sr)
        print(f"  [W1-SERIAL] {name}: new={sr['new_tokens']} eos={sr['hit_eos']} ({sr['batch_runtime_seconds']}s)")
    batched_outs = _generate_one_or_batch(model, tokenizer, eos_ids, [p for _, p, _ in parity_specs], temp=0.0, seed=42, max_tok=2048)
    print(f"  [W1-BATCHED bs=4] batch_dt={batched_outs[0]['batch_runtime_seconds']}s vram={batched_outs[0]['peak_vram_gb']}GB")

    for (name, _, vset), sr, br in zip(parity_specs, serial_outs, batched_outs):
        st, bt = sr["raw_text"].split(), br["raw_text"].split()
        exact_prefix = 0
        for a, b in zip(st, bt):
            if a == b:
                exact_prefix += 1
            else:
                break
        s_set, b_set = set(st), set(bt)
        jacc = len(s_set & b_set) / max(len(s_set | b_set), 1)
        rec = {
            "case_id": name,
            "serial_new_tokens": sr["new_tokens"], "serial_hit_eos": sr["hit_eos"],
            "serial_audit": _canonical_quick_audit(sr["raw_text"], vset),
            "batched_new_tokens": br["new_tokens"], "batched_hit_eos": br["hit_eos"],
            "batched_audit": _canonical_quick_audit(br["raw_text"], vset),
            "exact_token_prefix_match": exact_prefix,
            "min_word_len": min(len(st), len(bt)),
            "word_set_jaccard": round(jacc, 4),
            "identical_raw_text": (sr["raw_text"] == br["raw_text"]),
            "serial_first40_gen_ids": sr["first40_gen_ids"],
            "batched_first40_gen_ids": br["first40_gen_ids"],
            "serial_raw_text": sr["raw_text"],
            "batched_raw_text": br["raw_text"],
        }
        out["arm2_serial_vs_batched_parity"].append(rec)
        print(f"  [ARM2-PARITY] {name}: serial={sr['new_tokens']}(eos={sr['hit_eos']}) vs batch={br['new_tokens']}(eos={br['hit_eos']}) | identical={rec['identical_raw_text']} prefix={exact_prefix}/{rec['min_word_len']} jacc={jacc:.4f}")
    _save_ckpt(ckpt_path, out)

    # 2. MYC Greedy 4096 vs 8192 Root-Cause Probe
    print("\n=== [W1] MYC Greedy 4096 vs 8192 Root-Cause Probe ===")
    for cid, mtok, clean_cfg in [
        ("official_k562_MYC_greedy_4096_default_gkw", 4096, False),
        ("official_k562_MYC_greedy_8192_clean_gen_cfg", 8192, True),
        ("official_k562_MYC_greedy_8192_default_gkw", 8192, False),
    ]:
        r = _generate_one_or_batch(model, tokenizer, eos_ids, [off["p_myc"]], temp=0.0, seed=42, max_tok=mtok, clean_greedy_cfg=clean_cfg)[0]
        r["case_id"] = cid
        r["audit"] = _canonical_quick_audit(r["raw_text"], off["v_k562"])
        out["myc_greedy_4096_vs_8192_probe"].append(r)
        a = r["audit"]
        print(f"  [W1-PROBE] {cid}: new={r['new_tokens']} eos={r['hit_eos']} ({r['batch_runtime_seconds']}s) up={a['n_up_resolved']} dn={a['n_down_resolved']} contra={a['n_cross_sign_contradictions']} dup={a['n_same_sign_duplicates']} inv={a['n_bare_sign_tokens']+a['n_invalid_nonsigned_tokens']}")
        _save_ckpt(ckpt_path, out)

    out["total_elapsed_seconds"] = round(time.time() - t_start, 2)
    out["status"] = "COMPLETE"
    _save_ckpt(ckpt_path, out)
    return out


# ==============================================================================
# WORKER 2: Arm 1 Official In-Distribution Controls at max_new_tokens=8192
# ==============================================================================
@app.function(image=image, gpu="A100-40GB", volumes={"/hf_cache": hf_vol, "/comp_cache": comp_vol}, timeout=5400)
def run_w2_official8192() -> dict[str, Any]:
    t_start = time.time()
    hw, load_sec, tok_audit, tokenizer, model, eos_ids, kg, off = _init_model_and_assets()
    ckpt_path = "/hf_cache/stage_b2_w2_official8192.json"
    out: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "worker": "w2_official8192",
        "hardware": hw,
        "load_seconds": load_sec,
        "arm1_official_8192_serial": [],
    }
    print("\n=== [W2] ARM 1: Official Controls (serial bs=1, temp=0.7, max_new_tokens=8192) ===")
    for cid, ptxt, vset, temp in [
        ("official_k562_MYC_temp07_8192_serial", off["p_myc"], off["v_k562"], 0.7),
        ("official_k562_DNMT1_temp07_8192_serial", off["p_dnmt1"], off["v_k562"], 0.7),
        ("official_tahoe_Panobinostat_temp07_8192_serial", off["p_pano"], off["v_tahoe"], 0.7),
    ]:
        r = _generate_one_or_batch(model, tokenizer, eos_ids, [ptxt], temp=temp, seed=42, max_tok=8192)[0]
        r["case_id"] = cid
        r["audit"] = _canonical_quick_audit(r["raw_text"], vset)
        out["arm1_official_8192_serial"].append(r)
        a = r["audit"]
        print(f"  [W2-ARM1] {cid}: new={r['new_tokens']} eos={r['hit_eos']} ({r['batch_runtime_seconds']}s) up={a['n_up_resolved']} dn={a['n_down_resolved']} contra={a['n_cross_sign_contradictions']} dup={a['n_same_sign_duplicates']} oov={a['n_oov_signed_tokens']} inv={a['n_bare_sign_tokens']+a['n_invalid_nonsigned_tokens']}")
        _save_ckpt(ckpt_path, out)

    out["total_elapsed_seconds"] = round(time.time() - t_start, 2)
    out["status"] = "COMPLETE"
    _save_ckpt(ckpt_path, out)
    return out


# ==============================================================================
# WORKER 3: Arm 3 (Pseudobulk 8,192) + Arm 5b (SC0 Sampled 8,192)
# ==============================================================================
@app.function(image=image, gpu="A100-40GB", volumes={"/hf_cache": hf_vol, "/comp_cache": comp_vol}, timeout=5400)
def run_w3_pb8192_sc0samp(shared_genes, ctrl_gwas_pb, ctrl_rqc_pb, ref_r0, ref_r5) -> dict[str, Any]:
    t_start = time.time()
    hw, load_sec, tok_audit, tokenizer, model, eos_ids, kg, off = _init_model_and_assets()
    shared_set = set(shared_genes)
    real_cells = _extract_5_real_ntc_cells_per_lib(shared_genes)
    _, pb_prompts_10, sc0_r5_prompts_5, sc0_r0_prompts_5 = _build_diag5_prompts(
        shared_genes, ctrl_gwas_pb, ctrl_rqc_pb, ref_r0, ref_r5, kg, real_cells
    )
    ckpt_path = "/hf_cache/stage_b2_w3_pb8192_sc0samp.json"
    out: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "worker": "w3_pb8192_sc0samp",
        "hardware": hw,
        "load_seconds": load_sec,
        "arm3_pseudobulk_8192": [],
        "arm5b_sc0_sampled_8192": [],
    }

    print("\n=== [W3] ARM 3: External Pseudobulk at max_new_tokens=8192 (10 prompts, bs=5, temp=0.7) ===")
    for start in range(0, len(pb_prompts_10), 5):
        chunk = pb_prompts_10[start : start + 5]
        b_outs = _generate_one_or_batch(model, tokenizer, eos_ids, [x["prompt"] for x in chunk], temp=0.7, seed=42 + start, max_tok=8192)
        for item, r in zip(chunk, b_outs):
            r.update({k: v for k, v in item.items() if k != "prompt"})
            r["arm"] = "pseudobulk_temp07_8192"
            r["audit"] = _canonical_quick_audit(r["raw_text"], shared_set)
            out["arm3_pseudobulk_8192"].append(r)
            a = r["audit"]
            print(f"  [W3-PB8192] {item['perturbation_gene']} ({item['reference_level']}): new={r['new_tokens']} eos={r['hit_eos']} (eff={r['effective_seconds_per_pred']}s) up={a['n_up_resolved']} dn={a['n_down_resolved']} contra={a['n_cross_sign_contradictions']} dup={a['n_same_sign_duplicates']} inv={a['n_bare_sign_tokens']+a['n_invalid_nonsigned_tokens']}")
        _save_ckpt(ckpt_path, out)

    print("\n=== [W3] ARM 5b: External Real Single-Cell #0 Sampled at max_new_tokens=8192 (10 prompts, bs=5, temp=0.7) ===")
    for mode_lbl, plist in [
        ("single_cell_0_R5_temp07_8192", sc0_r5_prompts_5),
        ("single_cell_0_R0_temp07_8192", sc0_r0_prompts_5),
    ]:
        b_outs = _generate_one_or_batch(model, tokenizer, eos_ids, [x["prompt"] for x in plist], temp=0.7, seed=42, max_tok=8192)
        for item, r in zip(plist, b_outs):
            r.update({k: v for k, v in item.items() if k != "prompt"})
            r["arm"] = mode_lbl
            r["audit"] = _canonical_quick_audit(r["raw_text"], shared_set)
            out["arm5b_sc0_sampled_8192"].append(r)
            a = r["audit"]
            print(f"  [W3-SC0-SAMP] {item['perturbation_gene']} ({item['reference_level']}, {item['cell_barcode']}): new={r['new_tokens']} eos={r['hit_eos']} (eff={r['effective_seconds_per_pred']}s) up={a['n_up_resolved']} dn={a['n_down_resolved']} contra={a['n_cross_sign_contradictions']} dup={a['n_same_sign_duplicates']} inv={a['n_bare_sign_tokens']+a['n_invalid_nonsigned_tokens']}")
        _save_ckpt(ckpt_path, out)

    out["total_elapsed_seconds"] = round(time.time() - t_start, 2)
    out["status"] = "COMPLETE"
    _save_ckpt(ckpt_path, out)
    return out


# ==============================================================================
# WORKER 4: Arm 5a Real Single-Cell #0 Greedy (serial bs=1, max_new_tokens=8192)
# ==============================================================================
@app.function(image=image, gpu="A100-40GB", volumes={"/hf_cache": hf_vol, "/comp_cache": comp_vol}, timeout=5400)
def run_w4_sc0_greedy8192(shared_genes, ctrl_gwas_pb, ctrl_rqc_pb, ref_r0, ref_r5) -> dict[str, Any]:
    t_start = time.time()
    hw, load_sec, tok_audit, tokenizer, model, eos_ids, kg, off = _init_model_and_assets()
    shared_set = set(shared_genes)
    real_cells = _extract_5_real_ntc_cells_per_lib(shared_genes)
    _, _, sc0_r5_prompts_5, _ = _build_diag5_prompts(
        shared_genes, ctrl_gwas_pb, ctrl_rqc_pb, ref_r0, ref_r5, kg, real_cells
    )
    ckpt_path = "/hf_cache/stage_b2_w4_sc0_greedy8192.json"
    out: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "worker": "w4_sc0_greedy8192",
        "hardware": hw,
        "load_seconds": load_sec,
        "arm5a_sc0_greedy_8192_serial": [],
    }
    print("\n=== [W4] ARM 5a: Real Single-Cell #0 R5 Greedy (serial bs=1, max_new_tokens=8192) ===")
    for item in sc0_r5_prompts_5:
        r = _generate_one_or_batch(model, tokenizer, eos_ids, [item["prompt"]], temp=0.0, seed=42, max_tok=8192)[0]
        r.update({k: v for k, v in item.items() if k != "prompt"})
        r["arm"] = "single_cell_0_R5_greedy_8192_serial"
        r["audit"] = _canonical_quick_audit(r["raw_text"], shared_set)
        out["arm5a_sc0_greedy_8192_serial"].append(r)
        a = r["audit"]
        print(f"  [W4-SC0-GREEDY] {item['perturbation_gene']} ({item['library']}, {item['cell_barcode']}): new={r['new_tokens']} eos={r['hit_eos']} ({r['batch_runtime_seconds']}s) up={a['n_up_resolved']} dn={a['n_down_resolved']} contra={a['n_cross_sign_contradictions']} dup={a['n_same_sign_duplicates']} inv={a['n_bare_sign_tokens']+a['n_invalid_nonsigned_tokens']}")
        _save_ckpt(ckpt_path, out)

    out["total_elapsed_seconds"] = round(time.time() - t_start, 2)
    out["status"] = "COMPLETE"
    _save_ckpt(ckpt_path, out)
    return out


# ==============================================================================
# WORKER 5 (ARM 4): 5 Conditions x 5 Real Individual NTC Cells x {R0, R5} at 8,192
# ==============================================================================
@app.function(image=image, gpu="A100-40GB", volumes={"/hf_cache": hf_vol, "/comp_cache": comp_vol}, timeout=5400)
def run_stage_b2_part2_5cells(
    shared_genes: list[str],
    ref_r0: list[float],
    ref_r5: list[float],
    batch_size: int = 10,
    half: int = 0,
) -> dict[str, Any]:
    """Arm 4: 5 conditions x 5 real NTC cells x {R0, R5} = 50 prompts at 8192 (half=0: all 50; half=1: 0..24; half=2: 25..49)."""
    import numpy as np

    t_start = time.time()
    hw, load_sec, tok_audit, tokenizer, model, eos_ids, kg, off = _init_model_and_assets()
    shared_set = set(shared_genes)
    v_refs = {"R0": np.asarray(ref_r0, dtype=np.float32), "R5": np.asarray(ref_r5, dtype=np.float32)}
    real_cells = _extract_5_real_ntc_cells_per_lib(shared_genes)

    jobs = []
    cell_ctrl_bank = {}
    for lib in ("GWAS", "RQC"):
        for c in real_cells[lib]:
            cell_ctrl_bank[f"{lib}::cell_{c['cell_slot']}"] = {
                "barcode": c["barcode"], "gem_group": c["gem_group"],
                "n_detected_kg_genes": c["n_detected_kg_genes"],
                "total_kg_umi": round(c["total_kg_umi"], 1),
            }
    for cid, lib, gene in DIAG_5_SPECS:
        for c in real_cells[lib]:
            for rlvl in ("R0", "R5"):
                ptxt, _, n_nz = _build_prompt(kg[gene], shared_genes, c["expr_log1p"], v_refs[rlvl])
                jobs.append({
                    "condition_id": cid, "library": lib, "perturbation_gene": gene,
                    "reference_level": rlvl, "cell_slot": c["cell_slot"],
                    "cell_barcode": c["barcode"], "gem_group": c["gem_group"],
                    "n_nonzero_ctrl_genes": n_nz,
                    "prompt_sha256": hashlib.sha256(ptxt.encode("utf-8")).hexdigest(),
                    "prompt": ptxt,
                })

    if half == 1:
        jobs = jobs[:25]
        ckpt_path = "/hf_cache/stage_b2_arm4_h1.json"
    elif half == 2:
        jobs = jobs[25:]
        ckpt_path = "/hf_cache/stage_b2_arm4_h2.json"
    else:
        ckpt_path = "/hf_cache/stage_b2_part2_5cells_backup.json"

    preds = []
    t_loop = time.time()
    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start : start + batch_size]
        seed_base = 42 + (25 if half == 2 else 0) + start
        b_outs = _generate_one_or_batch(
            model, tokenizer, eos_ids, [c["prompt"] for c in chunk], temp=0.7, seed=seed_base, max_tok=8192
        )
        for item, r in zip(chunk, b_outs):
            r.update({k: v for k, v in item.items() if k != "prompt"})
            r["audit"] = _canonical_quick_audit(r["raw_text"], shared_set)
            preds.append(r)
        n_eos_b = sum(1 for r in preds[-len(chunk):] if r["hit_eos"])
        print(f"[ARM4-H{half} {start+len(chunk)}/{len(jobs)}] batch={b_outs[0]['batch_runtime_seconds']}s ({b_outs[0]['effective_seconds_per_pred']}s/pred) vram={b_outs[0]['peak_vram_gb']}GB eos={n_eos_b}/{len(chunk)}")
        _save_ckpt(ckpt_path, {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "stage": f"Stage_B2_Arm4_5Cells_8192_H{half}",
            "model_revision": PINNED_REV, "gpu": hw["gpu_name"], "batch_size": batch_size, "half": half,
            "load_seconds": load_sec, "total_loop_seconds": round(time.time() - t_loop, 2),
            "mean_seconds_per_prediction": round((time.time() - t_loop) / max(len(preds), 1), 2),
            "n_predictions": len(preds), "cell_metadata": cell_ctrl_bank, "predictions": preds,
        })

    # Ensure 10-cell npz is saved
    save_npz = {"genes": np.array(shared_genes)}
    for lib in ("GWAS", "RQC"):
        for c in real_cells[lib]:
            save_npz[f"{lib}_cell_{c['cell_slot']}"] = c["expr_log1p"]
    np.savez_compressed("/hf_cache/stage_b2_10_real_ntc_cells.npz", **save_npz)
    hf_vol.commit()

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": f"Stage_B2_Arm4_5Cells_8192_H{half}",
        "model_revision": PINNED_REV, "gpu": hw["gpu_name"], "batch_size": batch_size, "half": half,
        "load_seconds": load_sec, "total_elapsed_seconds": round(time.time() - t_start, 2),
        "total_loop_seconds": round(time.time() - t_loop, 2),
        "mean_seconds_per_prediction": round((time.time() - t_loop) / max(len(preds), 1), 2),
        "n_predictions": len(preds), "cell_metadata": cell_ctrl_bank, "predictions": preds,
    }


def _merge_local_outputs(out_dir: Path):
    w1_p = out_dir / "stage_b2_w1_parity_myc.json"
    w2_p = out_dir / "stage_b2_w2_official8192.json"
    w3_p = out_dir / "stage_b2_w3_pb8192_sc0samp.json"
    w4_p = out_dir / "stage_b2_w4_sc0_greedy8192.json"

    w1 = json.loads(w1_p.read_text(encoding="utf-8")) if w1_p.exists() else {}
    w2 = json.loads(w2_p.read_text(encoding="utf-8")) if w2_p.exists() else {}
    w3 = json.loads(w3_p.read_text(encoding="utf-8")) if w3_p.exists() else {}
    w4 = json.loads(w4_p.read_text(encoding="utf-8")) if w4_p.exists() else {}

    merged_p1 = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "Stage_B2_Part1_Diagnostic_Merged",
        "model_id": MODEL_ID,
        "pinned_revision": PINNED_REV,
        "hardware": w1.get("hardware", w2.get("hardware", {})),
        "load_seconds": w1.get("load_seconds"),
        "tokenizer_and_generation_audit": w1.get("tokenizer_and_generation_audit", {}),
        "source_representation_audit": w1.get("source_representation_audit", {}),
        "arm1_official_8192_serial": w1.get("myc_greedy_4096_vs_8192_probe", []) + w2.get("arm1_official_8192_serial", []),
        "arm2_serial_vs_batched_parity": w1.get("arm2_serial_vs_batched_parity", []),
        "arm3_pseudobulk_8192": w3.get("arm3_pseudobulk_8192", []),
        "arm5_single_cell_0_8192": w4.get("arm5a_sc0_greedy_8192_serial", []) + w3.get("arm5b_sc0_sampled_8192", []),
        "exact_prompt_manifest": w1.get("exact_prompt_manifest", {}),
    }
    p1_out = out_dir / "stage_b2_part1_diag.json"
    p1_out.write_text(json.dumps(merged_p1, indent=2), encoding="utf-8")
    print(f"Merged Part 1 -> {p1_out} (arm1={len(merged_p1['arm1_official_8192_serial'])}, arm2={len(merged_p1['arm2_serial_vs_batched_parity'])}, arm3={len(merged_p1['arm3_pseudobulk_8192'])}, arm5={len(merged_p1['arm5_single_cell_0_8192'])})")

    h1_p = out_dir / "stage_b2_arm4_h1.json"
    h2_p = out_dir / "stage_b2_arm4_h2.json"
    if h1_p.exists() and h2_p.exists():
        h1 = json.loads(h1_p.read_text(encoding="utf-8"))
        h2 = json.loads(h2_p.read_text(encoding="utf-8"))
        all_preds = h1.get("predictions", []) + h2.get("predictions", [])
        tot_loop = round(float(h1.get("total_loop_seconds", 0)) + float(h2.get("total_loop_seconds", 0)), 2)
        merged_a4 = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "stage": "Stage_B2_Arm4_5Cells_8192",
            "model_revision": PINNED_REV,
            "gpu": h1.get("gpu", "NVIDIA A100-SXM4-40GB"),
            "batch_size": h1.get("batch_size"),
            "load_seconds": h1.get("load_seconds"),
            "total_loop_seconds": tot_loop,
            "mean_seconds_per_prediction": round(tot_loop / max(len(all_preds), 1), 2),
            "n_predictions": len(all_preds),
            "cell_metadata": h1.get("cell_metadata", {}),
            "predictions": all_preds,
        }
        a4_out = out_dir / "stage_b2_arm4_5cells_8192.json"
        a4_out.write_text(json.dumps(merged_a4, indent=2), encoding="utf-8")
        print(f"Merged Arm 4 -> {a4_out} (n={len(all_preds)}, mean_s_per_pred={merged_a4['mean_seconds_per_prediction']})")


@app.local_entrypoint()
def main(mode: str = "w1_parity_myc", batch_size: int = 10, half: int = 0):
    import numpy as np

    root = Path(__file__).resolve().parents[2]
    out_dir = root / "08_predictions" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "merge":
        _merge_local_outputs(out_dir)
        return

    refs = np.load(root / "05_references" / "pilot_references_gse273677.npz", allow_pickle=True)
    shared_genes = [str(g) for g in refs["genes"].tolist()]
    ctrl_gwas_pb = refs["ctrl_GWAS"].astype(float).tolist()
    ctrl_rqc_pb = refs["ctrl_RQC"].astype(float).tolist()
    ref_r0 = refs["ref_R0_external_crispri_mean"].astype(float).tolist()
    ref_r5 = refs["ref_R5_target_dev_mean"].astype(float).tolist()

    if mode == "w1_parity_myc":
        res = run_w1_parity_myc.remote(shared_genes, ctrl_gwas_pb, ctrl_rqc_pb, ref_r0, ref_r5)
        (out_dir / "stage_b2_w1_parity_myc.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("Saved stage_b2_w1_parity_myc.json")
    elif mode == "w2_official8192":
        res = run_w2_official8192.remote()
        (out_dir / "stage_b2_w2_official8192.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("Saved stage_b2_w2_official8192.json")
    elif mode == "w3_pb8192_sc0samp":
        res = run_w3_pb8192_sc0samp.remote(shared_genes, ctrl_gwas_pb, ctrl_rqc_pb, ref_r0, ref_r5)
        (out_dir / "stage_b2_w3_pb8192_sc0samp.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("Saved stage_b2_w3_pb8192_sc0samp.json")
    elif mode == "w4_sc0_greedy8192":
        res = run_w4_sc0_greedy8192.remote(shared_genes, ctrl_gwas_pb, ctrl_rqc_pb, ref_r0, ref_r5)
        (out_dir / "stage_b2_w4_sc0_greedy8192.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("Saved stage_b2_w4_sc0_greedy8192.json")
    elif mode == "part2_5cells":
        res = run_stage_b2_part2_5cells.remote(shared_genes, ref_r0, ref_r5, batch_size, half)
        fname = f"stage_b2_arm4_h{half}.json" if half in (1, 2) else "stage_b2_arm4_5cells_8192.json"
        (out_dir / fname).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved {fname}")
    else:
        raise ValueError(f"Unknown mode: {mode}")
