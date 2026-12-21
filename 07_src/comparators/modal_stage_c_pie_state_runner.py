"""Production Modal L4 Runner for PIE (arc-pie==1.0.1) & STATE (arc-state) across all 3 Stage C cohorts.

STRICT LEAKAGE GUARD:
  - Uploads ONLY strictly Non-Targeting Control sparse matrices (*_ntc_controls_*_raw_csr.npz & *_var.tsv)
    assembled by NB08a/b/c (ZERO perturbed cells ever touch PIE or STATE!).
  - Evaluates PIE across all 596 Stage C S2 core pairs (D03: 22, D02: 334 Ctrl/LPS, D01: 240 4-donor LODO).
  - Evaluates STATE strictly on task-eligible perturbation-vocabulary overlap subsets per cohort,
    explicitly auditing supported vs unsupported targets.
  - Supports --mode smoke (dev-only Stage C.1 verification) and --mode s2 (confirmatory Stage C.2).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

app = modal.App("cellperturb-audit-stage-c-pie-state")
comp_vol = modal.Volume.from_name("cellperturb-comparators-cache", create_if_missing=True)

PIE_REPO = "arcinstitute/PIE_replogle_xdataset"
PIE_REV = "f6da9607226139a1040b6992736118c9b5c7c313"
SE_REPO = "arcinstitute/SE-600M"
SE_REV = "5a9a80f44f7ce32ce57059933ef0d735d7c10ce5"
ST_SE_REPO = "arcinstitute/ST-SE-Replogle"
ST_SE_REV = "0fa8874b6e3bdf909b09c53c97ad5dc58b18a08f"
ST_HVG_REPO = "arcinstitute/ST-HVG-Replogle"
ST_HVG_REV = "60c3810286eb3ac36387b6eeb0b5b921cc3576e0"

pie_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("arc-pie==1.0.1", "huggingface_hub>=0.30.0", "anndata", "scipy", "pandas", "pyarrow", "pyyaml")
    .env({
        "HF_HOME": "/comp_cache/hf",
        "PIE_DATA_ROOT": "/comp_cache/pie_data",
        "PIE_RUNS_ROOT": "/comp_cache/pie_runs",
        "PIE_CACHE_DIR": "/comp_cache/pie_cache",
    })
)

state_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("arc-state", "huggingface_hub>=0.30.0", "anndata", "scipy", "pandas", "pyyaml")
    .env({"HF_HOME": "/tmp/hf_state", "HF_HUB_DISABLE_XET": "1"})
)


def _build_h5ads_from_controls_vol(cohort_key: str, contexts: list[tuple[str, str]], vol_ctrl_dir: Path, out_dir: Path) -> dict[str, str]:
    """Convert strictly NTC control sparse CSR npz files on volume into *_raw.h5ad and *_log1p.h5ad."""
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy import sparse

    out_dir.mkdir(parents=True, exist_ok=True)
    var_df = pd.read_csv(vol_ctrl_dir / f"{cohort_key}_ntc_controls_var.tsv", sep="\t")
    var_df["gene_name"] = var_df["gene_name"].astype(str).str.upper()
    var_df.index = pd.Index(var_df["gene_name"], name="gene_symbol")

    paths: dict[str, str] = {}
    for ctx_tag, ctx_label in contexts:
        p_raw = out_dir / f"{ctx_label}_raw.h5ad"
        p_log = out_dir / f"{ctx_label}_log1p.h5ad"
        if p_raw.exists() and p_log.exists():
            paths[f"{ctx_tag}_raw"] = str(p_raw)
            paths[f"{ctx_tag}_log1p"] = str(p_log)
            continue
        X_raw = sparse.load_npz(vol_ctrl_dir / f"{cohort_key}_ntc_controls_{ctx_tag}_raw_csr.npz").tocsr().astype(np.float32)
        n = X_raw.shape[0]
        obs_df = pd.DataFrame({
            "gene": ["non-targeting"] * n,
            "target_gene": ["non-targeting"] * n,
            "cell_line": [ctx_label] * n,
            "gem_group": [f"{cohort_key}_{ctx_tag}"] * n,
        }, index=pd.Index([f"{ctx_label}_ntc_{i}" for i in range(n)]))
        ad.AnnData(X=X_raw, obs=obs_df, var=var_df).write_h5ad(p_raw)

        row_sums = np.asarray(X_raw.sum(axis=1), dtype=np.float64).ravel()
        inv_s = np.where(row_sums > 0, 1e4 / row_sums, 0.0).astype(np.float32)
        X_log = X_raw.copy()
        X_log.data *= np.repeat(inv_s, np.diff(X_log.indptr))
        np.log1p(X_log.data, out=X_log.data)
        ad.AnnData(X=X_log, obs=obs_df, var=var_df).write_h5ad(p_log)
        paths[f"{ctx_tag}_raw"] = str(p_raw)
        paths[f"{ctx_tag}_log1p"] = str(p_log)
        print(f"  Built controls-only h5ad for {ctx_label}: n_ntc={n}, n_genes={X_raw.shape[1]}")
    return paths


@app.function(image=pie_image, gpu="L4", volumes={"/comp_cache": comp_vol}, timeout=3600, memory=32768)
def run_pie_cohort(
    cohort_id: str,
    cohort_key: str,
    pie_ds_name: str,
    contexts: list[tuple[str, str, str]],  # (ctx_tag, ctx_label, ctx_description)
    queries: list[dict[str, str]],         # [{condition_id, ctx_tag, perturbation_gene}]
    out_vol_rel: str,
) -> dict[str, Any]:
    import anndata as ad
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    import yaml
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    try:
        comp_vol.reload()
    except RuntimeError:
        pass
    props = torch.cuda.get_device_properties(0)
    hw = {"gpu_name": str(props.name), "vram_gib": round(props.total_memory / (1024 ** 3), 3), "torch_version": str(torch.__version__)}
    cache = Path("/comp_cache")
    vol_ctrl = cache / "stage_c_controls"
    h5ad_dir = cache / "stage_c_h5ad" / cohort_key
    h5ad_paths = _build_h5ads_from_controls_vol(cohort_key, [(a, b) for a, b, _ in contexts], vol_ctrl, h5ad_dir)

    run_dir = cache / "pie_runs" / "replogle_xdataset"
    run_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("best_auprc.ckpt", "config.yaml", "data_stats.json"):
        dst = run_dir / fn
        if not dst.exists():
            dst.write_bytes(Path(hf_hub_download(PIE_REPO, fn, revision=PIE_REV)).read_bytes())

    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    orig_prep_dirs = list(cfg["data"]["preprocessed_dirs"])

    prep_root = cache / "pie_data" / pie_ds_name
    prep_out = prep_root / "preprocessed"
    prep_root.mkdir(parents=True, exist_ok=True)
    (prep_root / "contexts.yaml").write_text(
        "\n".join(f"{lbl}: {desc}" for _, lbl, desc in contexts) + "\n", encoding="utf-8"
    )

    gene_axis_arg = []
    gt_metas = list((cache / "pie_data" / "hf").rglob("gene_text/meta.json"))
    if gt_metas:
        gt_meta = json.loads(gt_metas[0].read_text(encoding="utf-8"))
        gt_keys = set(gt_meta.get("keys") or gt_meta.get("ids") or gt_meta.get("genes") or [])
        sample_ad = ad.read_h5ad(h5ad_paths[f"{contexts[0][0]}_log1p"])
        valid_pie_genes = [str(g) for g in sample_ad.var_names if str(g) in gt_keys]
        gf = Path(f"/tmp/pie_valid_genes_{cohort_key}.txt")
        gf.write_text("\n".join(valid_pie_genes) + "\n", encoding="utf-8")
        gene_axis_arg = [f"genes={gf}"]

    prep_cmd = [
        "pie", "prep",
        f"name={pie_ds_name}",
        "controls_only=true",
        f"h5ad={h5ad_dir}/*_log1p.h5ad",
        f"output_dir={prep_out}",
        "obs.pert_col=gene",
        "obs.control_label=non-targeting",
        "obs.context_col=cell_line",
        "label.context_from=column",
        "label.context_col=context",
        "label.pert_col=perturbation",
        "label.gene_col=gene",
        "label.fc_col=lfc",
        "label.fc_space=log2",
        "label.fdr_col=fdr",
        "overwrite=true",
    ] + gene_axis_arg
    p_prep = subprocess.run(prep_cmd, capture_output=True, text=True)
    if p_prep.returncode != 0:
        return {"status": "PREP_FAILED", "cohort_id": cohort_id, "stderr": p_prep.stderr[-3000:], "stdout": p_prep.stdout[-2000:]}

    prep_meta = json.loads((prep_out / "meta.json").read_text(encoding="utf-8"))
    ds_name = prep_meta.get("dataset", pie_ds_name)
    ctx_map = {tag: lbl for tag, lbl, _ in contexts}
    query_dict: dict[str, list[str]] = {}
    for q in queries:
        ck = f"{ds_name}.{ctx_map[q['ctx_tag']]}"
        query_dict.setdefault(ck, []).append(q["perturbation_gene"])

    q_path = Path(f"/tmp/pie_query_{cohort_key}.json")
    q_path.write_text(json.dumps(query_dict, indent=2), encoding="utf-8")
    out_pq = Path(f"/tmp/pie_out_{cohort_key}.parquet")
    dirs_hydra = "preprocessed_dirs=[" + ",".join(f'"{d}"' for d in (orig_prep_dirs + [str(prep_out)])) + "]"

    t_inf = time.time()
    torch.cuda.reset_peak_memory_stats()
    inf_cmd = [
        "pie", "infer",
        "experiment_name=replogle_xdataset",
        f"run_dir={run_dir}",
        "ckpt=best_auprc",
        "rows_kind=query",
        f"rows_path={q_path}",
        dirs_hydra,
        f"output_path={out_pq}",
        "overwrite=true",
    ]
    p_inf = subprocess.run(inf_cmd, capture_output=True, text=True)
    inf_sec = round(time.time() - t_inf, 2)
    if p_inf.returncode != 0 or not out_pq.exists():
        return {"status": "INFER_FAILED", "cohort_id": cohort_id, "infer_sec": inf_sec, "stderr": p_inf.stderr[-3000:], "stdout": p_inf.stdout[-2000:]}

    tbl = pq.read_table(out_pq)
    schema_meta = {k.decode(): v.decode() for k, v in (tbl.schema.metadata or {}).items()}
    df = tbl.to_pandas()
    expected_G = len(df.iloc[0]["delta_p_pred"]) if len(df) > 0 else len(prep_meta.get("genes", []))
    pie_genes = None
    for cand in [prep_meta.get("genes"), prep_meta.get("gene_names")]:
        if isinstance(cand, list) and len(cand) == expected_G:
            pie_genes = cand
            break
    if pie_genes is None:
        for mk, mv in schema_meta.items():
            try:
                parsed = json.loads(mv)
                if isinstance(parsed, list) and len(parsed) == expected_G:
                    pie_genes = parsed
                    break
                if isinstance(parsed, dict):
                    for gk in ("genes", "gene_names", "gene_axis"):
                        if isinstance(parsed.get(gk), list) and len(parsed[gk]) == expected_G:
                            pie_genes = parsed[gk]
                            break
                if pie_genes is not None:
                    break
            except Exception:
                pass
    assert pie_genes is not None and len(pie_genes) == expected_G, f"Could not resolve {expected_G} PIE gene names!"
    pie_genes = [str(g).upper() for g in pie_genes]

    # Map rows cleanly back to exact requested condition_ids!
    row_lookup = {}
    for idx_r, r in df.iterrows():
        c_key = str(r["context"]).split(".")[-1]
        p_key = str(r["perturbation"]).upper()
        row_lookup[(c_key, p_key)] = idx_r

    n_q, G = len(queries), len(pie_genes)
    dp_arr = np.full((n_q, G), np.nan, dtype=np.float32)
    lfc_arr = np.full((n_q, G), np.nan, dtype=np.float32)
    pde_arr = np.full((n_q, G), np.nan, dtype=np.float32)
    supported_mask = np.zeros(n_q, dtype=bool)
    cids = []
    for i, q in enumerate(queries):
        cids.append(q["condition_id"])
        lk = (ctx_map[q["ctx_tag"]], q["perturbation_gene"].upper())
        if lk in row_lookup:
            rr = df.iloc[row_lookup[lk]]
            dp_arr[i] = np.asarray(rr["delta_p_pred"], dtype=np.float32)
            lfc_arr[i] = np.asarray(rr["lfc_pred"], dtype=np.float32)
            pde_arr[i] = np.asarray(rr["p_de"], dtype=np.float32)
            supported_mask[i] = True

    vol_out = cache / out_vol_rel
    vol_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        vol_out,
        genes=np.array(pie_genes),
        condition_ids=np.array(cids),
        supported_mask=supported_mask,
        delta_p_pred=dp_arr,
        lfc_pred=lfc_arr,
        p_de=pde_arr,
    )
    comp_vol.commit()
    return {
        "status": "COMPLETE",
        "cohort_id": cohort_id,
        "hardware": hw,
        "elapsed_sec": round(time.time() - t0, 2),
        "infer_sec": inf_sec,
        "n_queries": n_q,
        "n_supported": int(supported_mask.sum()),
        "n_unsupported": int((~supported_mask).sum()),
        "n_genes": G,
        "vol_npz_path": out_vol_rel,
        "est_l4_cost_usd": round(((time.time() - t0) / 3600.0) * 0.80, 4),
    }


@app.function(image=state_image, gpu="L4", volumes={"/comp_cache": comp_vol}, timeout=3600, memory=32768)
def run_state_cohort(
    cohort_id: str,
    cohort_key: str,
    contexts: list[tuple[str, str]],
    queries: list[dict[str, str]],
    out_vol_rel: str,
) -> dict[str, Any]:
    import pickle
    import anndata as ad
    import numpy as np
    import pandas as pd
    import torch
    from huggingface_hub import snapshot_download

    t0 = time.time()
    try:
        comp_vol.reload()
    except RuntimeError:
        pass
    props = torch.cuda.get_device_properties(0)
    hw = {"gpu_name": str(props.name), "vram_gib": round(props.total_memory / (1024 ** 3), 3), "torch_version": str(torch.__version__)}
    cache = Path("/comp_cache")

    se_dir = cache / "state_models" / "SE-600M"
    st_se_root = cache / "state_models" / "ST-SE-Replogle"
    st_hvg_root = cache / "state_models" / "ST-HVG-Replogle"
    for repo, rev, dst, sentinel in [
        (SE_REPO, SE_REV, se_dir, "se600m_epoch16.ckpt"),
        (ST_SE_REPO, ST_SE_REV, st_se_root, "zeroshot/k562/pert_onehot_map.pt"),
        (ST_HVG_REPO, ST_HVG_REV, st_hvg_root, "zeroshot/k562/pert_onehot_map.pt"),
    ]:
        if not (dst / sentinel).exists():
            snapshot_download(repo, revision=rev, local_dir=str(dst))
            comp_vol.commit()

    st_se_dir = st_se_root / "zeroshot" / "k562"
    st_hvg_dir = st_hvg_root / "zeroshot" / "k562"
    pert_map = torch.load(st_se_dir / "pert_onehot_map.pt", map_location="cpu", weights_only=False)
    st_vocab_upper = {k.upper(): k for k in pert_map.keys()}
    vd_se = pickle.load(open(st_se_dir / "var_dims.pkl", "rb"))
    vd_hvg = pickle.load(open(st_hvg_dir / "var_dims.pkl", "rb"))

    uniq_genes = sorted({q["perturbation_gene"].upper() for q in queries})
    sup_genes = [g for g in uniq_genes if g in st_vocab_upper]
    unsup_genes = [g for g in uniq_genes if g not in st_vocab_upper]
    print(f"[STATE {cohort_id}] Supported={len(sup_genes)}/{len(uniq_genes)}: {sup_genes[:20]}")
    if not sup_genes:
        return {"status": "COMPLETE_ZERO_SUPPORTED", "cohort_id": cohort_id, "hardware": hw, "n_total_genes": len(uniq_genes), "n_supported": 0, "supported_genes": [], "unsupported_genes": unsup_genes}

    vol_ctrl = cache / "stage_c_controls"
    h5ad_dir = cache / "stage_c_h5ad" / cohort_key
    h5ad_paths = _build_h5ads_from_controls_vol(cohort_key, contexts, vol_ctrl, h5ad_dir)

    rng = np.random.default_rng(42)
    parts_r, parts_l = [], []
    for ctx_tag, _ in contexts:
        ar = ad.read_h5ad(h5ad_paths[f"{ctx_tag}_raw"])
        al = ad.read_h5ad(h5ad_paths[f"{ctx_tag}_log1p"])
        sel = np.sort(rng.choice(ar.n_obs, size=min(256, ar.n_obs), replace=False))
        parts_r.append(ar[sel].copy())
        parts_l.append(al[sel].copy())
    ad_raw = ad.concat(parts_r, join="inner")
    ad_raw.obs.index.name = None
    ad_raw.var["gene_name"] = ad_raw.var_names.astype(str)
    ad_log = ad.concat(parts_l, join="inner")
    ad_log.obs.index.name = None

    p_raw = Path(f"/tmp/state_{cohort_key}_raw.h5ad")
    p_emb = cache / "stage_c_h5ad" / cohort_key / "state_se600m_emb.h5ad"
    ad_raw.write_h5ad(p_raw)
    if not p_emb.exists():
        p_e = subprocess.run([
            "state", "emb", "transform",
            "--model-folder", str(se_dir),
            "--checkpoint", str(se_dir / "se600m_epoch16.ckpt"),
            "--input", str(p_raw), "--output", str(p_emb),
        ], capture_output=True, text=True)
        if p_e.returncode != 0:
            return {"status": "SE_EMB_FAILED", "cohort_id": cohort_id, "stderr": p_e.stderr[-2500:]}
        comp_vol.commit()

    ad_e = ad.read_h5ad(p_emb)
    if "X_state" not in ad_e.obsm and len(ad_e.obsm) > 0:
        ad_e.obsm["X_state"] = ad_e.obsm[list(ad_e.obsm.keys())[0]]
        ad_e.write_h5ad(p_emb)

    tsv_p = Path(f"/tmp/state_{cohort_key}_query.tsv")
    tsv_p.write_text("perturbation\tnum_cells\n" + "\n".join(f"{st_vocab_upper[g]}\t128" for g in sup_genes) + "\n", encoding="utf-8")

    # ST-SE-Replogle
    p_se_out = Path(f"/tmp/state_{cohort_key}_se_pred.h5ad")
    p_se = subprocess.run([
        "state", "tx", "infer",
        "--model-dir", str(st_se_dir),
        "--checkpoint", str(st_se_dir / "checkpoints" / "final.ckpt"),
        "--adata", str(p_emb), "--embed-key", "X_state",
        "--pert-col", "gene", "--control-pert", "non-targeting",
        "--celltype-col", "cell_line", "--batch-col", "gem_group",
        "--tsv", str(tsv_p), "--output", str(p_se_out),
    ], capture_output=True, text=True)

    se_deltas = {}
    se_genes = [str(g).upper() for g in vd_se["gene_names"]]
    if p_se.returncode == 0 and p_se_out.exists():
        pa = ad.read_h5ad(p_se_out)
        Xm = np.asarray(pa.obsm["X_hvg"], dtype=np.float32) if "X_hvg" in pa.obsm else np.asarray(pa.X.toarray() if hasattr(pa.X, "toarray") else pa.X, dtype=np.float32)
        op = pa.obs["gene"].astype(str).values
        oct_v = pa.obs["cell_line"].astype(str).values
        for _, ctx_lbl in contexts:
            mc = (op == "non-targeting") & (oct_v == ctx_lbl)
            if mc.sum() == 0:
                mc = (op == "non-targeting")
            for g in sup_genes:
                mp = (op == st_vocab_upper[g]) & (oct_v == ctx_lbl)
                if mp.sum() == 0:
                    mp = (op == st_vocab_upper[g])
                if mp.sum() > 0 and mc.sum() > 0:
                    se_deltas[f"{ctx_lbl}::{g}"] = np.round((Xm[mp].mean(axis=0) - Xm[mc].mean(axis=0)).astype(np.float32), 6).tolist()

    # ST-HVG-Replogle
    hvg_genes = [str(g).upper() for g in vd_hvg["gene_names"]]
    smap = {str(g).upper(): i for i, g in enumerate(ad_log.var_names)}
    Xl = ad_log.X.toarray() if hasattr(ad_log.X, "toarray") else np.asarray(ad_log.X)
    Xh_in = np.zeros((ad_log.n_obs, len(hvg_genes)), dtype=np.float32)
    for j, g in enumerate(hvg_genes):
        if g in smap:
            Xh_in[:, j] = Xl[:, smap[g]]
    ad_hi = ad.AnnData(X=Xh_in, obs=ad_log.obs.copy(), var=pd.DataFrame(index=pd.Index([str(g) for g in vd_hvg["gene_names"]], name="gene_name")))
    ad_hi.obsm["X_hvg"] = Xh_in.copy()
    p_hi = Path(f"/tmp/state_{cohort_key}_hvg_in.h5ad")
    p_ho = Path(f"/tmp/state_{cohort_key}_hvg_out.h5ad")
    ad_hi.write_h5ad(p_hi)
    p_hv = subprocess.run([
        "state", "tx", "infer",
        "--model-dir", str(st_hvg_dir),
        "--checkpoint", str(st_hvg_dir / "checkpoints" / "final.ckpt"),
        "--adata", str(p_hi), "--embed-key", "X_hvg",
        "--pert-col", "gene", "--control-pert", "non-targeting",
        "--celltype-col", "cell_line", "--batch-col", "gem_group",
        "--tsv", str(tsv_p), "--output", str(p_ho),
    ], capture_output=True, text=True)

    hvg_deltas = {}
    if p_hv.returncode == 0 and p_ho.exists():
        ph = ad.read_h5ad(p_ho)
        Xh = np.asarray(ph.obsm["X_hvg"], dtype=np.float32) if "X_hvg" in ph.obsm else np.asarray(ph.X.toarray() if hasattr(ph.X, "toarray") else ph.X, dtype=np.float32)
        op = ph.obs["gene"].astype(str).values
        oct_v = ph.obs["cell_line"].astype(str).values
        for _, ctx_lbl in contexts:
            mc = (op == "non-targeting") & (oct_v == ctx_lbl)
            if mc.sum() == 0:
                mc = (op == "non-targeting")
            for g in sup_genes:
                mp = (op == st_vocab_upper[g]) & (oct_v == ctx_lbl)
                if mp.sum() == 0:
                    mp = (op == st_vocab_upper[g])
                if mp.sum() > 0 and mc.sum() > 0:
                    hvg_deltas[f"{ctx_lbl}::{g}"] = np.round((Xh[mp].mean(axis=0) - Xh[mc].mean(axis=0)).astype(np.float32), 6).tolist()

    res_obj = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE",
        "cohort_id": cohort_id,
        "hardware": hw,
        "elapsed_sec": round(time.time() - t0, 2),
        "n_total_genes": len(uniq_genes),
        "n_supported": len(sup_genes),
        "n_unsupported": len(unsup_genes),
        "supported_genes": sup_genes,
        "unsupported_genes": unsup_genes,
        "st_se_genes": se_genes,
        "st_se_deltas": se_deltas,
        "st_hvg_genes": hvg_genes,
        "st_hvg_deltas": hvg_deltas,
        "est_l4_cost_usd": round(((time.time() - t0) / 3600.0) * 0.80, 4),
    }
    vol_out = cache / out_vol_rel
    vol_out.parent.mkdir(parents=True, exist_ok=True)
    vol_out.write_text(json.dumps(res_obj), encoding="utf-8")
    comp_vol.commit()
    return {k: v for k, v in res_obj.items() if not k.endswith("_deltas") and not k.endswith("_genes")}


@app.local_entrypoint()
def main(mode: str = "s2", run_pie: bool = True, run_state: bool = True):
    import numpy as np

    root = Path(__file__).resolve().parents[2]
    in_dir = root / "09_analysis" / "stage_c_inputs"
    out_dir = root / "08_predictions" / ("stage_c1_smoke_batches" if mode == "smoke" else "stage_c_s2_frozen")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Upload strictly controls-only sparse NTC files if not already uploaded (ZERO perturbed cells!)
    print("Uploading strictly NTC controls-only sparse files to Modal Volume...")
    with comp_vol.batch_upload(force=True) as batch:
        for fp in sorted(in_dir.glob("*_ntc_controls_*")):
            assert "CUSTODIAN_ONLY" not in fp.name.upper()
            batch.put_file(str(fp), f"stage_c_controls/{fp.name}")

    d03 = np.load(in_dir / "stage_c_gse273677_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    d02 = np.load(in_dir / "stage_c_gse327644_inputs_LEAKAGE_FREE.npz", allow_pickle=True)
    d01 = np.load(in_dir / "stage_c_gse314342_inputs_LEAKAGE_FREE.npz", allow_pickle=True)

    if mode == "smoke":
        q03 = [{"condition_id": str(c), "ctx_tag": str(c).split("::")[1], "perturbation_gene": str(c).split("::")[2].upper()} for c in d03["dev_cids"][:2]]
        q02 = [{"condition_id": f"D02_GSE327644::{st}::{g}::SLICeVLP", "ctx_tag": st, "perturbation_gene": str(g)} for st in ("Ctrl", "LPS") for g in d02["dev_genes"][:2]]
        q01 = [{"condition_id": f"D01_GSE314342::{d}_Rest::{g}::CRISPRi", "ctx_tag": d, "perturbation_gene": str(g)} for d, g in zip(("D1", "D2"), d01["dev_genes"][:2])]
        tag = "c1_smoke"
    else:
        q03 = [{"condition_id": str(c), "ctx_tag": str(c).split("::")[1], "perturbation_gene": str(c).split("::")[2].upper()} for c in d03["sealed_test_cids"]]
        q02 = [{"condition_id": f"D02_GSE327644::{st}::{g}::SLICeVLP", "ctx_tag": st, "perturbation_gene": str(g)} for st in ("Ctrl", "LPS") for g in d02["sealed_test_genes"]]
        q01 = [{"condition_id": f"D01_GSE314342::{d}_Rest::{g}::CRISPRi", "ctx_tag": d, "perturbation_gene": str(g)} for d in ("D1", "D2", "D3", "D4") for g in d01["frozen60_genes"]]
        tag = "s2"

    cohort_cfgs = [
        (
            "D03_GSE273677", "gse273677", f"stagec_{tag}_gse273677",
            [("GWAS", "EndoC_bH1_GWAS", "EndoC-betaH1 human pancreatic beta cell line GWAS library"), ("RQC", "EndoC_bH1_RQC", "EndoC-betaH1 human pancreatic beta cell line RQC library")],
            q03,
        ),
        (
            "D02_GSE327644", "gse327644", f"stagec_{tag}_gse327644",
            [("Ctrl", "Macrophage_Ctrl", "Primary human monocyte-derived macrophage unstimulated control"), ("LPS", "Macrophage_LPS", "Primary human monocyte-derived macrophage LPS stimulated")],
            q02,
        ),
        (
            "D01_GSE314342", "gse314342", f"stagec_{tag}_gse314342",
            [(d, f"TCell_CD4_{d}_Rest", f"Primary human resting CD4+ T cell donor {d}") for d in ("D1", "D2", "D3", "D4")],
            q01,
        ),
    ]

    summary = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "mode": mode, "pie": {}, "state": {}}
    # Run PIE across all 3 cohorts in parallel; run STATE sequentially to avoid concurrent HF cache download races!
    if run_pie:
        pie_futs = {}
        for cid, ckey, ds_name, ctxs, qs in cohort_cfgs:
            pie_rel = f"stage_c_outputs/{tag}/pie_{ckey}_{tag}.npz"
            pie_futs[cid] = (run_pie_cohort.spawn(cid, ckey, ds_name, ctxs, qs, pie_rel), pie_rel, ckey)

        for cid, (fut, rel, ckey) in pie_futs.items():
            res = fut.get()
            summary["pie"][cid] = res
            print(f"PIE {cid}: {res}")
            if res.get("status") == "COMPLETE":
                dst = out_dir / f"pie_{ckey}_{tag}.npz"
                with open(dst, "wb") as fh:
                    for chunk in comp_vol.read_file(rel):
                        fh.write(chunk)
                print(f"  Downloaded {dst} ({dst.stat().st_size / (1024**2):.2f} MB)")

    if run_state:
        for cid, ckey, ds_name, ctxs, qs in cohort_cfgs:
            st_rel = f"stage_c_outputs/{tag}/state_{ckey}_{tag}.json"
            res = run_state_cohort.remote(cid, ckey, [(a, b) for a, b, _ in ctxs], qs, st_rel)
            summary["state"][cid] = res
            print(f"STATE {cid}: {res}")
            if res.get("status") == "COMPLETE":
                dst = out_dir / f"state_{ckey}_{tag}.json"
                with open(dst, "wb") as fh:
                    for chunk in comp_vol.read_file(st_rel):
                        fh.write(chunk)
                print(f"  Downloaded {dst} ({dst.stat().st_size / (1024**2):.2f} MB)")

    (out_dir / f"pie_state_{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"COMPLETE: saved {out_dir / f'pie_state_{tag}_summary.json'}")
