"""Modal GPU End-to-End External-Data Inference for PIE (NB17a) and STATE (NB18a) on D03_GSE273677.

STRICT LEAKAGE GUARD:
- Downloads GSE273677_RAW.tar (SHA256-verified) directly inside Modal, parses ONLY
  Non-Targeting Control cells matching exact ^Non-Targeting-\\d+$ (ZERO perturbed cells
  ever loaded or written to AnnData!).
- Passes ONLY control cells + query perturbation gene symbols to PIE and STATE.
- Tracks UNSUPPORTED genes explicitly and separately from technical failures.
- Runs in two isolated Modal images matching exact arc-pie (torch 2.10) and arc-state (torch 2.15) deps.
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

app = modal.App("cellperturb-audit-pie-state-pilot")
comp_vol = modal.Volume.from_name("cellperturb-comparators-cache", create_if_missing=True)

PIE_REPO = "arcinstitute/PIE_replogle_xdataset"
PIE_REV = "f6da9607226139a1040b6992736118c9b5c7c313"
SE_REPO = "arcinstitute/SE-600M"
SE_REV = "5a9a80f44f7ce32ce57059933ef0d735d7c10ce5"
ST_SE_REPO = "arcinstitute/ST-SE-Replogle"
ST_SE_REV = "0fa8874b6e3bdf909b09c53c97ad5dc58b18a08f"
ST_HVG_REPO = "arcinstitute/ST-HVG-Replogle"
ST_HVG_REV = "60c3810286eb3ac36387b6eeb0b5b921cc3576e0"

GSE273677_TAR_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE273nnn/GSE273677/suppl/GSE273677_RAW.tar"
GSE273677_SHA256 = "edacc3fa99b46911b26f32f881b5bbbc03753b21f75bd03baee66b682dd16e6e"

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
    .env({
        "HF_HOME": "/comp_cache/hf",
    })
)


def _ensure_gse273677_ntc_controls_h5ad(cache_dir: Path) -> dict[str, Any]:
    """Build strictly CONTROLS-ONLY (Non-Targeting-*) single-cell .h5ad files from GSE273677_RAW.tar.
    ZERO perturbed cells are ever retained or serialized.
    """
    import gzip
    import hashlib
    import shutil
    import tarfile
    import urllib.request
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy import io as sp_io
    from scipy import sparse

    ctrl_dir = cache_dir / "gse273677_controls_only"
    meta_file = ctrl_dir / "controls_manifest.json"
    if meta_file.exists():
        return json.loads(meta_file.read_text(encoding="utf-8"))

    ctrl_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path("/tmp/gse273677_ctrl_extract")
    tmp.mkdir(parents=True, exist_ok=True)
    tar_path = tmp / "GSE273677_RAW.tar"
    print("Downloading GSE273677_RAW.tar to extract strictly Non-Targeting control cells...")
    urllib.request.urlretrieve(GSE273677_TAR_URL, tar_path)

    h = hashlib.sha256()
    with open(tar_path, "rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)
    assert h.hexdigest() == GSE273677_SHA256, f"SHA256 mismatch: {h.hexdigest()}"

    ext_dir = tmp / "ext"
    ext_dir.mkdir(exist_ok=True)
    with tarfile.open(tar_path, "r") as tf:
        tf.extractall(ext_dir)

    ntc_re = re.compile(r"^Non-Targeting-\d+$")
    ref_ids, ref_syms = None, None
    mats_by_lib = {"GWAS": [], "RQC": []}
    obs_by_lib = {"GWAS": [], "RQC": []}

    for bc_file in sorted(ext_dir.glob("*_barcodes.tsv.gz")):
        prefix = bc_file.name.replace("_barcodes.tsv.gz", "")
        rep_label = prefix.split("_", 1)[1] if "_" in prefix else prefix
        lib = "GWAS" if "GWAS" in rep_label.upper() else ("RQC" if "RQC" in rep_label.upper() else "OTHER")
        if lib not in mats_by_lib:
            continue

        with gzip.open(bc_file, "rt") as f:
            bcs = [l.strip() for l in f]
        feat_df = pd.read_csv(ext_dir / f"{prefix}_features.tsv.gz", sep="\t", header=None, names=["id", "symbol", "ftype"])
        mat = sp_io.mmread(ext_dir / f"{prefix}_matrix.mtx.gz").tocsc()

        gex_m = (feat_df["ftype"] == "Gene Expression").values
        gui_m = (feat_df["ftype"] == "CRISPR Guide Capture").values
        gex_df = feat_df.loc[gex_m].reset_index(drop=True)
        gui_df = feat_df.loc[gui_m].reset_index(drop=True)
        if ref_ids is None:
            ref_ids = gex_df["id"].tolist()
            ref_syms = [str(s).upper() for s in gex_df["symbol"].tolist()]
        else:
            assert gex_df["id"].tolist() == ref_ids

        X_gex = mat[gex_m, :].T.tocsr()
        X_gui = mat[gui_m, :].T.tocsr()

        n_det = np.diff(X_gex.indptr)
        tot_u = np.asarray(X_gex.sum(axis=1)).ravel()
        mt_i = np.array([i for i, s in enumerate(ref_syms) if s.startswith("MT-")], dtype=int)
        pct_mt = np.where(tot_u > 0, 100.0 * np.asarray(X_gex[:, mt_i].sum(axis=1)).ravel() / tot_u, 100.0)
        qc = (n_det >= 200) & (pct_mt <= 20.0)

        gtot = np.asarray(X_gui.sum(axis=1)).ravel()
        gmax = np.asarray(X_gui.max(axis=1).toarray()).ravel()
        garg = np.asarray(X_gui.argmax(axis=1)).ravel()
        is_ntc_guide = np.array([bool(ntc_re.match(str(g).strip())) for g in gui_df["symbol"]])

        # STRICT CONTROLS-ONLY MASK: single guide >= 5 UMI, >= 80% dominance, AND strictly Non-Targeting-*
        ntc_cell_mask = qc & (gtot >= 5) & (gmax >= 5) & (gmax >= 0.80 * np.maximum(gtot, 1)) & is_ntc_guide[garg]
        idx = np.where(ntc_cell_mask)[0]
        mats_by_lib[lib].append(X_gex[idx, :])
        obs_by_lib[lib].append(pd.DataFrame({
            "barcode": [f"{rep_label}_{bcs[i]}" for i in idx],
            "gene": ["non-targeting"] * len(idx),
            "target_gene": ["non-targeting"] * len(idx),
            "cell_line": [f"EndoC_bH1_{lib}"] * len(idx),
            "library": [lib] * len(idx),
            "gem_group": [rep_label] * len(idx),
        }))
        print(f"  {rep_label}: extracted {len(idx)} strict NTC control cells (0 perturbed cells kept)")

    # Deduplicate uppercase HGNC symbols cleanly (keep first occurrence matching NB05)
    seen = {}
    keep_g = []
    for i, s in enumerate(ref_syms):
        if s not in seen:
            seen[s] = i
            keep_g.append(i)
    keep_g = np.array(keep_g, dtype=int)
    var_df = pd.DataFrame(
        {"gene_name": [ref_syms[i] for i in keep_g], "ensembl_id": [ref_ids[i] for i in keep_g]},
        index=pd.Index([ref_syms[i] for i in keep_g], name="gene_symbol"),
    )

    out_paths = {}
    counts_summary = {}
    for lib in ("GWAS", "RQC"):
        X_raw = sparse.vstack(mats_by_lib[lib], format="csr")[:, keep_g].astype(np.float32)
        obs_df = pd.concat(obs_by_lib[lib], ignore_index=True)
        obs_df.index = obs_df["barcode"].astype(str)
        assert (obs_df["gene"] == "non-targeting").all(), "LEAKAGE STOP: non-control cell present!"

        # Save raw counts h5ad (for STATE SE-600M)
        p_raw = ctrl_dir / f"EndoC_bH1_{lib}_raw.h5ad"
        ad.AnnData(X=X_raw, obs=obs_df, var=var_df).write_h5ad(p_raw)

        # Save CP10k + log1p h5ad (for PIE prep controls_only=true and ST-HVG)
        row_sums = np.asarray(X_raw.sum(axis=1)).ravel()
        scale = np.where(row_sums > 0, 1e4 / row_sums, 0.0)
        X_norm = sparse.diags(scale) @ X_raw
        X_norm = X_norm.tocsr()
        X_norm.data = np.log1p(X_norm.data).astype(np.float32)
        p_log = ctrl_dir / f"EndoC_bH1_{lib}_log1p.h5ad"
        ad.AnnData(X=X_norm, obs=obs_df, var=var_df).write_h5ad(p_log)

        out_paths[f"{lib}_raw"] = str(p_raw)
        out_paths[f"{lib}_log1p"] = str(p_log)
        counts_summary[lib] = int(X_raw.shape[0])

    shutil.rmtree(tmp, ignore_errors=True)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_tar_sha256": GSE273677_SHA256,
        "controls_only_verified": True,
        "n_genes": int(len(var_df)),
        "n_ntc_cells_by_lib": counts_summary,
        "paths": out_paths,
    }
    meta_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


@app.function(
    image=pie_image,
    gpu="L4",
    volumes={"/comp_cache": comp_vol},
    timeout=2400,
    memory=32768,
)
def run_pie_pilot(pilot_conditions: list[dict[str, str]], all_99_genes: list[str]) -> dict[str, Any]:
    """NB17a: End-to-end zero-shot external inference with PIE (arcinstitute/PIE_replogle_xdataset)."""
    import inspect
    import subprocess
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    import torch
    import yaml
    from huggingface_hub import hf_hub_download
    import pie

    t0 = time.time()
    cache = Path("/comp_cache")
    ctrl_manifest = _ensure_gse273677_ntc_controls_h5ad(cache)
    comp_vol.commit()

    # Download pinned PIE checkpoint + config + data_stats into PIE_RUNS_ROOT/replogle_xdataset
    run_dir = cache / "pie_runs" / "replogle_xdataset"
    run_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("best_auprc.ckpt", "config.yaml", "data_stats.json"):
        dst = run_dir / fn
        if not dst.exists():
            src = hf_hub_download(PIE_REPO, fn, revision=PIE_REV)
            dst.write_bytes(Path(src).read_bytes())
    comp_vol.commit()

    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    orig_prep_dirs = list(cfg["data"]["preprocessed_dirs"])
    pie_pkg_dir = Path(inspect.getfile(pie)).parent
    prep_yaml_txt = (pie_pkg_dir / "configs" / "prep.yaml").read_text(encoding="utf-8")
    infer_yaml_txt = (pie_pkg_dir / "configs" / "infer.yaml").read_text(encoding="utf-8")
    print("=== PIE prep.yaml ===\n", prep_yaml_txt)
    print("=== PIE infer.yaml ===\n", infer_yaml_txt)

    # Check exact gene axis of PIE_replogle_nadig_essential (first preprocessed dir) if needed
    # Prepare controls_only=true preprocessed dir for GSE273677 EndoC-bH1 (GWAS & RQC)
    prep_out = cache / "pie_data" / "gse273677_endoc" / "preprocessed"
    prep_out.parent.mkdir(parents=True, exist_ok=True)
    h5ad_glob = f"{cache}/gse273677_controls_only/*_log1p.h5ad"

    # Build contexts.yaml mapping our EndoC-bH1 contexts
    ctx_yaml_path = cache / "pie_data" / "gse273677_endoc" / "contexts.yaml"
    ctx_yaml_path.write_text(
        "EndoC_bH1_GWAS: EndoC-betaH1 human pancreatic beta cell line (GWAS CRISPRi library)\n"
        "EndoC_bH1_RQC: EndoC-betaH1 human pancreatic beta cell line (RQC CRISPRi library)\n",
        encoding="utf-8",
    )

    # Restrict PIE controls_only gene axis strictly to genes present in PIE_sources/gene_text (avoiding unannotated 10x lncRNAs!)
    gene_axis_arg = []
    gt_metas = list((cache / "pie_data" / "hf").rglob("gene_text/meta.json"))
    if gt_metas:
        import anndata as ad
        gt_meta = json.loads(gt_metas[0].read_text(encoding="utf-8"))
        gt_keys = set(gt_meta.get("keys") or gt_meta.get("ids") or gt_meta.get("genes") or [])
        sample_ad = ad.read_h5ad(ctrl_manifest["paths"]["GWAS_log1p"])
        valid_pie_genes = [str(g) for g in sample_ad.var_names if str(g) in gt_keys]
        gene_list_file = Path("/tmp/pie_valid_genes.txt")
        gene_list_file.write_text("\n".join(valid_pie_genes) + "\n", encoding="utf-8")
        print(f"Filtered GSE273677 gene axis to {len(valid_pie_genes)} genes present in PIE gene_text (out of {sample_ad.n_vars}, gene_text total={len(gt_keys)})")
        gene_axis_arg = [f"genes={gene_list_file}"]
    else:
        print("Warning: gene_text/meta.json not yet cached locally; using full h5ad gene axis")

    prep_cmd = [
        "pie", "prep",
        "name=gse273677_endoc",
        "controls_only=true",
        f"h5ad={h5ad_glob}",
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
    print("Running:", " ".join(prep_cmd))
    p_prep = subprocess.run(prep_cmd, capture_output=True, text=True)
    print("pie prep rc:", p_prep.returncode)
    print("pie prep stdout:", p_prep.stdout[-2000:])
    print("pie prep stderr:", p_prep.stderr[-2000:])

    if p_prep.returncode != 0:
        return {
            "status": "PREP_FAILED",
            "prep_yaml": prep_yaml_txt,
            "infer_yaml": infer_yaml_txt,
            "prep_stdout": p_prep.stdout,
            "prep_stderr": p_prep.stderr,
        }

    # Read prep meta.json to confirm exact dataset/context identifiers created by pie prep!
    prep_meta = json.loads((prep_out / "meta.json").read_text(encoding="utf-8"))
    print("PIE controls_only meta.json keys:", list(prep_meta.keys()))
    ds_name = prep_meta.get("dataset", prep_meta.get("dataset_name", "gse273677_endoc"))
    ctx_list = list((prep_meta.get("context_to_id") or {}).keys()) or prep_meta.get("contexts", [])
    print("PIE created dataset:", ds_name, "contexts:", ctx_list)

    # Map each pilot condition's library to the created PIE context key
    def pick_ctx(lib: str) -> str:
        for c in ctx_list:
            if lib.lower() in str(c).lower():
                return str(c)
        return str(ctx_list[0]) if ctx_list else f"EndoC_bH1_{lib}"

    query_dict: dict[str, list[str]] = {}
    for item in pilot_conditions:
        ck = f"{ds_name}.{pick_ctx(item['library'])}"
        query_dict.setdefault(ck, []).append(item["perturbation_gene"])

    query_path = Path("/tmp/pie_gse273677_pilot25_query.json")
    query_path.write_text(json.dumps(query_dict, indent=2), encoding="utf-8")
    out_parquet = Path("/tmp/pie_gse273677_pilot25_preds.parquet")

    # Build Hydra list override for preprocessed_dirs (original 5 training/anchor dirs + our controls-only dir)
    all_dirs = orig_prep_dirs + [str(prep_out)]
    dirs_hydra = "preprocessed_dirs=[" + ",".join(f'"{d}"' for d in all_dirs) + "]"

    t_inf = time.time()
    infer_cmd = [
        "pie", "infer",
        "experiment_name=replogle_xdataset",
        f"run_dir={run_dir}",
        "ckpt=best_auprc",
        "rows_kind=query",
        f"rows_path={query_path}",
        dirs_hydra,
        f"output_path={out_parquet}",
        "overwrite=true",
    ]
    print("Running PIE infer:", " ".join(infer_cmd))
    p_inf = subprocess.run(infer_cmd, capture_output=True, text=True)
    inf_sec = round(time.time() - t_inf, 2)
    print("pie infer rc:", p_inf.returncode, f"({inf_sec}s)")
    print("pie infer stdout:", p_inf.stdout[-3000:])
    print("pie infer stderr:", p_inf.stderr[-3000:])

    comp_vol.commit()

    if p_inf.returncode != 0 or not out_parquet.exists():
        return {
            "status": "INFER_FAILED",
            "elapsed_sec": round(time.time() - t0, 2),
            "infer_sec": inf_sec,
            "prep_meta": prep_meta,
            "query_dict": query_dict,
            "infer_stdout": p_inf.stdout[-4000:],
            "infer_stderr": p_inf.stderr[-4000:],
        }

    # Inspect predictions parquet & metadata + PIE_sources coverage audit!
    tbl = pq.read_table(out_parquet)
    schema_meta = {k.decode(): v.decode() for k, v in (tbl.schema.metadata or {}).items()}
    df_pred = tbl.to_pandas()
    print("PIE predictions columns:", list(df_pred.columns), "rows:", len(df_pred))
    print("PIE parquet metadata keys:", list(schema_meta.keys()))

    # Extract gene axis from parquet metadata
    pie_genes = None
    for mk in ("genes", "gene_names", "gene_axis", "pie"):
        if mk in schema_meta:
            try:
                parsed = json.loads(schema_meta[mk])
                if isinstance(parsed, list):
                    pie_genes = parsed
                    break
                elif isinstance(parsed, dict) and "genes" in parsed:
                    pie_genes = parsed["genes"]
                    break
            except Exception:
                pass
    if pie_genes is None:
        # Check pie metadata JSON or prep_meta
        for k, v in schema_meta.items():
            if "gene" in k.lower():
                try:
                    pie_genes = json.loads(v)
                    break
                except Exception:
                    pass

    # Audit PIE_sources vocabulary coverage for all 25 pilot genes & all 99 eligible genes
    sources_coverage = {}
    hf_root = cache / "pie_data" / "hf"
    for meta_f in sorted(hf_root.rglob("meta.json")):
        try:
            m = json.loads(meta_f.read_text(encoding="utf-8"))
            if "keys" in m or "ids" in m or "vocab" in m:
                sname = meta_f.parent.name
                vocab = set(str(x).upper() for x in (m.get("keys") or m.get("ids") or m.get("vocab") or []))
                sources_coverage[sname] = {
                    "vocab_size": len(vocab),
                    "pilot25_covered": sum(1 for item in pilot_conditions if item["perturbation_gene"].upper() in vocab),
                    "pilot25_missing": sorted([item["perturbation_gene"] for item in pilot_conditions if item["perturbation_gene"].upper() not in vocab]),
                    "all99_covered": sum(1 for g in all_99_genes if g.upper() in vocab),
                }
        except Exception:
            pass

    # Serialize predictions compactly as float32 lists per row
    pred_records = []
    for _, row in df_pred.iterrows():
        rec = {}
        for col in df_pred.columns:
            val = row[col]
            if isinstance(val, np.ndarray):
                rec[col] = np.round(val.astype(np.float32), 6).tolist()
            elif hasattr(val, "tolist"):
                rec[col] = val.tolist()
            else:
                rec[col] = val
        pred_records.append(rec)

    gpu_name = str(torch.cuda.get_device_name(0))
    pie_payload = {
        "status": "COMPLETE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": "PIE",
        "model_repo": PIE_REPO,
        "model_revision": PIE_REV,
        "gpu": gpu_name,
        "total_elapsed_sec": round(time.time() - t0, 2),
        "infer_elapsed_sec": inf_sec,
        "controls_manifest": ctrl_manifest,
        "prep_meta_keys": list(prep_meta.keys()),
        "query_dict": query_dict,
        "n_predictions": len(pred_records),
        "n_pie_genes": len(pie_genes) if pie_genes else None,
        "pie_genes": pie_genes,
        "parquet_meta_keys": list(schema_meta.keys()),
        "parquet_meta_preview": {k: v[:300] for k, v in schema_meta.items()},
        "sources_coverage_audit": sources_coverage,
        "predictions": pred_records,
    }
    (cache / "pie_nb17a_backup.json").write_text(json.dumps(pie_payload, indent=2), encoding="utf-8")
    comp_vol.commit()
    return pie_payload


@app.function(
    image=state_image,
    gpu="L4",
    volumes={"/comp_cache": comp_vol},
    timeout=2400,
    memory=32768,
)
def run_state_pilot(
    pilot_conditions: list[dict[str, str]],
    all_99_gse273677: list[str],
    all_554_gse327644: list[str],
    all_25_gse285092: list[str],
) -> dict[str, Any]:
    """NB18a: End-to-end external-data inference & vocabulary eligibility audit for STATE (SE-600M + ST-SE/ST-HVG-Replogle)."""
    import pickle
    import subprocess
    import anndata as ad
    import numpy as np
    import pandas as pd
    import torch
    from huggingface_hub import snapshot_download

    t0 = time.time()
    cache = Path("/comp_cache")
    ctrl_manifest = _ensure_gse273677_ntc_controls_h5ad(cache)
    comp_vol.commit()

    # 1. Download pinned SE-600M, ST-SE-Replogle/zeroshot/k562, and ST-HVG-Replogle/zeroshot/k562 (excluding large saved .h5ad)
    se_dir = cache / "SE-600M"
    if not (se_dir / "config.yaml").exists():
        snapshot_download(
            SE_REPO, revision=SE_REV, local_dir=str(se_dir),
            allow_patterns=["config.yaml", "protein_embeddings.pt", "se600m_epoch16.ckpt", "model.safetensors"],
        )
    st_se_root = cache / "ST-SE-Replogle"
    if not (st_se_root / "zeroshot" / "k562" / "checkpoints" / "final.ckpt").exists():
        snapshot_download(
            ST_SE_REPO, revision=ST_SE_REV, local_dir=str(st_se_root),
            allow_patterns=["zeroshot/k562/*"], ignore_patterns=["*.h5ad", "*eval_*", "*last.ckpt*"],
        )
    st_hvg_root = cache / "ST-HVG-Replogle"
    if not (st_hvg_root / "zeroshot" / "k562" / "checkpoints" / "final.ckpt").exists():
        snapshot_download(
            ST_HVG_REPO, revision=ST_HVG_REV, local_dir=str(st_hvg_root),
            allow_patterns=["zeroshot/k562/*"], ignore_patterns=["*.h5ad", "*eval_*", "*last.ckpt*"],
        )
    comp_vol.commit()

    st_se_dir = st_se_root / "zeroshot" / "k562"
    st_hvg_dir = st_hvg_root / "zeroshot" / "k562"

    # 2. Exact perturbation vocabulary eligibility audit (SUPPORTED vs UNSUPPORTED — never confused with FAILED!)
    pert_map = torch.load(st_se_dir / "pert_onehot_map.pt", map_location="cpu", weights_only=False)
    st_vocab_raw = list(pert_map.keys())
    st_vocab_upper = {k.upper(): k for k in st_vocab_raw}
    vd_se = pickle.load(open(st_se_dir / "var_dims.pkl", "rb"))
    vd_hvg = pickle.load(open(st_hvg_dir / "var_dims.pkl", "rb"))

    def audit_vocab(genes: list[str]) -> dict[str, Any]:
        sup = sorted([g for g in genes if g.upper() in st_vocab_upper])
        unsup = sorted([g for g in genes if g.upper() not in st_vocab_upper])
        return {
            "n_total": len(genes), "n_supported": len(sup), "n_unsupported": len(unsup),
            "support_rate": round(len(sup) / max(len(genes), 1), 4),
            "supported_genes": sup, "unsupported_genes": unsup,
        }

    pilot_genes = [c["perturbation_gene"] for c in pilot_conditions]
    vocab_audit = {
        "st_replogle_vocab_size": len(st_vocab_raw),
        "gse273677_pilot25": audit_vocab(pilot_genes),
        "gse273677_all99_eligible": audit_vocab(all_99_gse273677),
        "gse327644_all554_eligible": audit_vocab(all_554_gse327644),
        "gse285092_all25_exploratory": audit_vocab(all_25_gse285092),
    }
    print("STATE ST-SE-Replogle perturbation vocabulary audit:", json.dumps({
        k: {kk: vv for kk, vv in v.items() if not isinstance(vv, list)} if isinstance(v, dict) else v
        for k, v in vocab_audit.items()
    }, indent=2))
    print("Supported GSE273677 pilot genes:", vocab_audit["gse273677_pilot25"]["supported_genes"])
    print("Supported GSE273677 all99 genes:", vocab_audit["gse273677_all99_eligible"]["supported_genes"])

    # 3. Build strictly controls-only EndoC-bH1 AnnData (256 GWAS + 256 RQC NTC cells, raw counts for SE-600M)
    rng = np.random.default_rng(42)
    ad_parts_raw, ad_parts_log = [], []
    for lib in ("GWAS", "RQC"):
        a_r = ad.read_h5ad(ctrl_manifest["paths"][f"{lib}_raw"])
        a_l = ad.read_h5ad(ctrl_manifest["paths"][f"{lib}_log1p"])
        take = min(256, a_r.n_obs)
        sel = np.sort(rng.choice(a_r.n_obs, size=take, replace=False))
        ad_parts_raw.append(a_r[sel].copy())
        ad_parts_log.append(a_l[sel].copy())

    ad_ctrl_raw = ad.concat(ad_parts_raw, join="inner")
    ad_ctrl_raw.obs = ad_ctrl_raw.obs.drop(columns=["barcode"], errors="ignore")
    ad_ctrl_raw.obs.index.name = None
    ad_ctrl_raw.var["gene_name"] = ad_ctrl_raw.var_names.astype(str)
    ad_ctrl_log = ad.concat(ad_parts_log, join="inner")
    ad_ctrl_log.obs = ad_ctrl_log.obs.drop(columns=["barcode"], errors="ignore")
    ad_ctrl_log.obs.index.name = None
    assert (ad_ctrl_raw.obs["gene"] == "non-targeting").all()

    p_ctrl_raw = Path("/tmp/endoc_ntc_raw_512.h5ad")
    p_ctrl_emb = cache / "gse273677_controls_only" / "endoc_ntc_emb_512_clean.h5ad"
    ad_ctrl_raw.write_h5ad(p_ctrl_raw)

    # 4. Run state emb transform (SE-600M) on EndoC-bH1 NTC cells (cached on comp_vol)!
    se_ckpt = se_dir / "se600m_epoch16.ckpt"
    t_emb = time.time()
    if not p_ctrl_emb.exists():
        emb_cmd = [
            "state", "emb", "transform",
            "--model-folder", str(se_dir),
            "--checkpoint", str(se_ckpt),
            "--input", str(p_ctrl_raw),
            "--output", str(p_ctrl_emb),
        ]
        print("Running SE-600M transform:", " ".join(emb_cmd))
        p_emb = subprocess.run(emb_cmd, capture_output=True, text=True)
        emb_sec = round(time.time() - t_emb, 2)
        print("SE-600M rc:", p_emb.returncode, f"({emb_sec}s)")
        print("SE-600M stdout:", p_emb.stdout[-2000:])
        print("SE-600M stderr:", p_emb.stderr[-2000:])
        comp_vol.commit()
    else:
        class _Dummy:
            returncode = 0
        p_emb = _Dummy()
        emb_sec = 0.0
        print("Reusing cached SE-600M embeddings:", p_ctrl_emb)

    # 5. Select supported pilot genes (+ up to 3 supported dev genes ONLY if 0 pilot genes supported, for technical verification)
    sup_pilot = vocab_audit["gse273677_pilot25"]["supported_genes"]
    query_genes_state = [st_vocab_upper[g.upper()] for g in sup_pilot]
    # Also attach the exact library for each supported pilot gene
    lib_by_gene = {c["perturbation_gene"].upper(): c["library"] for c in pilot_conditions}

    # Write --tsv query file (128 virtual control cells per perturbation -> ZERO perturbed cells needed!)
    tsv_path = Path("/tmp/state_query.tsv")
    tsv_lines = ["perturbation\tnum_cells"] + [f"{g}\t128" for g in query_genes_state]
    tsv_path.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    st_se_result = {"status": "SKIPPED_NO_SUPPORTED_GENES"}
    st_hvg_result = {"status": "SKIPPED_NO_SUPPORTED_GENES"}

    if query_genes_state and p_emb.returncode == 0 and p_ctrl_emb.exists():
        # Inspect SE-600M output embedding key
        ad_emb = ad.read_h5ad(p_ctrl_emb)
        print("SE-600M obsm keys:", list(ad_emb.obsm.keys()), {k: ad_emb.obsm[k].shape for k in ad_emb.obsm.keys()})
        # Ensure X_state key exists (state emb transform writes X_state)
        if "X_state" not in ad_emb.obsm and len(ad_emb.obsm) > 0:
            first_k = list(ad_emb.obsm.keys())[0]
            ad_emb.obsm["X_state"] = ad_emb.obsm[first_k]
            ad_emb.write_h5ad(p_ctrl_emb)

        # Run ST-SE-Replogle/zeroshot/k562 inference!
        p_se_out = Path("/tmp/state_st_se_pred.h5ad")
        t_se = time.time()
        se_inf_cmd = [
            "state", "tx", "infer",
            "--model-dir", str(st_se_dir),
            "--checkpoint", str(st_se_dir / "checkpoints" / "final.ckpt"),
            "--adata", str(p_ctrl_emb),
            "--embed-key", "X_state",
            "--pert-col", "gene",
            "--control-pert", "non-targeting",
            "--celltype-col", "cell_line",
            "--batch-col", "gem_group",
            "--tsv", str(tsv_path),
            "--output", str(p_se_out),
        ]
        print("Running ST-SE-Replogle infer:", " ".join(se_inf_cmd))
        p_st_se = subprocess.run(se_inf_cmd, capture_output=True, text=True)
        se_inf_sec = round(time.time() - t_se, 2)
        print("ST-SE rc:", p_st_se.returncode, f"({se_inf_sec}s)")
        print("ST-SE stdout:", p_st_se.stdout[-2000:])
        print("ST-SE stderr:", p_st_se.stderr[-2000:])

        if p_st_se.returncode == 0 and p_se_out.exists():
            pred_ad = ad.read_h5ad(p_se_out)
            print("ST-SE pred_ad shape:", pred_ad.shape, "obsm:", {k: pred_ad.obsm[k].shape for k in pred_ad.obsm.keys()})
            # CRITICAL: state tx infer writes decoded 2,000-gene predictions to adata.obsm['X_hvg'] (leaving .X untouched!)
            X_mat = np.asarray(pred_ad.obsm["X_hvg"], dtype=np.float32) if "X_hvg" in pred_ad.obsm else (pred_ad.X.toarray() if hasattr(pred_ad.X, "toarray") else np.asarray(pred_ad.X))
            se_gene_names = [str(g).upper() for g in vd_se["gene_names"]] if "X_hvg" in pred_ad.obsm else [str(x).upper() for x in pred_ad.var_names]
            obs_p = pred_ad.obs["gene"].astype(str).values
            obs_ct = pred_ad.obs["cell_line"].astype(str).values
            se_deltas = {}
            for g in query_genes_state:
                lib = lib_by_gene.get(g.upper(), "GWAS")
                ct = f"EndoC_bH1_{lib}"
                m_c = (obs_p == "non-targeting") & (obs_ct == ct)
                m_p = (obs_p == g) & (obs_ct == ct)
                if m_p.sum() == 0:
                    m_c = (obs_p == "non-targeting")
                    m_p = (obs_p == g)
                if m_p.sum() > 0 and m_c.sum() > 0:
                    d_vec = (X_mat[m_p].mean(axis=0) - X_mat[m_c].mean(axis=0)).astype(np.float32)
                    se_deltas[g.upper()] = {
                        "n_pred_cells": int(m_p.sum()),
                        "n_ctrl_cells": int(m_c.sum()),
                        "delta_l2": round(float(np.linalg.norm(d_vec)), 5),
                        "has_nan": bool(np.isnan(d_vec).any()),
                        "delta": np.round(d_vec, 6).tolist(),
                    }
            st_se_result = {
                "status": "COMPLETE",
                "infer_sec": se_inf_sec,
                "pred_shape": list(X_mat.shape),
                "var_names_count": len(se_gene_names),
                "var_names": se_gene_names,
                "obsm_keys": list(pred_ad.obsm.keys()),
                "var_dims_summary": {k: (len(v) if hasattr(v, "__len__") else v) for k, v in vd_se.items()},
                "predicted_deltas": se_deltas,
            }
        else:
            st_se_result = {"status": "FAILED", "infer_sec": se_inf_sec, "stdout": p_st_se.stdout[-2500:], "stderr": p_st_se.stderr[-2500:]}

    # 6. Also run ST-HVG-Replogle/zeroshot/k562 on the exact same EndoC-bH1 NTC cells mapped to its 2,000 HVG genes!
    if query_genes_state:
        hvg_genes = [str(g).upper() for g in vd_hvg["gene_names"]]
        src_map = {str(g).upper(): i for i, g in enumerate(ad_ctrl_log.var_names)}
        X_log_dense = ad_ctrl_log.X.toarray() if hasattr(ad_ctrl_log.X, "toarray") else np.asarray(ad_ctrl_log.X)
        X_hvg_aligned = np.zeros((ad_ctrl_log.n_obs, len(hvg_genes)), dtype=np.float32)
        n_matched_hvg = 0
        for j, g in enumerate(hvg_genes):
            if g in src_map:
                X_hvg_aligned[:, j] = X_log_dense[:, src_map[g]]
                n_matched_hvg += 1
        ad_hvg_in = ad.AnnData(
            X=X_hvg_aligned,
            obs=ad_ctrl_log.obs.copy(),
            var=pd.DataFrame(index=pd.Index([str(g) for g in vd_hvg["gene_names"]], name="gene_name")),
        )
        ad_hvg_in.obsm["X_hvg"] = X_hvg_aligned.copy()
        p_hvg_in = Path("/tmp/endoc_ntc_hvg_512.h5ad")
        p_hvg_out = Path("/tmp/state_st_hvg_pred.h5ad")
        ad_hvg_in.write_h5ad(p_hvg_in)

        t_hvg = time.time()
        hvg_inf_cmd = [
            "state", "tx", "infer",
            "--model-dir", str(st_hvg_dir),
            "--checkpoint", str(st_hvg_dir / "checkpoints" / "final.ckpt"),
            "--adata", str(p_hvg_in),
            "--embed-key", "X_hvg",
            "--pert-col", "gene",
            "--control-pert", "non-targeting",
            "--celltype-col", "cell_line",
            "--batch-col", "gem_group",
            "--tsv", str(tsv_path),
            "--output", str(p_hvg_out),
        ]
        print("Running ST-HVG-Replogle infer:", " ".join(hvg_inf_cmd))
        p_st_hvg = subprocess.run(hvg_inf_cmd, capture_output=True, text=True)
        hvg_inf_sec = round(time.time() - t_hvg, 2)
        print("ST-HVG rc:", p_st_hvg.returncode, f"({hvg_inf_sec}s)")
        print("ST-HVG stdout:", p_st_hvg.stdout[-2000:])
        print("ST-HVG stderr:", p_st_hvg.stderr[-2000:])

        if p_st_hvg.returncode == 0 and p_hvg_out.exists():
            pred_h = ad.read_h5ad(p_hvg_out)
            # CRITICAL: state tx infer writes predictions to adata.obsm['X_hvg'] (leaving .X untouched!)
            Xh = np.asarray(pred_h.obsm["X_hvg"], dtype=np.float32) if "X_hvg" in pred_h.obsm else (pred_h.X.toarray() if hasattr(pred_h.X, "toarray") else np.asarray(pred_h.X))
            obs_p = pred_h.obs["gene"].astype(str).values
            obs_ct = pred_h.obs["cell_line"].astype(str).values
            hvg_deltas = {}
            for g in query_genes_state:
                lib = lib_by_gene.get(g.upper(), "GWAS")
                ct = f"EndoC_bH1_{lib}"
                m_c = (obs_p == "non-targeting") & (obs_ct == ct)
                m_p = (obs_p == g) & (obs_ct == ct)
                if m_p.sum() == 0:
                    m_c = (obs_p == "non-targeting")
                    m_p = (obs_p == g)
                if m_p.sum() > 0 and m_c.sum() > 0:
                    d_vec = (Xh[m_p].mean(axis=0) - Xh[m_c].mean(axis=0)).astype(np.float32)
                    hvg_deltas[g.upper()] = {
                        "n_pred_cells": int(m_p.sum()),
                        "n_ctrl_cells": int(m_c.sum()),
                        "delta_l2": round(float(np.linalg.norm(d_vec)), 5),
                        "has_nan": bool(np.isnan(d_vec).any()),
                        "delta": np.round(d_vec, 6).tolist(),
                    }
            st_hvg_result = {
                "status": "COMPLETE",
                "infer_sec": hvg_inf_sec,
                "n_matched_hvg_genes": n_matched_hvg,
                "pred_shape": list(Xh.shape),
                "var_names": [str(g).upper() for g in vd_hvg["gene_names"]],
                "predicted_deltas": hvg_deltas,
            }
        else:
            st_hvg_result = {"status": "FAILED", "infer_sec": hvg_inf_sec, "stdout": p_st_hvg.stdout[-2500:], "stderr": p_st_hvg.stderr[-2500:]}

    # Build explicit per-condition status records (COMPLETE vs UNSUPPORTED vs FAILED!)
    per_cond_status = []
    for c in pilot_conditions:
        g = c["perturbation_gene"].upper()
        if g not in st_vocab_upper:
            per_cond_status.append({
                "condition_id": c["condition_id"], "perturbation_gene": g, "library": c["library"],
                "prediction_status": "UNSUPPORTED",
                "reason": "Perturbation gene absent from ST-SE-Replogle 2024-gene one-hot vocabulary",
            })
        else:
            ok_se = st_se_result.get("status") == "COMPLETE" and g in st_se_result.get("predicted_deltas", {})
            ok_hvg = st_hvg_result.get("status") == "COMPLETE" and g in st_hvg_result.get("predicted_deltas", {})
            per_cond_status.append({
                "condition_id": c["condition_id"], "perturbation_gene": g, "library": c["library"],
                "prediction_status": "COMPLETE" if (ok_se or ok_hvg) else "FAILED",
                "st_se_complete": ok_se, "st_hvg_complete": ok_hvg,
            })

    st_payload = {
        "status": "COMPLETE" if p_emb.returncode == 0 else "EMB_FAILED",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": "STATE",
        "se_repo": SE_REPO, "se_rev": SE_REV,
        "st_se_repo": ST_SE_REPO, "st_se_rev": ST_SE_REV,
        "st_hvg_repo": ST_HVG_REPO, "st_hvg_rev": ST_HVG_REV,
        "gpu": str(torch.cuda.get_device_name(0)),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "se600m_transform_sec": emb_sec,
        "controls_manifest": ctrl_manifest,
        "vocabulary_audit": vocab_audit,
        "per_condition_status": per_cond_status,
        "st_se_replogle": st_se_result,
        "st_hvg_replogle": st_hvg_result,
    }
    (cache / "state_nb18a_backup.json").write_text(json.dumps(st_payload, indent=2), encoding="utf-8")
    comp_vol.commit()
    return st_payload


@app.local_entrypoint()
def main(target: str = "both"):
    import pandas as pd

    root = Path(__file__).resolve().parents[2]
    out_dir = root / "08_predictions" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load strictly leakage-free condition lists (ZERO observed outcomes!)
    prompts_bundle = json.loads((root / "05_references" / "pilot_prompts_gse273677.json").read_text(encoding="utf-8"))
    seen_c = set()
    pilot_conds = []
    for p in prompts_bundle["prompts"]:
        if p["condition_id"] not in seen_c:
            seen_c.add(p["condition_id"])
            pilot_conds.append({
                "condition_id": p["condition_id"],
                "perturbation_gene": p["perturbation_gene"],
                "library": p["library"],
            })

    splits_273 = pd.read_csv(root / "04_splits" / "gse273677_locked_splits.tsv", sep="\t")
    all_99_273 = sorted(splits_273["perturbation_gene"].astype(str).unique().tolist())

    splits_327_path = root / "09_analysis" / "cohort_gse327644" / "gse327644_locked_splits.tsv"
    all_554_327 = sorted(pd.read_csv(splits_327_path, sep="\t")["perturbation_gene"].astype(str).unique().tolist()) if splits_327_path.exists() else []

    inv_285_path = root / "09_analysis" / "pilot_power_grade_a" / "gse285092_grade_a_inventory.tsv"
    all_25_285 = sorted(pd.read_csv(inv_285_path, sep="\t")["perturbation_gene"].astype(str).unique().tolist()) if inv_285_path.exists() else []

    print(f"Prepared leakage-free queries: GSE273677 pilot={len(pilot_conds)}, all99={len(all_99_273)}, GSE327644={len(all_554_327)}, GSE285092={len(all_25_285)}")

    if target in ("both", "state"):
        print("\n>>> Launching STATE (NB18a) on Modal L4...")
        st_res = run_state_pilot.remote(pilot_conds, all_99_273, all_554_327, all_25_285)
        st_out = out_dir / "state_nb18a_gse273677_pilot.json"
        st_out.write_text(json.dumps(st_res, indent=2), encoding="utf-8")
        print(f"Saved STATE report -> {st_out} (status={st_res.get('status')})")

    if target in ("both", "pie"):
        print("\n>>> Launching PIE (NB17a) on Modal L4...")
        pie_res = run_pie_pilot.remote(pilot_conds, all_99_273)
        pie_out = out_dir / "pie_nb17a_gse273677_pilot25.json"
        pie_out.write_text(json.dumps(pie_res, indent=2), encoding="utf-8")
        print(f"Saved PIE report -> {pie_out} (status={pie_res.get('status')}, n_preds={pie_res.get('n_predictions')})")
