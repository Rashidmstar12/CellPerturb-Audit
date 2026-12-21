"""Command-line interface for CellPerturb-Audit (`cellperturb-audit`)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from cellperturb_audit import __version__
from cellperturb_audit.autoregressive import audit_autoregressive_outputs
from cellperturb_audit.controls import run_control_suite
from cellperturb_audit.core import AuditConfig, AuditDataset, PredictionBundle, audit_predictions
from cellperturb_audit.reporting import write_audit_card


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_predictions(path: Path, model_name: str) -> PredictionBundle:
    suf = path.suffix.lower()
    if suf == ".npz":
        z = np.load(path, allow_pickle=True)
        pd_mat = z["pred_delta"].astype(np.float64) if "pred_delta" in z.files else None
        pr_mat = z["pred_residual"].astype(np.float64) if "pred_residual" in z.files else None
        return PredictionBundle(model_name=model_name, pred_delta=pd_mat, pred_residual=pr_mat)
    elif suf == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        recs = obj["predictions"] if isinstance(obj, dict) and "predictions" in obj else obj
        raw_texts = [str(r.get("raw_text", "")) for r in recs]
        trunc = [bool(r.get("truncated", False)) for r in recs]
        return PredictionBundle(model_name=model_name, raw_texts=raw_texts, truncated_flags=trunc)
    else:
        raise ValueError(f"Unsupported predictions format: {path.suffix} (use .npz or .json)")


def _cmd_audit(args: argparse.Namespace) -> int:
    ds = AuditDataset.from_npz(args.dataset, name=Path(args.dataset).stem)
    preds = _load_predictions(Path(args.predictions), model_name=args.model_name or Path(args.predictions).stem)
    cfg = AuditConfig(
        top_k=args.top_k,
        n_shuffle_perms=args.n_perms,
        n_hvg_draws=args.n_hvg_draws,
        n_resamples=args.n_resamples,
        seed=args.seed,
    )
    res = audit_predictions(ds, preds, config=cfg)
    ctrls = run_control_suite(ds, k=args.top_k, n_shuffle_perms=args.n_perms, n_hvg_draws=args.n_hvg_draws, seed=args.seed) if args.with_controls else None
    jp, mp = write_audit_card(args.out, res, controls=ctrls)
    print(f"[cellperturb-audit] Wrote {jp} and {mp}")
    return 0


def _cmd_validate_controls(args: argparse.Namespace) -> int:
    ds = AuditDataset.from_npz(args.dataset, name=Path(args.dataset).stem)
    ctrls = run_control_suite(ds, k=args.top_k, n_shuffle_perms=args.n_perms, n_hvg_draws=args.n_hvg_draws, seed=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "control_validation.json"
    p.write_text(json.dumps(ctrls, indent=2), encoding="utf-8")
    print(f"[cellperturb-audit] Wrote {p}")
    return 0


def _cmd_parse_text(args: argparse.Namespace) -> int:
    genes = [line.strip() for line in Path(args.genes).read_text(encoding="utf-8").splitlines() if line.strip()]
    inp = Path(args.input)
    if inp.suffix.lower() == ".jsonl":
        recs = [json.loads(line) for line in inp.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        obj = json.loads(inp.read_text(encoding="utf-8"))
        recs = obj["predictions"] if isinstance(obj, dict) and "predictions" in obj else obj
    raw_texts = [str(r.get("raw_text", "")) for r in recs]
    trunc = [bool(r.get("truncated", False)) for r in recs] if all("truncated" in r for r in recs) else None
    summary = audit_autoregressive_outputs(raw_texts, valid_genes=genes, truncated_flags=trunc, top_k=args.top_k)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "autoregressive_integrity.json"
    p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[cellperturb-audit] Wrote {p}")
    return 0


def _cmd_verify_paper(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    ok = True
    report: dict[str, Any] = {"repo_root": str(root), "mode": "full_with_external_v211" if args.check_external_v211 else "in_repo_standalone", "checks": {}}

    # 1. Verify frozen predictions manifest (7 files)
    pred_p = root / "08_predictions" / "stage_c_s2_frozen" / "PREDICTION_FREEZE_SHA256.json"
    if pred_p.exists():
        pm = json.loads(pred_p.read_text(encoding="utf-8"))
        fdict = pm.get("frozen_prediction_files_sha256", {})
        matched, mismatched = 0, []
        for rel, exp in fdict.items():
            fp = root / rel.replace("\\", "/")
            if not fp.exists():
                mismatched.append({"file": rel, "error": "missing"})
            else:
                got = _sha256_file(fp)
                if got == exp:
                    matched += 1
                else:
                    mismatched.append({"file": rel, "expected": exp, "got": got})
        report["checks"]["frozen_predictions"] = {"matched": matched, "total": len(fdict), "mismatched": mismatched}
        if mismatched or matched != len(fdict):
            ok = False
    else:
        report["checks"]["frozen_predictions"] = {"status": "missing"}
        ok = False

    # 2. Verify all 13 bundled Google Stage-2 decoders (26 files)
    dec_p = root / "05_references" / "all_13_official_decoders" / "DECODERS_MANIFEST_SHA256.json"
    if dec_p.exists():
        dm = json.loads(dec_p.read_text(encoding="utf-8"))
        d_entries: list[tuple[str, str]] = []
        if isinstance(dm.get("decoders"), dict):
            for dec_name, files_map in dm["decoders"].items():
                if isinstance(files_map, dict):
                    for fn, meta in files_map.items():
                        if isinstance(meta, dict) and "sha256" in meta:
                            d_entries.append((f"{dec_name}/{fn}", meta["sha256"]))
        elif isinstance(dm.get("files"), dict):
            for fn, exp in dm["files"].items():
                d_entries.append((fn, exp["sha256"] if isinstance(exp, dict) else exp))
        matched, mismatched = 0, []
        dec_dir = dec_p.parent
        for fn, exp in d_entries:
            fp = dec_dir / fn.replace("\\", "/")
            if not fp.exists():
                fp = root / fn.replace("\\", "/")
            if not fp.exists():
                mismatched.append({"file": fn, "error": "missing"})
            else:
                got = _sha256_file(fp)
                if got == exp:
                    matched += 1
                else:
                    mismatched.append({"file": fn, "expected": exp, "got": got})
        report["checks"]["official_13_decoders"] = {"matched": matched, "total": len(d_entries), "mismatched": mismatched}
        if mismatched or not d_entries:
            ok = False
    else:
        report["checks"]["official_13_decoders"] = {"status": "missing"}
        ok = False

    # 3. Verify v2.2/v2.2.1 artifacts manifest (in-repo)
    v22_p = root / "16_v2.2_revision" / "A4_verification" / "V2_2_ARTIFACTS_SHA256.json"
    if v22_p.exists():
        vm = json.loads(v22_p.read_text(encoding="utf-8"))
        vf = vm.get("artifacts", vm.get("files", {}))
        if isinstance(vf, list):
            vitems = [(e["path"], e["sha256"]) for e in vf]
        else:
            vitems = [(k, v["sha256"] if isinstance(v, dict) else v) for k, v in vf.items()]
        matched, mismatched = 0, []
        for rel, exp in vitems:
            fp = root / rel.replace("\\", "/")
            if not fp.exists():
                mismatched.append({"path": rel, "error": "missing"})
            else:
                got = _sha256_file(fp)
                if got == exp:
                    matched += 1
                else:
                    mismatched.append({"path": rel, "expected": exp, "got": got})
        report["checks"]["v22_artifacts_manifest"] = {"matched": matched, "total": len(vitems), "mismatched": mismatched}
        if mismatched:
            ok = False
    else:
        report["checks"]["v22_artifacts_manifest"] = {"status": "missing"}
        ok = False

    # 4. Verify presence of v2.2/v2.2.1 supplementary tables S14-S19
    v22_tables = {
        "S14": root / "16_v2.2_revision" / "A2_framework_validation" / "Table_S14_A2_Framework_Validation_Controls.tsv",
        "S15": root / "16_v2.2_revision" / "A3_cpu_robustness" / "Table_S15_A3_InfoAccess_Matched_Controls.tsv",
        "S16": root / "16_v2.2_revision" / "A3_cpu_robustness" / "Table_S16_A3_ReplicateAware_DE_D01.tsv",
        "S17": root / "16_v2.2_revision" / "A3_gpu_matched" / "results" / "Table_S17_A3_Matched_Full8192_Greedy_vs_Temp07.tsv",
        "S18": root / "16_v2.2_revision" / "A3_calibrated_bridge" / "Table_S18_A3_Calibrated_Metrics_and_Systema_Bridge.tsv",
        "S19": root / "16_v2.2_revision" / "A3_cpu_robustness" / "Table_S19_A3_PIE_ReplicateDE_Mechanistic_Dissection.tsv",
    }
    t_status = {k: p.exists() for k, p in v22_tables.items()}
    report["checks"]["v22_tables"] = t_status
    if not all(t_status.values()):
        ok = False

    # 5. Optional: verify external v2.1.1 freeze manifest (18 locked files incl. parent ZIPs)
    if args.check_external_v211:
        a0_p = root / "16_v2.2_revision" / "A0_v211_freeze" / "STAGE_A0_V211_FREEZE_MANIFEST.json"
        if a0_p.exists():
            m = json.loads(a0_p.read_text(encoding="utf-8"))
            entries = m.get("frozen_files", m.get("files", {}))
            if isinstance(entries, list):
                items = [(e["path"], e["sha256"]) for e in entries]
            else:
                items = [(k, v["sha256"] if isinstance(v, dict) else v) for k, v in entries.items()]
            matched, mismatched = 0, []
            for rel, exp in items:
                rel_norm = rel.replace("\\", "/")
                fp = root / rel_norm
                if not fp.exists():
                    fp = root.parent / rel_norm
                if not fp.exists() and rel_norm.startswith("CellPerturb-Audit/"):
                    fp = root / rel_norm.split("/", 1)[1]
                if not fp.exists():
                    mismatched.append({"path": rel, "error": "missing"})
                else:
                    got = _sha256_file(fp)
                    if got == exp:
                        matched += 1
                    else:
                        mismatched.append({"path": rel, "expected": exp, "got": got})
            report["checks"]["v211_freeze_manifest"] = {"matched": matched, "total": len(items), "mismatched": mismatched}
            if mismatched:
                ok = False
        else:
            report["checks"]["v211_freeze_manifest"] = {"status": "not_found"}
            ok = False

    print(json.dumps(report, indent=2))
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cellperturb-audit",
        description="CellPerturb-Audit: Validated four-layer reliability audit CLI for cellular perturbation models.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_aud = sub.add_parser("audit", help="Run four-layer reliability audit on model predictions.")
    p_aud.add_argument("--dataset", required=True, help="Path to standardized NPZ dataset.")
    p_aud.add_argument("--predictions", required=True, help="Path to predictions (.npz or .json).")
    p_aud.add_argument("--model-name", default=None, help="Display name for the model.")
    p_aud.add_argument("--out", required=True, help="Output directory for audit_card.{json,md}.")
    p_aud.add_argument("--top-k", type=int, default=50)
    p_aud.add_argument("--n-perms", type=int, default=100)
    p_aud.add_argument("--n-hvg-draws", type=int, default=50)
    p_aud.add_argument("--n-resamples", type=int, default=5000)
    p_aud.add_argument("--seed", type=int, default=20261219)
    p_aud.add_argument("--with-controls", action="store_true", help="Also run C1-C6 calibration controls.")
    p_aud.set_defaults(func=_cmd_audit)

    p_ctrl = sub.add_parser("validate-controls", help="Run C1-C6 positive/negative controls on a dataset.")
    p_ctrl.add_argument("--dataset", required=True, help="Path to standardized NPZ dataset.")
    p_ctrl.add_argument("--out", required=True, help="Output directory.")
    p_ctrl.add_argument("--top-k", type=int, default=50)
    p_ctrl.add_argument("--n-perms", type=int, default=100)
    p_ctrl.add_argument("--n-hvg-draws", type=int, default=50)
    p_ctrl.add_argument("--seed", type=int, default=20261219)
    p_ctrl.set_defaults(func=_cmd_validate_controls)

    p_txt = sub.add_parser("parse-text", help="Audit autoregressive signed-gene outputs (+GENE/-GENE).")
    p_txt.add_argument("--input", required=True, help="JSON or JSONL file of generations.")
    p_txt.add_argument("--genes", required=True, help="Text file with valid gene symbols (one per line).")
    p_txt.add_argument("--out", required=True, help="Output directory.")
    p_txt.add_argument("--top-k", type=int, default=50)
    p_txt.set_defaults(func=_cmd_parse_text)

    p_ver = sub.add_parser("verify-paper", help="Verify CellPerturb-Audit in-repo frozen hashes and v2.2/v2.2.1 tables offline.")
    p_ver.add_argument("--repo-root", default=".", help="Path to CellPerturb-Audit repository root.")
    p_ver.add_argument(
        "--check-external-v211",
        action="store_true",
        help="Also verify external v2.1.1 archive hashes in STAGE_A0_V211_FREEZE_MANIFEST.json.",
    )
    p_ver.set_defaults(func=_cmd_verify_paper)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
