"""Standardized JSON and Markdown Reliability Audit Card renderer."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def render_audit_card(result: dict[str, Any], controls: dict[str, Any] | None = None) -> str:
    """Render a concise human-readable Markdown Reliability Audit Card."""
    l1 = result.get("layer1_reference_dependence", {})
    l2 = result.get("layer2_residual_ranking", {})
    l3 = result.get("layer3_autoregressive_integrity")
    l4 = result.get("layer4_calibrated_metrics")

    lines = [
        f"# CellPerturb-Audit Reliability Card — {result.get('model', 'Model')}",
        "",
        f"- **Dataset:** `{result.get('dataset', 'unknown')}` (`n={result.get('n_conditions', 0)}` conditions, `G={result.get('n_genes', 0)}` genes)",
        f"- **Toolkit:** `{result.get('toolkit', 'cellperturb-audit')} v{result.get('version', '2.2.1')}`",
        "",
        "## Layer 1 — Empirical Reference Dependence",
        f"- Reference-only mean Pearson *r*: `{l1.get('reference_only_mean_pearson_r')}`",
        f"- Reference-only mean RMSE: `{l1.get('reference_only_mean_rmse')}`",
    ]
    if "model_mean_pearson_r" in l1:
        lines.append(f"- Model mean Pearson *r*: `{l1.get('model_mean_pearson_r')}`")
        lines.append(f"- Model mean RMSE: `{l1.get('model_mean_rmse')}`")

    lines += [
        "",
        f"## Layer 2 — Signed Residual Ranking (SP@{l2.get('top_k', 50)})",
        f"- Raw unweighted SP@{l2.get('top_k', 50)}: `{l2.get('sp_at_k_raw')}`",
    ]
    if "identity_shuffle_sp_raw" in l2:
        lines.append(f"- Identity-shuffle null SP@{l2.get('top_k', 50)} (raw): `{l2.get('identity_shuffle_sp_raw')}` (target-specific gain: `{l2.get('target_specific_gain_pp')} pp`)")
    if "sp_at_k_zscored" in l2:
        lines.append(f"- Variance-standardized (`z`-scored) SP@{l2.get('top_k', 50)}: `{l2.get('sp_at_k_zscored')}`")
    if "hvg_random_sp_raw" in l2:
        lines.append(f"- HVG coin-flip control: raw `{l2.get('hvg_random_sp_raw')}` -> `z`-scored `{l2.get('hvg_random_sp_zscored')}`")

    if l3 is not None:
        lines += [
            "",
            "## Layer 3 — Autoregressive Output Integrity",
            f"- Generations audited: `{l3.get('n_generations')}`",
            f"- EOS / Truncated: `{l3.get('eos_rate')}` / `{l3.get('truncation_rate')}`",
            f"- Cross-sign contradiction rate: `{l3.get('contradiction_rate')}`",
            f"- Severe duplicate loop (>30%) rate: `{l3.get('severe_dup_loop_gt30pct_rate')}`",
            f"- Pairwise top-K signed Jaccard: `{l3.get('mean_pairwise_topk_signed_jaccard')}`",
        ]

    if l4 is not None:
        lines += [
            "",
            "## Layer 4 — Systema Centroid Accuracy & Calibrated Metrics",
            f"- Centroid Accuracy (raw L1 / L2 / cosine): `{l4.get('ca_l1_raw')}` / `{l4.get('ca_l2_raw')}` / `{l4.get('ca_cosine_raw')}`",
        ]
        if "ca_l2_zscored" in l4:
            lines.append(f"- Centroid Accuracy (`z`-scored L1 / L2 / cosine): `{l4.get('ca_l1_zscored')}` / `{l4.get('ca_l2_zscored')}` / `{l4.get('ca_cosine_zscored')}`")
        lines += [
            f"- Weighted `R^2_delta` (model / pos control): `{l4.get('w_delta_r2_model')}` / `{l4.get('w_delta_r2_pos_control')}` (DRF: `{l4.get('drf_w_delta_r2')}`)",
            f"- Weighted residual cosine (model / pos control): `{l4.get('w_res_cosine_model')}` / `{l4.get('w_res_cosine_pos_control')}` (DRF: `{l4.get('drf_w_res_cosine')}`)",
        ]

    if controls is not None:
        lines += [
            "",
            "## Framework Calibration Controls (C1-C6)",
            f"- C1 reference-only passed: `{controls['C1_reference_only']['passed']}`",
            f"- C3 monotonic dose-response (raw / z): `{controls['C3_alpha_mixing_dose_response']['passed_monotonic_raw']}` / `{controls['C3_alpha_mixing_dose_response']['passed_monotonic_z']}`",
            f"- C4 sign reversal passed: `{controls['C4_sign_reversal']['passed']}`",
            f"- C5 truncation scaling passed: `{controls['C5_truncation']['passed']}`",
            f"- C6 HVG variance deconfounding passed: `{controls['C6_hvg_random_coinflip']['passed_variance_deconfounding']}`",
        ]
    return "\n".join(lines) + "\n"


def write_audit_card(
    out_dir: str | Path,
    result: dict[str, Any],
    controls: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write audit_card.json and audit_card.md into out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"audit": result, "controls": controls} if controls is not None else {"audit": result}
    jp = out / "audit_card.json"
    mp = out / "audit_card.md"
    jp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    mp.write_text(render_audit_card(result, controls=controls), encoding="utf-8")
    return jp, mp
