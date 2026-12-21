"""Stage D Part 2 Audits (Kaggle-Linux & Windows Portable, Zero Paid Compute):
  - NB35: Reference-Dependence Robustness & Condition-Level Lineage Alignment Audit
          (disaggregated cohort×engine R0..R5 stress curves, clipping sensitivity,
           550-floor sensitivity, contradiction-policy sensitivity)
  - NB36: PIE & STATE Deep Secondary Evaluation Audit
          (expression-decile |lfc|>5 explosion mechanism, p_de vs |delta_p| calibration/ECE,
           H4 conserved essential vs lineage-specific stratification, 28-gene STATE audit
           & vocabulary selection-bias test)
  - NB37: Biological Pathway & Operational Failure-Mode Atlas
          (complete 1,592-output taxonomy stratified by engine×cohort×ref, contradiction rank
           quantiles, plus MSigDB Hallmark v2024.1 vs abundance/detection-matched random
           controls INCLUDING PIE delta_p_clipped across all 3 cohorts!)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import average_precision_score

_THIS_DIR = Path(__file__).resolve().parent
_SRC_ROOT = _THIS_DIR.parent
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from evaluation.canonical_parser import ParsedCellGemmaOutput, parse_cellgemma_output
from evaluation.evaluate_stage_b3 import (
    evaluate_pathways_abundance_matched,
    reconstruct_k562_official_exact,
    summarize_decoding_defects_v13,
)
from evaluation.evaluate_stage_c_portable import resolve_file
from evaluation.stage_c_stats import (
    effective_clipped_reference,
    evaluate_e04a_pure_rank_null,
    pearson_nan,
    spearman_nan,
)
from evaluation.stage_d_part1_integrity_engine_stats import (
    _build_cohort_objects,
    _load_common,
)


def _reparse_with_conflict_policy(raw_text: str, genes: list[str], model_vocab: set[str], policy: str) -> ParsedCellGemmaOutput:
    """Apply alternative conflict policies (first_emitted | drop_contradictions | last_emitted) for NB35 sensitivity."""
    if policy == "first_emitted":
        return parse_cellgemma_output(raw_text, genes, model_vocab=model_vocab, conflict_policy="first_emitted_sign_wins")
    if policy == "drop_contradictions":
        return parse_cellgemma_output(raw_text, genes, model_vocab=model_vocab, conflict_policy="exclude_contradictory")
    if policy == "last_emitted":
        valid_set = {g.upper() for g in genes}
        raw_seq: list[tuple[str, int]] = []
        last_sign: dict[str, int] = {}
        for tok in raw_text.split():
            if len(tok) >= 2 and tok[0] in ("+", "-"):
                g = tok[1:].upper()
                if g in valid_set:
                    s = 1 if tok[0] == "+" else -1
                    raw_seq.append((g, s))
                    last_sign[g] = s
        emitted: set[str] = set()
        resolved: list[tuple[str, int]] = []
        for g, _ in raw_seq:
            if g not in emitted:
                emitted.add(g)
                resolved.append((g, last_sign[g]))
        base = parse_cellgemma_output(raw_text, genes, model_vocab=model_vocab)
        return ParsedCellGemmaOutput(
            conflict_policy="first_emitted_sign_wins",
            ordered_signed=tuple(resolved),
            pred_up=tuple(g for g, s in resolved if s > 0),
            pred_down=tuple(g for g, s in resolved if s < 0),
            contradictory_genes=base.contradictory_genes,
            n_raw_whitespace_tokens=base.n_raw_whitespace_tokens,
            n_valid_signed_emissions=base.n_valid_signed_emissions,
            n_same_sign_duplicates=base.n_same_sign_duplicates,
            n_cross_sign_contradictions=base.n_cross_sign_contradictions,
            n_oov_signed_tokens=base.n_oov_signed_tokens,
            n_in_model_vocab_not_in_eval_dataset=base.n_in_model_vocab_not_in_eval_dataset,
            n_true_model_vocab_violations=base.n_true_model_vocab_violations,
            n_bare_sign_tokens=base.n_bare_sign_tokens,
            n_invalid_nonsigned_tokens=base.n_invalid_nonsigned_tokens,
            oov_examples=base.oov_examples,
            true_model_vocab_violation_examples=base.true_model_vocab_violation_examples,
            invalid_examples=base.invalid_examples,
        )
    raise ValueError(policy)


# =============================================================================
# NB35: REFERENCE-DEPENDENCE ROBUSTNESS & LINEAGE ALIGNMENT AUDIT
# =============================================================================
def run_nb35_reference_dependence_robustness(data_root: Path, out_dir: Path, cohorts: dict[str, Any] | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    common = _load_common(data_root)
    if cohorts is None:
        cohorts = _build_cohort_objects(data_root, common)
    model_vocab = common["model_vocab"]
    cg_by_key = common["cg_by_key"]

    # 1. Disaggregated R0 -> R5 GPU Stress Curve separately by cohort & engine!
    df_stress = pd.read_csv(resolve_file(data_root, "04_splits/stage_c_s2_frozen_100_stress_curve_conditions.tsv", "stage_c_s2_frozen_100_stress_curve_conditions.tsv"), sep="\t")
    d03_in, d03_gt = cohorts["D03"]["d_in"], cohorts["D03"]["d_gt"]
    d02_in, d02_gt = cohorts["D02_Pooled"]["d_in"], cohorts["D02_Pooled"]["d_gt"]
    d01_in, d01_gt = cohorts["D01"]["d_in"], cohorts["D01"]["d_gt"]
    cids03 = cohorts["D03"]["cids"]
    tst02_g = [str(g) for g in d02_in["sealed_test_genes"].tolist()]
    f60 = [str(g) for g in d01_in["frozen60_genes"].tolist()]
    g03, g02, g01 = cohorts["D03"]["genes"], cohorts["D02_Pooled"]["genes"], cohorts["D01"]["genes"]
    g2i_map = {
        "D03_GSE273677": {g: i for i, g in enumerate(g03)},
        "D02_GSE327644": {g: i for i, g in enumerate(g02)},
        "D01_GSE314342": {g: i for i, g in enumerate(g01)},
    }

    def _exact_sp50_single(obs_res_1d: np.ndarray, g2i: dict[str, int], ordered_signed: tuple[tuple[str, int], ...], k: int = 50) -> float:
        top_idx = np.argsort(np.abs(obs_res_1d))[::-1][:k]
        obs_sgn = np.where(obs_res_1d > 0, 1, np.where(obs_res_1d < 0, -1, 0))
        top_signed = {(int(x), int(obs_sgn[x])) for x in top_idx if obs_sgn[x] != 0}
        preds_k = [(g2i[g], sgn) for g, sgn in ordered_signed if g in g2i][:k]
        return sum(1 for idx, sgn in preds_k if (idx, sgn) in top_signed) / float(k)

    # Compute each of the 600 unique (condition x ref_level) rows once, then aggregate by ALL_100 and per cohort!
    per_row_metrics: list[dict[str, Any]] = []
    for rlvl in ("R0", "R1", "R2", "R3", "R4", "R5"):
        for _, row in df_stress.iterrows():
            ds, cid, donor, st, tg = row["dataset_id"], row["condition_id"], row["donor"], row["stimulation_state"], row["perturbation_gene"]
            rec = cg_by_key[(ds, cid, rlvl)]
            eng = rec.get("inference_engine", "transformers_bf16")
            eos = 1.0 if rec.get("hit_eos") else 0.0
            if ds == "D03_GSE273677":
                idx = cids03.index(cid)
                obs_v = d03_gt["obs_delta_pb19"][idx].astype(np.float64)
                ctrl_v = d03_in[f"ctrl_pb19_{st}"].astype(np.float64)
                ref_v = d03_in["ref_R0_external_pb"].astype(np.float64) if rlvl == "R0" else d03_in[f"ref_{rlvl}_pb"].astype(np.float64)
                gs = g03
            elif ds == "D02_GSE327644":
                idx = tst02_g.index(tg)
                obs_v = d02_gt["obs_delta_pb_Ctrl"][idx].astype(np.float64)
                ctrl_v = d02_in["ctrl_pb_Ctrl"].astype(np.float64)
                ref_v = d02_in["ref_R0_external_pb"].astype(np.float64) if rlvl == "R0" else d02_in[f"ref_Ctrl_{rlvl}_pb"].astype(np.float64)
                gs = g02
            else:
                idx = f60.index(tg)
                obs_v = d01_gt[f"obs_delta_pb_{donor}"][idx].astype(np.float64)
                ctrl_v = d01_in[f"ctrl_pb_{donor}"].astype(np.float64)
                ref_v = d01_in["ref_R0_external_pb"].astype(np.float64) if rlvl == "R0" else d01_in[f"ref_LODO_{donor}_{rlvl}_pb"].astype(np.float64)
                gs = g01
            eff_r, _ = effective_clipped_reference(ctrl_v[None, :], ref_v)
            p_o = parse_cellgemma_output(rec["raw_text"], gs, model_vocab=model_vocab)
            tr_o = bool(rec.get("truncated", not rec.get("hit_eos", False)))
            d_on, _, _ = reconstruct_k562_official_exact([p_o], [tr_o], gs, ctrl_v[None, :], ref_v, apply_truncation_floor=True)
            d_off, _, _ = reconstruct_k562_official_exact([p_o], [tr_o], gs, ctrl_v[None, :], ref_v, apply_truncation_floor=False)
            per_row_metrics.append({
                "dataset_id": ds,
                "reference_level": rlvl,
                "engine": eng,
                "eos": eos,
                "r_ref_clip": pearson_nan(obs_v, eff_r[0]),
                "r_ref_unclip": pearson_nan(obs_v, ref_v),
                "r_cg_floor_on": pearson_nan(obs_v, d_on[0]),
                "r_cg_floor_off": pearson_nan(obs_v, d_off[0]),
                "sp50": _exact_sp50_single(obs_v - eff_r[0], g2i_map[ds], p_o.ordered_signed, k=50),
            })

    df_m = pd.DataFrame(per_row_metrics)
    disagg_rows = []
    for ds_scope in ("ALL_100", "D03_GSE273677", "D02_GSE327644", "D01_GSE314342"):
        sub_m = df_m if ds_scope == "ALL_100" else df_m[df_m["dataset_id"] == ds_scope]
        for rlvl in ("R0", "R1", "R2", "R3", "R4", "R5"):
            cell = sub_m[sub_m["reference_level"] == rlvl]
            disagg_rows.append({
                "cohort_scope": ds_scope,
                "reference_level": rlvl,
                "n_conditions": int(len(cell)),
                "n_transformers": int((cell["engine"] == "transformers_bf16").sum()),
                "n_vllm": int((cell["engine"] == "vllm_bf16").sum()),
                "ref_only_clipped_r": round(float(np.nanmean(cell["r_ref_clip"])), 5),
                "ref_only_unclipped_r": round(float(np.nanmean(cell["r_ref_unclip"])), 5),
                "cellgemma_official_floorON_r": round(float(np.nanmean(cell["r_cg_floor_on"])), 5),
                "cellgemma_official_floorOFF_r": round(float(np.nanmean(cell["r_cg_floor_off"])), 5),
                "cellgemma_sp50": round(float(np.mean(cell["sp50"])), 5),
                "cellgemma_eos_rate": round(float(np.mean(cell["eos"])), 4),
            })
    pd.DataFrame(disagg_rows).to_csv(out_dir / "nb35_disaggregated_stress_curve.tsv", sep="\t", index=False)

    # 2. Core Cohort Robustness: Clipping ON/OFF, 550-Floor ON/OFF, Contradiction Policy (first vs drop vs last)
    robustness = {}
    for key in ("D03", "D01", "D02_Pooled"):
        c = cohorts[key]
        obs_res = c["obs_pb"] - c["r5_eff_pb"]
        r0_eff, _ = effective_clipped_reference(c["ctrl_pb"], c["r0_pb"])
        r_b02_clip = float(np.nanmean([pearson_nan(c["obs_pb"][i], r0_eff[i]) for i in range(len(c["cids"]))]))
        r_b02_unclip = float(np.nanmean([pearson_nan(c["obs_pb"][i], c["r0_pb"]) for i in range(len(c["cids"]))]))
        r_b03_clip = float(np.nanmean([pearson_nan(c["obs_pb"][i], c["r5_eff_pb"][i]) for i in range(len(c["cids"]))]))
        r_b03_unclip = float(np.nanmean([pearson_nan(c["obs_pb"][i], c["r5_pb"][i]) for i in range(len(c["cids"]))]))

        policy_res = {}
        for pol in ("first_emitted", "drop_contradictions", "last_emitted"):
            p_list = [_reparse_with_conflict_policy(r["raw_text"], c["genes"], model_vocab, pol) for r in c["cg_r5"]]
            tr_list = [bool(r.get("truncated", not r.get("hit_eos", False))) for r in c["cg_r5"]]
            e4 = evaluate_e04a_pure_rank_null(obs_res, c["genes"], [p.ordered_signed for p in p_list], ks=(50,), n_null_draws=1000, seed=42)
            d_on = np.vstack([
                reconstruct_k562_official_exact([p_list[i]], [tr_list[i]], c["genes"], c["ctrl_pb"][i : i + 1], c["r5_pb"][i], apply_truncation_floor=True)[0][0]
                for i in range(len(c["cids"]))
            ])
            d_off = np.vstack([
                reconstruct_k562_official_exact([p_list[i]], [tr_list[i]], c["genes"], c["ctrl_pb"][i : i + 1], c["r5_pb"][i], apply_truncation_floor=False)[0][0]
                for i in range(len(c["cids"]))
            ])
            policy_res[pol] = {
                "SP50": e4["by_K"]["50"]["signed_precision"],
                "CondDir50": e4["by_K"]["50"]["conditional_directional_accuracy"],
                "official_r_550floor_ON": round(float(np.nanmean([pearson_nan(c["obs_pb"][i], d_on[i]) for i in range(len(c["cids"]))])), 5),
                "official_r_550floor_OFF": round(float(np.nanmean([pearson_nan(c["obs_pb"][i], d_off[i]) for i in range(len(c["cids"]))])), 5),
            }
        robustness[key] = {
            "clipping_sensitivity": {
                "B02_R0_clipped_r": round(r_b02_clip, 5), "B02_R0_unclipped_r": round(r_b02_unclip, 5),
                "B03_R5_clipped_r": round(r_b03_clip, 5), "B03_R5_unclipped_r": round(r_b03_unclip, 5),
            },
            "conflict_and_550floor_sensitivity": policy_res,
        }

    # 3. Reference lineage & condition-level alignment check across all 1,592 manifest rows
    man = common["manifest"]
    lineage_check = {
        "n_manifest_rows": len(man),
        "unique_control_profiles": int(man["control_profile_id"].nunique()),
        "unique_reference_sha256s": int(man["reference_sha256"].nunique()),
        "all_control_sha256_nonempty": bool(man["control_sha256"].notna().all()),
        "all_reference_sha256_nonempty": bool(man["reference_sha256"].notna().all()),
        "input_representation_locked_values": sorted(man["input_representation"].unique().tolist()),
    }

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "notebook": "NB35_reference_dependence_robustness",
        "lineage_and_alignment_check": lineage_check,
        "disaggregated_stress_curve_R0_to_R5": disagg_rows,
        "core_cohort_robustness_sensitivities": robustness,
    }
    (out_dir / "nb35_reference_robustness.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[NB35] PASSED: Disaggregated R0->R5 stress curves (D03/D02/D01) + clipping/550-floor/conflict sensitivities saved.")
    return report


# =============================================================================
# NB36: PIE & STATE DEEP SECONDARY EVALUATION AUDIT
# =============================================================================
def run_nb36_pie_state_deep_audit(data_root: Path, out_dir: Path, cohorts: dict[str, Any] | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    common = _load_common(data_root)
    if cohorts is None:
        cohorts = _build_cohort_objects(data_root, common)

    # Load Replogle/Nadig target gene set (from pie_native_r0_lineage or STATE vocab) for H4 essential/conserved stratification
    pie_r0_lin = json.loads(resolve_file(data_root, "05_references/pie_native_r0_lineage.json", "pie_native_r0_lineage.json").read_text(encoding="utf-8"))

    pie_deep = {}
    state_deep = {}
    state_per_gene_rows = []

    for key in ("D03", "D01", "D02_Pooled"):
        c = cohorts[key]
        z = np.load(c["pie_path"], allow_pickle=True)
        p_genes = [str(g).upper() for g in z["genes"].tolist()]
        p_map = {g: i for i, g in enumerate(p_genes)}
        shared = [(i, p_map[g.upper()], g.upper()) for i, g in enumerate(c["genes"]) if g.upper() in p_map]
        ci = np.array([x[0] for x in shared], dtype=int)
        pi = np.array([x[1] for x in shared], dtype=int)
        cid_to_row = {str(x): i for i, x in enumerate(z["condition_ids"].tolist())}
        rows = np.array([cid_to_row[cid] for cid in c["cids"]], dtype=int)

        dp_raw = z["delta_p_pred"][rows][:, pi].astype(np.float64)
        lfc = z["lfc_pred"][rows][:, pi].astype(np.float64)
        pde = z["p_de"][rows][:, pi].astype(np.float64)
        ctrl_mc = c["ctrl_mc"][:, ci]
        obs_mc = c["obs_mc"][:, ci]
        ctrl_ln = c["ctrl_ln"][:, ci]
        pert_ln = c["pert_lin"][:, ci]
        de_fdr = c["de_fdr"][:, ci]
        de_tst = c["de_tested"][:, ci]
        dp_clip = np.maximum(ctrl_mc + dp_raw, 0.0) - ctrl_mc
        obs_lfc = np.log2((pert_ln + 1e-4) / (ctrl_ln + 1e-4))

        # 1. Expression-decile stratification (mean ctrl_lin across conditions)
        mean_ctrl_ln = np.mean(ctrl_ln, axis=0)
        qs = np.quantile(mean_ctrl_ln, np.linspace(0, 1, 11))
        decile_rows = []
        for b in range(10):
            lo, hi = qs[b], qs[b + 1]
            m = (mean_ctrl_ln >= lo) & (mean_ctrl_ln <= hi if b == 9 else mean_ctrl_ln < hi)
            if m.sum() < 10:
                continue
            r_dec = float(np.nanmean([pearson_nan(obs_mc[i, m], dp_clip[i, m]) for i in range(len(c["cids"]))]))
            lfc_gt5 = float(np.mean(np.abs(lfc[:, m]) > 5.0))
            de_prev = float(np.mean((de_fdr[:, m] < 0.05) & de_tst[:, m]))
            decile_rows.append({
                "decile": f"D{b+1}",
                "n_genes": int(m.sum()),
                "ctrl_lin_min": round(float(lo), 5),
                "ctrl_lin_max": round(float(hi), 5),
                "frac_abs_lfc_gt5": round(lfc_gt5, 5),
                "de_prevalence": round(de_prev, 5),
                "mean_PIE_delta_p_r": round(r_dec, 5),
                "mean_p_de": round(float(np.nanmean(pde[:, m])), 5),
            })

        # 2. p_de Calibration Reliability Bins & Expected Calibration Error (ECE)
        valid_mask = de_tst & np.isfinite(de_fdr) & np.isfinite(pde)
        p_flat = np.clip(pde[valid_mask], 0.0, 1.0)
        y_flat = (de_fdr[valid_mask] < 0.05).astype(np.float64)
        bins = np.linspace(0.0, 1.0, 11)
        cal_bins = []
        ece = 0.0
        n_tot_v = len(p_flat)
        for b in range(10):
            bm = (p_flat >= bins[b]) & (p_flat <= bins[b + 1] if b == 9 else p_flat < bins[b + 1])
            cnt = int(bm.sum())
            if cnt == 0:
                continue
            conf = float(np.mean(p_flat[bm]))
            acc = float(np.mean(y_flat[bm]))
            ece += (cnt / n_tot_v) * abs(acc - conf)
            cal_bins.append({"bin": f"[{bins[b]:.1f},{bins[b+1]:.1f}]", "count": cnt, "mean_pred_p_de": round(conf, 5), "empirical_de_rate": round(acc, 5)})

        # 3. H4 Target-Class Stratification (D03: RQC vs GWAS; D01/D02: STATE-vocab essential vs non-STATE lineage)
        st_json = json.loads(c["state_path"].read_text(encoding="utf-8"))
        st_sup_set = {g.upper() for g in st_json["supported_genes"]}
        if key == "D03":
            grp_labels = c["libs"]  # "RQC" vs "GWAS"
        else:
            grp_labels = ["Essential_STATE_Overlap" if g.upper() in st_sup_set else "Lineage_NonOverlap" for g in c["tgs"]]

        h4_strata = {}
        for gl in sorted(set(grp_labels)):
            idxs = [i for i, x in enumerate(grp_labels) if x == gl]
            r_pie_g = [pearson_nan(obs_mc[i], dp_clip[i]) for i in idxs]
            r_b03_g = [pearson_nan(c["obs_pb"][i], c["r5_eff_pb"][i]) for i in idxs]
            r_b05_g = [pearson_nan(c["obs_pb"][i], c["b05_pb"][i]) for i in idxs]
            au_pde, au_dp, rhos = [], [], []
            for i in idxs:
                vm = de_tst[i] & np.isfinite(de_fdr[i]) & np.isfinite(pde[i]) & np.isfinite(dp_raw[i])
                yv = (de_fdr[i, vm] < 0.05).astype(int)
                if 1 <= yv.sum() < len(yv):
                    au_pde.append(float(average_precision_score(yv, pde[i, vm])))
                    au_dp.append(float(average_precision_score(yv, np.abs(dp_raw[i, vm]))))
                dm = de_tst[i] & (de_fdr[i] < 0.05) & np.isfinite(obs_lfc[i]) & np.isfinite(lfc[i])
                if dm.sum() >= 2:
                    rhos.append(spearman_nan(obs_lfc[i, dm], lfc[i, dm]))
            h4_strata[gl] = {
                "n_pairs": len(idxs),
                "PIE_mpc_r_mean": round(float(np.nanmean(r_pie_g)), 5),
                "PIE_p_de_auprc": round(float(np.mean(au_pde)), 5) if au_pde else None,
                "PIE_abs_delta_p_auprc": round(float(np.mean(au_dp)), 5) if au_dp else None,
                "PIE_cond_DE_spearman": round(float(np.nanmean(rhos)), 5) if rhos else None,
                "B03_R5_pb_r_mean": round(float(np.nanmean(r_b03_g)), 5),
                "B05_Ridge_pb_r_mean": round(float(np.nanmean(r_b05_g)), 5),
            }

        pie_deep[key] = {
            "n_conditions": len(c["cids"]),
            "n_shared_genes": len(shared),
            "p_de_calibration_ECE": round(float(ece), 5),
            "p_de_mean_predicted": round(float(np.mean(p_flat)), 5),
            "empirical_de_rate": round(float(np.mean(y_flat)), 5),
            "p_de_calibration_bins": cal_bins,
            "expression_decile_audit": decile_rows,
            "H4_target_class_stratification": h4_strata,
        }

        # 4. Complete STATE 28-gene per-gene audit + selection-bias test (supported vs unsupported effect size!)
        obs_l2 = np.linalg.norm(c["obs_pb"], axis=1)
        sup_mask = np.array([g.upper() in st_sup_set for g in c["tgs"]], dtype=bool)
        try:
            _, p_l2 = mannwhitneyu(obs_l2[sup_mask], obs_l2[~sup_mask], alternative="two-sided")
            p_l2 = round(float(p_l2), 5)
        except Exception:
            p_l2 = None

        se_genes = [str(g).upper() for g in st_json["st_se_genes"]]
        g2i_c = {g.upper(): i for i, g in enumerate(c["genes"])}
        sh_st = [(g2i_c[g], j) for j, g in enumerate(se_genes) if g in g2i_c]
        c_idx_st = np.array([x[0] for x in sh_st], dtype=int)
        s_idx_st = np.array([x[1] for x in sh_st], dtype=int)

        ctx_map_rev = {v: k for k, v in c["state_ctx_map"].items()}
        r0_mc_eff_st, _ = effective_clipped_reference(c["ctrl_mc"], c["r0_pie_mpc"])
        r5_mc_eff_st, _ = effective_clipped_reference(c["ctrl_mc"], c["r5_mc"])
        r0_pb_eff_st, _ = effective_clipped_reference(c["ctrl_pb"], c["r0_pb"])
        for i, tg in enumerate(c["tgs"]):
            if tg.upper() not in st_sup_set:
                continue
            if key == "D03":
                ctx_s = c["libs"][i]
            elif key == "D02_Pooled":
                ctx_s = c["states"][i]
            else:
                ctx_s = c["donors"][i]
            st_key = f"{ctx_map_rev[ctx_s]}::{tg.upper()}"
            if st_key not in st_json["st_se_deltas"]:
                continue
            v_se = np.asarray(st_json["st_se_deltas"][st_key], dtype=np.float64)[s_idx_st]
            v_hv = np.asarray(st_json["st_hvg_deltas"][st_key], dtype=np.float64)[s_idx_st]
            v_ob_mc = c["obs_mc"][i, c_idx_st]
            v_r0_mc = r0_mc_eff_st[i, c_idx_st]
            v_r5_mc = r5_mc_eff_st[i, c_idx_st]
            v_ob_pb = c["obs_pb"][i, c_idx_st]
            v_r0_pb = r0_pb_eff_st[i, c_idx_st]
            v_r5_pb = c["r5_eff_pb"][i, c_idx_st]
            state_per_gene_rows.append({
                "cohort": key, "context": ctx_s, "target_gene": tg.upper(),
                "n_shared_hvgs": len(sh_st),
                "ST_SE_r": round(pearson_nan(v_ob_mc, v_se), 5),
                "ST_HVG_r": round(pearson_nan(v_ob_mc, v_hv), 5),
                "B02_R0_r": round(pearson_nan(v_ob_mc, v_r0_mc), 5),
                "B03_R5_r": round(pearson_nan(v_ob_mc, v_r5_mc), 5),
                "ST_SE_r_pb_sens": round(pearson_nan(v_ob_pb, v_se), 5),
                "ST_HVG_r_pb_sens": round(pearson_nan(v_ob_pb, v_hv), 5),
                "B02_R0_r_pb_sens": round(pearson_nan(v_ob_pb, v_r0_pb), 5),
                "B03_R5_r_pb_sens": round(pearson_nan(v_ob_pb, v_r5_pb), 5),
                "obs_delta_L2_full": round(float(obs_l2[i]), 5),
            })

        state_deep[key] = {
            "n_supported_genes": int(st_json["n_supported"]),
            "n_unsupported_genes": int(st_json["n_unsupported"]),
            "coverage_frac": round(st_json["n_supported"] / max(st_json["n_total_genes"], 1), 4),
            "selection_bias_obs_L2_supported_mean": round(float(np.mean(obs_l2[sup_mask])), 5) if sup_mask.any() else None,
            "selection_bias_obs_L2_unsupported_mean": round(float(np.mean(obs_l2[~sup_mask])), 5) if (~sup_mask).any() else None,
            "selection_bias_mann_whitney_p": p_l2,
        }

    pd.DataFrame(state_per_gene_rows).to_csv(out_dir / "nb36_state_supported_per_gene_table.tsv", sep="\t", index=False)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "notebook": "NB36_pie_and_state_deep_audit",
        "pie_native_r0_source": pie_r0_lin,
        "pie_deep_audit": pie_deep,
        "state_deep_audit": state_deep,
        "state_n_evaluated_rows": len(state_per_gene_rows),
    }
    (out_dir / "nb36_pie_state_deep_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[NB36] PASSED: PIE p_de ECE D03={pie_deep['D03']['p_de_calibration_ECE']} D01={pie_deep['D01']['p_de_calibration_ECE']} D02={pie_deep['D02_Pooled']['p_de_calibration_ECE']} | "
        f"STATE per-gene rows={len(state_per_gene_rows)}"
    )
    return report


# =============================================================================
# NB37: BIOLOGICAL PATHWAY (INCL. PIE) & OPERATIONAL FAILURE-MODE ATLAS
# =============================================================================
def run_nb37_pathways_and_failure_atlas(data_root: Path, out_dir: Path, cohorts: dict[str, Any] | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    common = _load_common(data_root)
    if cohorts is None:
        cohorts = _build_cohort_objects(data_root, common)
    model_vocab = common["model_vocab"]
    hallmark_sets = json.loads(resolve_file(data_root, "09_analysis/nb07c_dual_scale/msigdb_hallmark_versioned.json", "msigdb_hallmark_versioned.json").read_text(encoding="utf-8"))["pathways"]
    g_by_ds = {
        "D03_GSE273677": cohorts["D03"]["genes"],
        "D02_GSE327644": cohorts["D02_Pooled"]["genes"],
        "D01_GSE314342": cohorts["D01"]["genes"],
    }

    # 1. Complete Failure-Mode Atlas across ALL 1,592 CellGemma generations!
    atlas_by_group: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for p in common["cg_bundle"]["predictions"]:
        eng = p.get("inference_engine", "transformers_bf16")
        ds = p["dataset_id"]
        rlvl = p["reference_level"]
        gs = g_by_ds[ds]
        valid_set = {g.upper() for g in gs}
        po = parse_cellgemma_output(p["raw_text"], gs, model_vocab=model_vocab)
        # Earliest rank of any contradictory gene (1-indexed among unique emitted genes)
        contra_set = set(po.contradictory_genes)
        first_contra_rank = None
        if contra_set:
            for rk, (gg, _) in enumerate(po.ordered_signed, 1):
                if gg in contra_set:
                    first_contra_rank = rk
                    break
        dup_ratio = po.n_same_sign_duplicates / max(po.n_valid_signed_emissions, 1)
        up_frac = len(po.pred_up) / max(len(po.ordered_signed), 1)
        atlas_by_group.setdefault((eng, ds, rlvl), []).append({
            "hit_eos": bool(p.get("hit_eos")),
            "truncated": bool(p.get("truncated", not p.get("hit_eos"))),
            "new_tokens": int(p.get("new_tokens", 0)),
            "n_valid_unique": len(po.ordered_signed),
            "has_contra": po.has_contradiction,
            "n_contra": po.n_cross_sign_contradictions,
            "first_contra_rank": first_contra_rank,
            "contra_in_top50": (first_contra_rank is not None and first_contra_rank <= 50),
            "dup_ratio": dup_ratio,
            "severe_dup_loop_gt30pct": dup_ratio > 0.30,
            "bare_sign_burst_ge5": po.n_bare_sign_tokens >= 5,
            "true_vocab_viol": po.n_true_model_vocab_violations,
            "missing_ds_invocab": po.n_in_model_vocab_not_in_eval_dataset,
            "up_frac": up_frac,
        })

    atlas_rows = []
    for (eng, ds, rlvl), rows in sorted(atlas_by_group.items()):
        n = len(rows)
        fc_ranks = [r["first_contra_rank"] for r in rows if r["first_contra_rank"] is not None]
        atlas_rows.append({
            "inference_engine": eng, "dataset_id": ds, "reference_level": rlvl, "n": n,
            "eos_rate": round(sum(r["hit_eos"] for r in rows) / n, 4),
            "truncation_rate": round(sum(r["truncated"] for r in rows) / n, 4),
            "mean_new_tokens": round(float(np.mean([r["new_tokens"] for r in rows])), 1),
            "mean_valid_unique_genes": round(float(np.mean([r["n_valid_unique"] for r in rows])), 1),
            "frac_contradictions": round(sum(r["has_contra"] for r in rows) / n, 4),
            "frac_contradiction_in_top50": round(sum(r["contra_in_top50"] for r in rows) / n, 4),
            "median_first_contradiction_rank": round(float(np.median(fc_ranks)), 1) if fc_ranks else None,
            "mean_duplicate_ratio": round(float(np.mean([r["dup_ratio"] for r in rows])), 4),
            "frac_severe_dup_loop_gt30pct": round(sum(r["severe_dup_loop_gt30pct"] for r in rows) / n, 4),
            "frac_bare_sign_burst_ge5": round(sum(r["bare_sign_burst_ge5"] for r in rows) / n, 4),
            "mean_up_fraction": round(float(np.mean([r["up_frac"] for r in rows])), 4),
            "total_true_vocab_violations": int(sum(r["true_vocab_viol"] for r in rows)),
            "total_dataset_missing_invocab": int(sum(r["missing_ds_invocab"] for r in rows)),
        })
    pd.DataFrame(atlas_rows).to_csv(out_dir / "nb37_failure_mode_atlas_1592.tsv", sep="\t", index=False)

    # 2. MSigDB Hallmark v2024.1 Pathway Audit INCLUDING PIE delta_p_clipped vs Abundance/Detection-Matched Random Controls!
    pie_hallmark = {}
    for key in ("D03", "D01", "D02_Pooled"):
        c = cohorts[key]
        z = np.load(c["pie_path"], allow_pickle=True)
        p_genes = [str(g).upper() for g in z["genes"].tolist()]
        p_map = {g: i for i, g in enumerate(p_genes)}
        shared = [(i, p_map[g.upper()], g.upper()) for i, g in enumerate(c["genes"]) if g.upper() in p_map]
        ci = np.array([x[0] for x in shared], dtype=int)
        pi = np.array([x[1] for x in shared], dtype=int)
        sh_names = [x[2] for x in shared]
        cid_to_row = {str(x): i for i, x in enumerate(z["condition_ids"].tolist())}
        rows = np.array([cid_to_row[cid] for cid in c["cids"]], dtype=int)
        dp_raw = z["delta_p_pred"][rows][:, pi].astype(np.float64)
        ctrl_mc = c["ctrl_mc"][:, ci]
        obs_mc = c["obs_mc"][:, ci]
        dp_clip = np.maximum(ctrl_mc + dp_raw, 0.0) - ctrl_mc

        if key == "D03":
            det_v = 0.5 * (c["d_in"]["ctrl_det36_GWAS"].astype(np.float64) + c["d_in"]["ctrl_det36_RQC"].astype(np.float64))
        elif key == "D02_Pooled":
            det_v = 0.5 * (c["d_in"]["ctrl_det_Ctrl"].astype(np.float64) + c["d_in"]["ctrl_det_LPS"].astype(np.float64))
        else:
            det_v = np.mean([c["d_in"][f"ctrl_det_{d}"].astype(np.float64) for d in ("D1", "D2", "D3", "D4")], axis=0)
        mean_ctrl_sh = np.mean(ctrl_mc, axis=0)
        det_sh = det_v[ci]

        pw_pie = evaluate_pathways_abundance_matched(obs_mc, dp_clip, sh_names, hallmark_sets, mean_ctrl_sh, det_sh, min_genes=15, n_boot=500, n_rand_sets=50)
        pw_b05 = evaluate_pathways_abundance_matched(obs_mc, c["b05_mc"][:, ci], sh_names, hallmark_sets, mean_ctrl_sh, det_sh, min_genes=15, n_boot=500, n_rand_sets=50)

        def _sum_pw(pw_d):
            rs = [v["r"] for v in pw_d.values() if v["r"] is not None]
            rrs = [v["matched_random_r_mean"] for v in pw_d.values() if v["matched_random_r_mean"] is not None]
            sig = [k for k, v in pw_d.items() if v["bh_fdr_q"] is not None and v["bh_fdr_q"] < 0.05]
            pos = [k for k in sig if (pw_d[k]["r"] or 0) > 0]
            beat_rand = [k for k, v in pw_d.items() if v["r"] is not None and v["matched_random_r_p95"] is not None and v["r"] > v["matched_random_r_p95"]]
            top5 = sorted([(k, v["r"], v["bh_fdr_q"], v["matched_random_r_mean"]) for k, v in pw_d.items() if v["r"] is not None], key=lambda x: -x[1])[:5]
            return {
                "n_evaluated": len(rs),
                "mean_hallmark_r": round(float(np.mean(rs)), 4) if rs else None,
                "mean_matched_random_r": round(float(np.mean(rrs)), 4) if rrs else None,
                "n_fdr05_significant": len(sig),
                "n_fdr05_positive": len(pos),
                "n_exceed_matched_random_p95": len(beat_rand),
                "top5": top5,
            }

        pie_hallmark[key] = {
            "PIE_delta_p_clipped_mpc": _sum_pw(pw_pie),
            "B05_Ridge_R5_mpc": _sum_pw(pw_b05),
        }

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "notebook": "NB37_pathways_and_failure_atlas",
        "failure_mode_atlas_1592": atlas_rows,
        "pie_vs_ridge_msigdb_hallmark_v2024_1_mpc": pie_hallmark,
    }
    (out_dir / "nb37_pathways_and_failure_atlas.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[NB37] PASSED: 1,592-output Failure Atlas saved | PIE Hallmark mean_r (vs rand): "
        f"D03={pie_hallmark['D03']['PIE_delta_p_clipped_mpc']['mean_hallmark_r']} ({pie_hallmark['D03']['PIE_delta_p_clipped_mpc']['mean_matched_random_r']}) | "
        f"D01={pie_hallmark['D01']['PIE_delta_p_clipped_mpc']['mean_hallmark_r']} ({pie_hallmark['D01']['PIE_delta_p_clipped_mpc']['mean_matched_random_r']}) | "
        f"D02={pie_hallmark['D02_Pooled']['PIE_delta_p_clipped_mpc']['mean_hallmark_r']} ({pie_hallmark['D02_Pooled']['PIE_delta_p_clipped_mpc']['mean_matched_random_r']})"
    )
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out-dir", type=Path, default=Path("stage_d_audit"))
    ap.add_argument("--steps", nargs="+", default=["nb35", "nb36", "nb37"])
    args = ap.parse_args()
    cohorts = _build_cohort_objects(args.data_root, _load_common(args.data_root))
    if "nb35" in args.steps:
        run_nb35_reference_dependence_robustness(args.data_root, args.out_dir, cohorts)
    if "nb36" in args.steps:
        run_nb36_pie_state_deep_audit(args.data_root, args.out_dir, cohorts)
    if "nb37" in args.steps:
        run_nb37_pathways_and_failure_atlas(args.data_root, args.out_dir, cohorts)


if __name__ == "__main__":
    main()
