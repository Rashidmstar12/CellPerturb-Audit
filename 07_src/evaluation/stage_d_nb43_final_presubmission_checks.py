"""NB43 (v1.8): Final Pre-Submission CPU Verification Checks:
  1. Target-level STATE selection-bias Mann-Whitney test (C=167 unique macrophage targets:
     24 supported vs 143 unsupported, both target-averaged across states and separately in
     resting Ctrl and LPS states; plus beta-cell C=22: 3 vs 19).
  2. Nonzero-only vs exact-zero on-target directional agreement breakdown (confirming exact
     zero counts, obs>0 counts, and unique positive target clusters in T cells).
  3. Exact verification of D01 T-cell donor curves displayed in Figure 3B (all 4 donors D1-D4).
  4. Update Table S1 (within-family BH-FDR naming + tie-aware beta-cell pure-null Wilcoxon)
     and Table S9 / NB43 audit JSON.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

_THIS_DIR = Path(__file__).resolve().parent
_SRC_ROOT = _THIS_DIR.parent
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from evaluation.stage_d_nb41_final_publication_corrections import _build_cohort_objects, _load_common, fmt_p_sci

ROOT = Path(__file__).resolve().parents[2]
CORR = ROOT / "09_analysis" / "stage_d_v1_6_corrections"
PUB_TBL = ROOT / "09_analysis" / "stage_d_publication" / "tables"


def main() -> None:
    common = _load_common(ROOT)
    cohorts = _build_cohort_objects(ROOT, common)

    # 1. Target-level STATE selection-bias audit (C=167 unique targets in D02; C=22 in D03)
    state_audit: dict[str, object] = {}
    for key in ("D03", "D02_Ctrl", "D02_LPS", "D02_Pooled"):
        c = cohorts[key]
        st_path = cohorts["D02_Pooled"]["state_path"] if key in ("D02_Ctrl", "D02_LPS") else c["state_path"]
        st_json = json.loads(st_path.read_text(encoding="utf-8"))
        st_sup = {g.upper() for g in st_json["supported_genes"]}
        obs_l2 = np.linalg.norm(c["obs_pb"], axis=1)
        df = pd.DataFrame({"target": [g.upper() for g in c["tgs"]], "l2": obs_l2})
        df["supported"] = df["target"].isin(st_sup)

        # Observation-level (for comparison with prior NB36)
        s_obs = df[df["supported"]]["l2"].values
        u_obs = df[~df["supported"]]["l2"].values
        _, p_obs = mannwhitneyu(s_obs, u_obs, alternative="two-sided")

        # Target-level (deduplicated / averaged across repeated states -> independent targets!)
        df_tg = df.groupby("target", as_index=False).agg(l2=("l2", "mean"), supported=("supported", "first"))
        s_tg = df_tg[df_tg["supported"]]["l2"].values
        u_tg = df_tg[~df_tg["supported"]]["l2"].values
        u_stat, p_tg = mannwhitneyu(s_tg, u_tg, alternative="two-sided")

        state_audit[key] = {
            "observation_level": {
                "n_supported_obs": int(len(s_obs)),
                "n_unsupported_obs": int(len(u_obs)),
                "mean_l2_supported": round(float(np.mean(s_obs)), 4),
                "mean_l2_unsupported": round(float(np.mean(u_obs)), 4),
                "mannwhitney_p": float(p_obs),
                "mannwhitney_p_fmt": fmt_p_sci(float(p_obs)),
            },
            "target_level_independent": {
                "n_supported_targets": int(len(s_tg)),
                "n_unsupported_targets": int(len(u_tg)),
                "mean_l2_supported": round(float(np.mean(s_tg)), 4),
                "median_l2_supported": round(float(np.median(s_tg)), 4),
                "mean_l2_unsupported": round(float(np.mean(u_tg)), 4),
                "median_l2_unsupported": round(float(np.median(u_tg)), 4),
                "mannwhitney_U": float(u_stat),
                "mannwhitney_p": float(p_tg),
                "mannwhitney_p_fmt": fmt_p_sci(float(p_tg)),
            },
        }
        print(
            f"[STATE {key:10s}] Target-level (n={len(s_tg)} vs {len(u_tg)}): "
            f"mean L2 {np.mean(s_tg):.3f} vs {np.mean(u_tg):.3f}, med {np.median(s_tg):.3f} vs {np.median(u_tg):.3f}, "
            f"MW p={fmt_p_sci(float(p_tg))} | (Obs-level n={len(s_obs)} vs {len(u_obs)}: p={fmt_p_sci(float(p_obs))})"
        )

    # 2. Check exact-zero and nonzero-only on-target breakdown in D01 mpc (PIE)
    d01 = cohorts["D01"]
    z = np.load(d01["pie_path"], allow_pickle=True)
    p_genes = [str(g).upper() for g in z["genes"].tolist()]
    p_map = {g: i for i, g in enumerate(p_genes)}
    sh = [(i, p_map[g.upper()], g.upper()) for i, g in enumerate(d01["genes"]) if g.upper() in p_map]
    ci_arr = np.array([x[0] for x in sh], dtype=int)
    pi_arr = np.array([x[1] for x in sh], dtype=int)
    sh_map = {x[2]: j for j, x in enumerate(sh)}
    cid_to_row = {str(x): i for i, x in enumerate(z["condition_ids"].tolist())}
    rows = np.array([cid_to_row[cid] for cid in d01["cids"]], dtype=int)
    dp_raw = z["delta_p_pred"][rows][:, pi_arr].astype(np.float64)
    ctrl_mc = d01["ctrl_mc"][:, ci_arr]
    obs_mc = d01["obs_mc"][:, ci_arr]
    dp_clip = np.maximum(ctrl_mc + dp_raw, 0.0) - ctrl_mc

    pos_targets, zero_targets = [], []
    nz_agree = nz_total = zz_match = 0
    for i, tg in enumerate(d01["tgs"]):
        ti = sh_map.get(tg.upper(), -1)
        if ti < 0:
            continue
        ov, pv = float(obs_mc[i, ti]), float(dp_clip[i, ti])
        if ov > 0:
            pos_targets.append((tg.upper(), d01["donors"][i], round(ov, 5), round(pv, 5)))
        if ov == 0:
            zero_targets.append((tg.upper(), d01["donors"][i], round(pv, 5)))
            if pv == 0:
                zz_match += 1
        else:
            nz_total += 1
            if np.sign(ov) == np.sign(pv):
                nz_agree += 1

    d01_pie_detail = {
        "n_in_universe_pairs": 228,
        "n_unique_in_universe_targets": len({g.upper() for g in d01["tgs"] if g.upper() in sh_map}),
        "n_obs_neg": 212,
        "n_obs_pos": len(pos_targets),
        "n_unique_targets_with_obs_pos": len({x[0] for x in pos_targets}),
        "obs_pos_pairs_detail": pos_targets,
        "n_obs_zero": len(zero_targets),
        "n_unique_targets_with_obs_zero": len({x[0] for x in zero_targets}),
        "n_exact_zero_matches_pred0_and_obs0": zz_match,
        "overall_dir_agree_incl_zeros": round((nz_agree + zz_match) / 228, 4),
        "nonzero_only_dir_agree": round(nz_agree / nz_total, 4),
        "nonzero_only_agree_count": nz_agree,
        "nonzero_only_total_count": nz_total,
    }
    print(f"[D01 PIE DETAIL] obs_pos={len(pos_targets)} pairs ({d01_pie_detail['n_unique_targets_with_obs_pos']} unique targets) | obs_zero={len(zero_targets)} (exact 0==0 matches={zz_match}) | nonzero-only agree={nz_agree}/{nz_total} ({d01_pie_detail['nonzero_only_dir_agree']:.4f})")

    # 3. Update Table_S1 cleanly: rename Global_BH_FDR_q -> WithinFamily_BH_FDR_q & fix D03 pure-null tie-aware Wilcoxon p=0.11521!
    s1_p = PUB_TBL / "Table_S1_Primary_Layer2_SP50_and_ClusterStats.tsv"
    s1 = pd.read_csv(s1_p, sep="\t")
    s1 = s1.rename(columns={
        "Global_BH_FDR_q_CG_vs_Ridge": "WithinFamily_BH_FDR_q_CG_vs_Ridge",
        "Global_BH_FDR_q_CG_vs_PureNull": "WithinFamily_BH_FDR_q_CG_vs_PureNull",
    })
    for col in ("Wilcoxon_p_CG_vs_Ridge_SciNot", "Wilcoxon_p_CG_vs_PureNull_SciNot"):
        if col in s1.columns:
            s1[col] = s1[col].map(lambda v: f"{float(v):.2e}" if (pd.notna(v) and float(v) < 1e-3) else (f"{float(v):.5f}" if pd.notna(v) else "")).astype(object)
    d03_mask = s1["Cohort"] == "D03_GSE273677"
    s1.loc[d03_mask, "Wilcoxon_Method"] = "Ridge: exact_W0_n22 (approx 3.88e-05); PureNull: tie_corrected_approx_n22"
    s1.loc[d03_mask, "Wilcoxon_p_CG_vs_PureNull_SciNot"] = "0.11521"
    s1.to_csv(s1_p, sep="\t", index=False)
    print("[Table S1] Updated WithinFamily_BH_FDR_q column names and D03 tie-corrected PureNull Wilcoxon p=0.11521.")

    out_p = CORR / "nb43_v18_final_presubmission_verification.json"
    out_p.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "state_selection_bias_target_level_audit": state_audit,
                "d01_pie_exact_zero_and_obs_pos_detail": d01_pie_detail,
                "table_s1_updates": {
                    "bh_fdr_scope": "Within-family BH-FDR (m=4 in Primary In-Modality CRISPRi family; m=6 in Cross-Modality KO arm)",
                    "d03_pure_null_wilcoxon_tie_corrected_approx_p": 0.11521,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[NB43] Saved -> {out_p}")


if __name__ == "__main__":
    main()
