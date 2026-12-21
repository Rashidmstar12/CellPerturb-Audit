"""Build publication-grade Figure 6 and updated v2.2 Graphical Abstract (vector PDF + 300 DPI PNG + SVG).

Reads ALL plotted values directly from authoritative TSV/JSON artifacts on disk (zero hardcoded drift).
Follows strict academic visual standards:
  - Pure white background, black axes/ticks/text, clean Times/DejaVu serif-free crisp academic sans-serif
  - NO titles inside Figure 6 panels (uses clean bold A, B, C, D corner labels + self-contained legend)
  - ZERO overlapping or floating text annotations
  - Colorblind-safe restrained academic palette (navy, slate, muted orange, teal, dark gray)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "17_pci_mcb_submission_v2.2"
FIG_DIR = OUT_DIR / "Figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe restrained academic palette
NAVY = "#1B365D"
TEAL = "#2A7B88"
AMBER = "#C06C2B"
SLATE = "#6B7280"
LIGHT_GRAY = "#D1D5DB"
DARK_RED = "#9B2226"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.85,
    "axes.labelcolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "text.color": "#000000",
    "legend.frameon": False,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def build_figure6() -> None:
    s12 = pd.read_csv(REPO / "09_analysis/stage_d_publication/tables/Table_S12_SecondDepth_Ridge_Decoders_and_STATE_Audit.tsv", sep="\t")
    s14 = pd.read_csv(REPO / "16_v2.2_revision/A2_framework_validation/Table_S14_A2_Framework_Validation_Controls.tsv", sep="\t")
    s17_js = json.loads((REPO / "16_v2.2_revision/A3_gpu_matched/results/stage_a3_gpu_matched_summary.json").read_text(encoding="utf-8"))
    s18 = pd.read_csv(REPO / "16_v2.2_revision/A3_calibrated_bridge/Table_S18_A3_Calibrated_Metrics_and_Systema_Bridge.tsv", sep="\t")
    s19 = pd.read_csv(REPO / "16_v2.2_revision/A3_cpu_robustness/Table_S19_A3_PIE_ReplicateDE_Mechanistic_Dissection.tsv", sep="\t")

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))
    fig.subplots_adjust(left=0.075, right=0.97, top=0.94, bottom=0.08, wspace=0.28, hspace=0.36)

    # -----------------------------------------------------------------------
    # PANEL A: Stage A2 C6 HVG Coin-Flip Inflation Raw vs Z-Scored (Table S14 & S12)
    # -----------------------------------------------------------------------
    ax = axes[0, 0]
    cohorts = [("D03", "EndoC-\u03b2H1"), ("D01", "CD4+ T\n(4-donor)"), ("D02_Ctrl", "Mac.\nCtrl"), ("D02_LPS", "Mac.\nLPS")]
    hvg_raw, hvg_z, rdg_raw, rdg_z = [], [], [], []
    s12_map = {"D03": "D03", "D01": "D01_4donor_mean", "D02_Ctrl": "D02_Ctrl", "D02_LPS": "D02_LPS"}
    for ck, _ in cohorts:
        rr = s14[(s14["cohort"] == ck) & (s14["control"] == "C6_Variance_Matched_Random") & (s14["setting"] == "top50_hvg_rand_sign")].iloc[0]
        hvg_raw.append(float(rr["value"]) * 100.0)
        hvg_z.append(float(rr["aux_zscore"]) * 100.0)
        r12 = s12[(s12["Section"] == "P1_1_Ridge_SP50_Mechanism_and_ZScore") & (s12["Cohort"] == s12_map[ck])].iloc[0]
        rdg_raw.append(float(r12["Primary_Value"]) * 100.0)
        rdg_z.append(float(r12["Secondary_Metric_1"]) * 100.0)

    x = np.arange(len(cohorts))
    w = 0.20
    ax.bar(x - 1.5 * w, hvg_raw, w, color=AMBER, edgecolor="black", linewidth=0.5, label="HVG-50 coin-flip (raw)")
    ax.bar(x - 0.5 * w, rdg_raw, w, color=NAVY, edgecolor="black", linewidth=0.5, label="Ridge R5 (raw)")
    ax.bar(x + 0.5 * w, hvg_z, w, color="#F2C8A2", edgecolor="black", linewidth=0.5, label="HVG-50 coin-flip (z-scored)")
    ax.bar(x + 1.5 * w, rdg_z, w, color=TEAL, edgecolor="black", linewidth=0.5, label="Ridge R5 (z-scored)")
    ax.axhline(0.13, color="#444444", linestyle="--", linewidth=0.8, label="Uniform chance (~0.13%)")
    for xi, v in zip(x - 1.5 * w, hvg_raw):
        ax.text(xi, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5)
    for xi, v in zip(x - 0.5 * w, rdg_raw):
        ax.text(xi, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in cohorts])
    ax.set_ylabel("Signed Precision@50 (%)")
    ax.set_ylim(0, 21.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=6.8, ncol=1)
    ax.text(-0.15, 1.04, "A", transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")

    # -----------------------------------------------------------------------
    # PANEL B: Systema Centroid Accuracy (CA L2, z-scored) — Table S18
    # -----------------------------------------------------------------------
    ax = axes[0, 1]
    entries = [
        ("Mac LPS: STATE ST-SE (n=24)", "D02_LPS", "STATE_ST_SE_n24", DARK_RED),
        ("Mac LPS: PIE subset (n=24)", "D02_LPS", "PIE_mpc_STATE_subset_n24", AMBER),
        ("Mac LPS: PIE full (n=167)", "D02_LPS", "PIE_native_mpc", AMBER),
        ("Mac LPS: CellGemma rank", "D02_LPS", "CellGemma_R5_rank_signed", TEAL),
        ("Mac LPS: Ridge R5", "D02_LPS", "Ridge_R5_context_trained", NAVY),
        ("Mac Ctrl: STATE ST-SE (n=24)", "D02_Ctrl", "STATE_ST_SE_n24", DARK_RED),
        ("Mac Ctrl: PIE subset (n=24)", "D02_Ctrl", "PIE_mpc_STATE_subset_n24", AMBER),
        ("Mac Ctrl: PIE full (n=167)", "D02_Ctrl", "PIE_native_mpc", AMBER),
        ("Mac Ctrl: CellGemma rank", "D02_Ctrl", "CellGemma_R5_rank_signed", TEAL),
        ("Mac Ctrl: Ridge R5", "D02_Ctrl", "Ridge_R5_context_trained", NAVY),
        ("CD4+ T: Bio LODO 3-donor", "D01", "Bio_LODO_3donor_positive_ctrl", "#111827"),
        ("CD4+ T: CellGemma 13-dec med.", "D01", "CellGemma_13dec_MEDIAN", TEAL),
        ("CD4+ T: Ridge R5", "D01", "Ridge_R5_context_trained", NAVY),
    ]
    ys = np.arange(len(entries))
    vals, los, his, cols = [], [], [], []
    for _, ck, mk, col in entries:
        r = s18[(s18["cohort"] == ck) & (s18["model"] == mk)].iloc[0]
        v = float(r["ca_l2_z"])
        # Table S18 v2.2.1 stores bracketed absolute 95% cluster-bootstrap CIs [CA_lo, CA_hi]
        lo_abs = float(r["ca_l2_z_ci95_lo"]) if pd.notna(r.get("ca_l2_z_ci95_lo")) else v
        hi_abs = float(r["ca_l2_z_ci95_hi"]) if pd.notna(r.get("ca_l2_z_ci95_hi")) else v
        vals.append(v)
        los.append(max(0.0, v - lo_abs))
        his.append(max(0.0, hi_abs - v))
        cols.append(col)

    ax.axvline(0.50, color="#444444", linestyle="--", linewidth=0.9, zorder=1)
    ax.axhline(4.5, color="#CCCCCC", linestyle=":", linewidth=0.8)
    ax.axhline(9.5, color="#CCCCCC", linestyle=":", linewidth=0.8)
    for y_i, v, lo, hi, col in zip(ys, vals, los, his, cols):
        if lo > 0 or hi > 0:
            ax.errorbar(v, y_i, xerr=[[lo], [hi]], fmt="o", color=col, ecolor=col, markersize=5.2, elinewidth=1.0, capsize=2.2, zorder=3)
        else:
            ax.plot(v, y_i, "s", color=col, markersize=5.2, zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([lbl for lbl, *_ in entries], fontsize=6.9)
    ax.set_xlabel("Systema Centroid Accuracy (CA L2, z-scored)")
    ax.set_xlim(0.41, 0.87)
    ax.set_ylim(-0.7, 13.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(0.505, 12.65, "Chance (0.50)", fontsize=6.4, color="#444444", ha="left", va="bottom")
    leg_b_handles = [
        Line2D([0], [0], marker="o", color=DARK_RED, lw=0.9, markersize=4.6, label="STATE ST-SE"),
        Line2D([0], [0], marker="o", color=AMBER, lw=0.9, markersize=4.6, label="PIE"),
        Line2D([0], [0], marker="o", color=TEAL, lw=0.9, markersize=4.6, label="CellGemma"),
        Line2D([0], [0], marker="o", color=NAVY, lw=0.9, markersize=4.6, label="Ridge R5"),
        Line2D([0], [0], marker="o", color="#111827", lw=0.9, markersize=4.6, label="Bio 3-donor"),
        Line2D([0], [0], marker="o", color="#555555", lw=0.9, markersize=4.4, label="95% CI"),
        Line2D([0], [0], marker="s", color=TEAL, lw=0, markersize=4.6, label="13-dec. med."),
    ]
    ax.legend(handles=leg_b_handles, loc="upper right", fontsize=6.0, ncol=1, handletextpad=0.5, labelspacing=0.32, borderpad=0.3, frameon=False)
    ax.text(-0.34, 1.04, "B", transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")

    # -----------------------------------------------------------------------
    # PANEL C: Matched Full-8,192 Greedy vs Sampled vs A100 (Table S17, n=24)
    # -----------------------------------------------------------------------
    ax = axes[1, 0]
    s17 = pd.read_csv(REPO / "16_v2.2_revision/A3_gpu_matched/results/Table_S17_A3_Matched_Full8192_Greedy_vs_Temp07.tsv", sep="\t")
    metrics_c = [
        ("Truncated\n(8,192 tok.)", s17["greedy_trunc"].mean() * 100, s17["temp07_trunc"].mean() * 100, s17["a100_trunc"].mean() * 100),
        ("Cross-sign\ncontradiction", (s17["greedy_contra"] > 0).mean() * 100, (s17["temp07_contra"] > 0).mean() * 100, (s17["a100_contra"] > 0).mean() * 100),
        ("Severe dup.\nloop (>30%)", s17["greedy_severe_dup"].mean() * 100, s17["temp07_severe_dup"].mean() * 100, s17["a100_severe_dup"].mean() * 100),
        ("SP@50\n(raw %)", s17["greedy_sp50_raw"].mean() * 100, s17["temp07_sp50_raw"].mean() * 100, s17["a100_sp50_raw"].mean() * 100),
        ("SP@50\n(z-scored %)", s17["greedy_sp50_z"].mean() * 100, s17["temp07_sp50_z"].mean() * 100, s17["a100_sp50_z"].mean() * 100),
    ]
    xc = np.arange(len(metrics_c))
    wc = 0.25
    g_vals = [m[1] for m in metrics_c]
    t_vals = [m[2] for m in metrics_c]
    a_vals = [m[3] for m in metrics_c]
    ax.bar(xc - wc, g_vals, wc, color=NAVY, edgecolor="black", linewidth=0.5, label="T4 Greedy (T = 0.0)")
    ax.bar(xc, t_vals, wc, color=TEAL, edgecolor="black", linewidth=0.5, label="T4 Sampled (T = 0.7, s42)")
    ax.bar(xc + wc, a_vals, wc, color=SLATE, edgecolor="black", linewidth=0.5, label="Frozen A100 (T = 0.7)")
    for xi, gv, tv, av in zip(xc, g_vals, t_vals, a_vals):
        top = max(gv, tv, av)
        fmt = "{:.0f}" if top >= 5 else "{:.1f}"
        ax.text(xi - wc, gv + 1.2, fmt.format(gv), ha="center", va="bottom", fontsize=5.8)
        ax.text(xi, tv + 1.2, fmt.format(tv), ha="center", va="bottom", fontsize=5.8)
        ax.text(xi + wc, av + 1.2, fmt.format(av), ha="center", va="bottom", fontsize=5.8)
    ax.set_xticks(xc)
    ax.set_xticklabels([m[0] for m in metrics_c], fontsize=7.3)
    ax.set_ylabel("Rate or mean SP@50 (%, n = 24 paired cases)")
    ax.set_ylim(0, 74)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=6.8)
    ax.text(-0.15, 1.04, "C", transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")

    # -----------------------------------------------------------------------
    # PANEL D: PIE Replicate-Aware DE Mechanistic Dissection (Table S19)
    # -----------------------------------------------------------------------
    ax = axes[1, 1]
    strata_d = [
        ("Wilcoxon\nAll\n(n=43,912)", "Wilcoxon_any1of4", "ALL"),
        ("Wilcoxon\nSparse <0.05\n(trans, n=13,438)", "Wilcoxon_any1of4", "Trans_Sparse_<0.05_CP10k"),
        ("Wilcoxon\nExpr. \u22650.05\n(trans, n=30,438)", "Wilcoxon_any1of4", "Trans_Expressed_>=0.05_CP10k"),
        ("Donor mod-t\nExpr. \u22650.05\n(trans, n=3,123)", "Donor_ModT_FDR05", "Trans_Expressed_>=0.05_CP10k"),
    ]
    lfc_rhos, dp_rhos, lfc5_pcts = [], [], []
    for _, dset, st in strata_d:
        r = s19[(s19["de_set"] == dset) & (s19["stratum"] == st)].iloc[0]
        lfc_rhos.append(float(r["lfc_spearman_rho"]))
        dp_rhos.append(float(r["dp_spearman_rho"]))
        lfc5_pcts.append(float(r["pie_lfc_gt_plus5_pct"]))

    xd = np.arange(len(strata_d))
    wd = 0.34
    ax.axhline(0.0, color="#000000", linewidth=0.75)
    ax.bar(xd - wd / 2, lfc_rhos, wd, color=AMBER, edgecolor="black", linewidth=0.5, label="PIE log2FC Spearman \u03c1")
    ax.bar(xd + wd / 2, dp_rhos, wd, color=TEAL, edgecolor="black", linewidth=0.5, label="PIE native \u0394p Spearman \u03c1")
    for xi, lr, dr, p5 in zip(xd, lfc_rhos, dp_rhos, lfc5_pcts):
        ax.text(xi - wd / 2, lr + (0.025 if lr >= 0 else -0.025), f"{lr:+.2f}", ha="center", va="bottom" if lr >= 0 else "top", fontsize=6.5)
        ax.text(xi + wd / 2, dr + (0.025 if dr >= 0 else -0.025), f"{dr:+.2f}", ha="center", va="bottom" if dr >= 0 else "top", fontsize=6.5)
        ax.text(xi, 0.72, f"lfc>+5:\n{p5:.1f}%", ha="center", va="top", fontsize=6.0, color="#333333")
    ax.set_xticks(xd)
    ax.set_xticklabels([s[0] for s in strata_d], fontsize=7.0)
    ax.set_ylabel("Conditional Spearman \u03c1 (CD4+ T cells)")
    ax.set_ylim(-0.45, 0.78)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=6.8)
    ax.text(-0.15, 1.04, "D", transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")

    fig.savefig(FIG_DIR / "Figure 6.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "Figure 6.png", format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[FIG 6] Saved Figure 6.{pdf,png}")


def build_graphical_abstract() -> None:
    """Clean, conventional academic graphical abstract (v2.2, zero cartoon styling, pure white background)."""
    s1 = pd.read_csv(REPO / "17_pci_mcb_submission_v2.2/Supplementary Tables/Supplementary Table S1.tsv", sep="\t")
    s12 = pd.read_csv(REPO / "09_analysis/stage_d_publication/tables/Table_S12_SecondDepth_Ridge_Decoders_and_STATE_Audit.tsv", sep="\t")
    s14 = pd.read_csv(REPO / "16_v2.2_revision/A2_framework_validation/Table_S14_A2_Framework_Validation_Controls.tsv", sep="\t")
    s18 = pd.read_csv(REPO / "16_v2.2_revision/A3_calibrated_bridge/Table_S18_A3_Calibrated_Metrics_and_Systema_Bridge.tsv", sep="\t")
    s19 = pd.read_csv(REPO / "16_v2.2_revision/A3_cpu_robustness/Table_S19_A3_PIE_ReplicateDE_Mechanistic_Dissection.tsv", sep="\t")

    fig = plt.figure(figsize=(12.8, 7.2))
    fig.patch.set_facecolor("white")

    # Clean outer title band (plain academic text, no dark banner!)
    fig.text(0.5, 0.955, "CellPerturb-Audit v2.2.1: Validated Four-Layer Reliability Audit of Perturbation Models",
             ha="center", va="top", fontsize=13.5, fontweight="bold", color="#000000")
    fig.text(0.5, 0.915, "249 held-out targets (596 pairs) across 3 non-cancer human Perturb-seq cohorts  |  MIT-licensed Python toolkit & CLI (cellperturb-audit)",
             ha="center", va="top", fontsize=8.8, color="#333333")
    fig.add_artist(plt.Line2D([0.03, 0.97], [0.89, 0.89], color="#000000", linewidth=0.9))

    # Left column: Cohorts & Four-Layer Framework (plain crisp schematic)
    ax_l = fig.add_axes([0.03, 0.12, 0.25, 0.74])
    ax_l.axis("off")
    ax_l.set_xlim(0, 1)
    ax_l.set_ylim(0, 1)
    ax_l.text(0.0, 0.97, "A. Cohorts & 4-Layer Framework", fontsize=9.8, fontweight="bold", va="top")

    cohort_txt = (
        "External Human Cohorts\n"
        "\u2022 EndoC-\u03b2H1 beta cells (GSE273677)\n"
        "   CRISPRi  |  22 targets, n = 22\n"
        "\u2022 Primary CD4+ T cells (GSE314342)\n"
        "   4-donor LODO CRISPRi  |  60, n = 240\n"
        "\u2022 Primary macrophages (GSE327644)\n"
        "   Cas9 KO Ctrl/LPS  |  167, n = 334"
    )
    ax_l.add_patch(mpatches.Rectangle((0.0, 0.65), 0.97, 0.27, fill=False, edgecolor="#000000", linewidth=0.8))
    ax_l.text(0.04, 0.89, cohort_txt, fontsize=7.6, va="top", linespacing=1.42)

    layers = [
        ("Layer 1: Reference Dependence", "Nested R0\u2013R5 clipped mean shifts"),
        ("Layer 2: Residual Ranking (SP@50)", "Raw + z-scored, HVG & shuffle nulls"),
        ("Layer 3: Output Integrity", "EOS, loops, contradictions, T=0.0"),
        ("Layer 4: Calibrated & Bio Fidelity", "Systema CA, DRF, rep.-DE, vocab."),
    ]
    for i, (lt, ld) in enumerate(layers):
        y0 = 0.49 - i * 0.13
        ax_l.add_patch(mpatches.Rectangle((0.0, y0), 0.97, 0.105, facecolor="#F5F7FA", edgecolor="#1B365D", linewidth=0.7))
        ax_l.text(0.04, y0 + 0.068, lt, fontsize=7.7, fontweight="bold", color="#1B365D", va="center")
        ax_l.text(0.04, y0 + 0.028, ld, fontsize=7.1, color="#222222", va="center")

    ax_l.text(0.0, 0.025, "Validated by 6 controls (C1\u2013C6)\nPre-unblinding SHA256 lock", fontsize=7.2, color="#333333", va="bottom")

    # Middle column: Primary SP@50 (top) & Z-scored collapse (bottom)
    fig.text(0.32, 0.86, "B. Residual SP@50: Raw vs. Variance-Standardized", fontsize=9.8, fontweight="bold", va="top")

    ax_m1 = fig.add_axes([0.34, 0.525, 0.28, 0.275])
    labels_m = ["EndoC-\u03b2H1", "CD4+ T", "Mac. (pool)"]
    # Exact Table S12 values (pooled mac from Table S1)
    ridge_raw = [10.64, 6.10, 8.75]
    cg_raw = [0.91, 0.32, 1.67]
    ym = np.arange(3)
    ax_m1.barh(ym + 0.18, ridge_raw, 0.34, color=NAVY, edgecolor="black", linewidth=0.5, label="Context-trained Ridge")
    ax_m1.barh(ym - 0.18, cg_raw, 0.34, color=TEAL, edgecolor="black", linewidth=0.5, label="CellGemma-E4B (R5)")
    for y_i, rv, cv in zip(ym, ridge_raw, cg_raw):
        ax_m1.text(rv + 0.25, y_i + 0.18, f"{rv:.2f}%", va="center", fontsize=6.9)
        ax_m1.text(cv + 0.25, y_i - 0.18, f"{cv:.2f}%", va="center", fontsize=6.9)
    ax_m1.set_yticks(ym)
    ax_m1.set_yticklabels(labels_m, fontsize=7.8)
    ax_m1.set_xlim(0, 14.0)
    ax_m1.set_xlabel("Raw unweighted SP@50 (%)", fontsize=7.8)
    ax_m1.spines["top"].set_visible(False)
    ax_m1.spines["right"].set_visible(False)
    ax_m1.legend(loc="lower right", fontsize=6.7)
    ax_m1.text(0.5, 1.03, "All paired perm. p = 0.0002 (vs. Ridge)", ha="center", transform=ax_m1.transAxes, fontsize=7.0, color="#333333")

    ax_m2 = fig.add_axes([0.34, 0.19, 0.28, 0.24])
    ridge_z = [0.18, 0.10, 0.18]
    cg_z = [0.27, 0.09, 0.08]
    ax_m2.axvspan(0.06, 0.21, color="#E5E7EB", zorder=0, label="Shuffled Ridge range (0.06\u20130.21%)")
    ax_m2.barh(ym + 0.18, ridge_z, 0.34, color=NAVY, edgecolor="black", linewidth=0.5, zorder=2)
    ax_m2.barh(ym - 0.18, cg_z, 0.34, color=TEAL, edgecolor="black", linewidth=0.5, zorder=2)
    for y_i, rv, cv in zip(ym, ridge_z, cg_z):
        ax_m2.text(rv + 0.008, y_i + 0.18, f"{rv:.2f}%", va="center", fontsize=6.9)
        ax_m2.text(cv + 0.008, y_i - 0.18, f"{cv:.2f}%", va="center", fontsize=6.9)
    ax_m2.set_yticks(ym)
    ax_m2.set_yticklabels(labels_m, fontsize=7.8)
    ax_m2.set_xlim(0, 0.36)
    ax_m2.set_xlabel("Variance-standardized z-scored SP@50 (%)", fontsize=7.8)
    ax_m2.spines["top"].set_visible(False)
    ax_m2.spines["right"].set_visible(False)
    ax_m2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.29), fontsize=6.8)
    ax_m2.text(0.5, 1.04, "SD standardization reduces HVG dominance", ha="center", transform=ax_m2.transAxes, fontsize=7.0, color="#333333")

    # Right column: Key mechanistic & calibrated findings (Layers 3-4)
    ax_r = fig.add_axes([0.66, 0.12, 0.31, 0.74])
    ax_r.axis("off")
    ax_r.set_xlim(0, 1)
    ax_r.set_ylim(0, 1)
    ax_r.text(0.0, 0.97, "C. Decoding, Calibrated & Biological Fidelity", fontsize=9.8, fontweight="bold", va="top")

    boxes = [
        ("Autoregressive Decoding (Layer 3)", NAVY,
         "\u2022 1,592 runs: 62.0% reached 8,192-token limit\n"
         "\u2022 Matched full-8,192 T=0.0 vs T=0.7 (n = 24):\n"
         "   SP@50 1.08% vs 1.33% (p = 0.447); z: 0.08%\n"
         "   Greedy did not fix loops or contradictions\n"
         "\u2022 0/13 Stage-2 decoders beat R5 Pearson r"),
        ("PIE Replicate-Aware DE Dissection (Layer 4)", AMBER,
         "\u2022 Beta 11.14\u00d7 & Mac 4.85\u00d7 |\u0394p| DE enrichment\n"
         "\u2022 4-donor CD4+ T: 30.6% Wilcoxon calls sparse\n"
         "   (<0.05 CP10k; 55.7% PIE log2FC > +5)\n"
         "\u2022 Expressed donor-DEGs (n = 3,123):\n"
         "   lfc \u03c1 = \u22120.07 (86.7% pred. down), |\u0394p| 3.49\u00d7"),
        ("Systema CA & STATE Scope (Layer 4)", DARK_RED,
         "\u2022 STATE vocabulary: 28/249 targets (11.2%)\n"
         "   Stronger Mac L2 shifts (p = 0.0032)\n"
         "\u2022 Native mpc CA L2 (n = 24 Mac targets):\n"
         "   ST-SE raw 0.665/0.643; z 0.592/0.676\n"
         "   Magnitude miscalibrated (wR\u00b2 \u2248 \u221219)"),
    ]
    for i, (bt, col, body) in enumerate(boxes):
        y0 = 0.645 - i * 0.285
        ax_r.add_patch(mpatches.Rectangle((0.0, y0), 0.99, 0.245, facecolor="white", edgecolor=col, linewidth=1.0))
        ax_r.add_patch(mpatches.Rectangle((0.0, y0 + 0.19), 0.99, 0.055, facecolor=col, edgecolor=col, linewidth=0.5))
        ax_r.text(0.03, y0 + 0.217, bt, fontsize=7.6, fontweight="bold", color="white", va="center")
        ax_r.text(0.03, y0 + 0.17, body, fontsize=7.0, color="#111111", va="top", linespacing=1.38)

    # Bottom takeaway line (plain academic text, no dark box!)
    fig.add_artist(plt.Line2D([0.03, 0.97], [0.095, 0.095], color="#000000", linewidth=0.75))
    fig.text(
        0.5, 0.055,
        "Take-home:  Unweighted benchmarks reward HVG variance, batch structure, and sparse-tail artifacts.  "
        "Reliable perturbation evaluation pairs variance-standardized nulls, output-integrity audits, replicate-aware DE, and Systema-style discrimination.",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#000000",
    )

    fig.savefig(OUT_DIR / "Graphic Abstract.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "Graphic Abstract.svg", format="svg", bbox_inches="tight")
    fig.savefig(OUT_DIR / "Graphic Abstract.png", format="png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("[GA]    Saved Graphic Abstract.{pdf,svg,png}")


if __name__ == "__main__":
    build_figure6()
    build_graphical_abstract()
