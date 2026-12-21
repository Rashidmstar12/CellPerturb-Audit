"""Comprehensive Stage B Multi-Model Pilot Evaluation, Pathway Fidelity (H3),
Corrected Paired Power Analysis (Problem 4), and Publication Diagnostic Plotter.

Joins strictly separated observed ground truth (GSE273677 quarantined pilot n=25) with:
  - CellGemma G01-G04 precision validation & G05 25-condition pilot (R0 & R5)
  - PIE (NB17a) zero-shot external predictions on GSE273677 (n=25)
  - STATE (NB18a) S2-supported external predictions & vocabulary audit
  - Validation-tuned statistical baselines (B01-B07, exact 7 pre-perturbation features)
  - Cross-cohort external baselines (GSE285092, GSE327644, GSE314342)
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, pearsonr, spearmanr, t as student_t
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = ROOT / "09_analysis" / "phase0_artifacts"

CELLGEMMA_ID = "google/cellgemma-e4b"
CELLGEMMA_REV = "6212145e0131d3744171739ea5232afc6aaa7c76"

# Curated biological pathway modules relevant to EndoC-betaH1 (GWAS & RQC) for H3 pilot
PATHWAY_MODULES: dict[str, list[str]] = {
    "BETA_CELL_INSULIN": [
        "INS", "IAPP", "PCSK1", "PCSK2", "SLC30A8", "ABCC8", "KCNJ11", "GCK", "PDX1",
        "NKX6-1", "MAFA", "NEUROD1", "PAX6", "CHGA", "CHGB", "SCG2", "CPE", "GLP1R",
        "SYT4", "VAMP2", "SNAP25", "SYP", "SCGN", "GAD2", "G6PC2",
    ],
    "RIBOSOME_RQC_TRANSLATION": [
        "RPL3", "RPL4", "RPL5", "RPL6", "RPL7", "RPL8", "RPL10", "RPL11", "RPL13", "RPL19",
        "RPL23", "RPLP0", "RPS2", "RPS3", "RPS6", "RPS8", "RPS12", "RPS18", "RPS27A",
        "EEF1A1", "EEF2", "EIF4A1", "EIF4E", "ABCE1", "NEMF", "LTN1", "HBS1L", "PELO", "EDF1", "ZNF598",
    ],
    "ER_STRESS_UPR": [
        "HSPA5", "DDIT3", "ATF4", "ATF6", "XBP1", "ERN1", "EIF2AK3", "HERPUD1", "DNAJB9",
        "PDIA4", "PDIA6", "CALR", "CANX", "HSP90B1", "SDF2L1", "MANF", "CRELD2", "EDEM1",
        "SEC61A1", "PPP1R15A", "TRIB3", "ASNS", "HYOU1",
    ],
    "OXPHOS_MITO": [
        "MT-CO1", "MT-CO2", "MT-CO3", "MT-ND1", "MT-ND2", "MT-ND4", "MT-ATP6", "MT-CYB",
        "NDUFA4", "NDUFB8", "COX4I1", "COX5A", "COX6C", "UQCRC1", "UQCRC2", "ATP5F1A",
        "ATP5F1B", "ATP5MC1", "CYCS", "SDHB", "VDAC1", "TOMM20",
    ],
    "GLYCOLYSIS_METAB": [
        "HK1", "HK2", "GPI", "PFKM", "PFKP", "ALDOA", "TPI1", "GAPDH", "PGK1", "PGAM1",
        "ENO1", "PKM", "LDHA", "SLC2A1", "SLC2A2", "PDK1", "PFKFB3", "G6PD", "TKT", "ALDOC",
    ],
    "MYC_CELL_CYCLE": [
        "MYC", "CDK1", "CDK2", "CDK4", "CCNA2", "CCNB1", "CCND1", "CCND3", "MKI67", "TOP2A",
        "PCNA", "MCM2", "MCM3", "MCM4", "MCM6", "BIRC5", "AURKA", "AURKB", "E2F1", "TYMS", "RRM2", "UBE2C",
    ],
    "IFN_INFLAMMATORY": [
        "STAT1", "STAT2", "IRF1", "IRF7", "ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1",
        "B2M", "HLA-A", "HLA-B", "HLA-C", "PSMB8", "PSMB9", "TAP1", "GBP1", "CXCL10", "NFKBIA", "TNFAIP3",
    ],
    "APOPTOSIS_P53": [
        "TP53", "CDKN1A", "MDM2", "BAX", "BBC3", "PMAIP1", "BCL2", "BCL2L1", "MCL1", "CASP3",
        "CASP8", "CASP9", "FAS", "GADD45A", "GADD45B", "BTG2", "SESN1", "SESN2", "TNFRSF10B", "BID", "APAF1",
    ],
}


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    r = float(pearsonr(a, b)[0])
    return r if np.isfinite(r) else 0.0


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    r = float(spearmanr(a, b)[0])
    return r if np.isfinite(r) else 0.0


def paired_bootstrap_and_perm(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 20261203) -> dict[str, Any]:
    """Exact paired difference d = a - b with percentile bootstrap 95% CI & two-sided sign-flip permutation p."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    perm_means = (signs * d[None, :]).mean(axis=1)
    p_val = float((np.sum(np.abs(perm_means) >= abs(mean_d)) + 1) / (n_boot + 1))
    return {
        "n": int(n),
        "mean_a": round(float(np.mean(a)), 5),
        "mean_b": round(float(np.mean(b)), 5),
        "mean_diff": round(mean_d, 5),
        "paired_sd": round(sd_d, 5),
        "ci95_low": round(ci_lo, 5),
        "ci95_high": round(ci_hi, 5),
        "perm_p_two_sided": round(p_val, 5),
    }


def compute_pds_l1(obs_mat: np.ndarray, pred_mat: np.ndarray) -> np.ndarray:
    """Exact Perturbation Discrimination Score (L1). Constant predictions yield exact chance = 0.500."""
    n = obs_mat.shape[0]
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        dists = np.sum(np.abs(obs_mat - pred_mat[i : i + 1, :]), axis=1)
        d_self = dists[i]
        others = np.delete(dists, i)
        better = np.sum(others > d_self + 1e-12)
        ties = np.sum(np.abs(others - d_self) <= 1e-12)
        scores[i] = (better + 0.5 * ties) / max(n - 1, 1)
    return scores


def evaluate_continuous_matrix(
    obs_mat: np.ndarray,
    pred_mat: np.ndarray,
    genes: list[str],
    target_genes: list[str],
    deg_k: int = 100,
) -> dict[str, Any]:
    """Compute matched continuous transcriptomic + pathway + knockdown metrics per condition."""
    n, g = obs_mat.shape
    g2i = {gn: idx for idx, gn in enumerate(genes)}
    r_all, rho_all, r_top500, rmse_all, auprc_all, dir_top100 = [], [], [], [], [], []
    kd_correct, kd_total = 0, 0

    for i in range(n):
        o = obs_mat[i]
        p = pred_mat[i]
        r_all.append(safe_pearson(o, p))
        rho_all.append(safe_spearman(o, p))
        rmse_all.append(float(np.sqrt(np.mean((o - p) ** 2))))

        t500 = np.argsort(np.abs(o))[::-1][: min(500, g)]
        r_top500.append(safe_pearson(o[t500], p[t500]))

        t100 = np.argsort(np.abs(o))[::-1][: min(deg_k, g)]
        y_bin = np.zeros(g, dtype=np.int32)
        y_bin[t100] = 1
        # Handle constant score vector cleanly
        if np.std(np.abs(p)) < 1e-12:
            auprc_all.append(float(deg_k / g))
        else:
            auprc_all.append(float(average_precision_score(y_bin, np.abs(p))))

        nz_dir = (np.sign(p[t100]) == np.sign(o[t100])).mean()
        dir_top100.append(float(nz_dir))

        tg = target_genes[i].upper()
        if tg in g2i:
            kd_total += 1
            if p[g2i[tg]] < 0:
                kd_correct += 1

    pds = compute_pds_l1(obs_mat, pred_mat)

    # Pathway-level fidelity (Hypothesis H3)
    mod_idxs = {m: [g2i[x] for x in gl if x in g2i] for m, gl in PATHWAY_MODULES.items()}
    mod_names = [m for m, idxs in mod_idxs.items() if len(idxs) >= 5]
    obs_pw = np.zeros((n, len(mod_names)), dtype=np.float64)
    pred_pw = np.zeros((n, len(mod_names)), dtype=np.float64)
    for j, m in enumerate(mod_names):
        idxs = mod_idxs[m]
        obs_pw[:, j] = obs_mat[:, idxs].mean(axis=1)
        pred_pw[:, j] = pred_mat[:, idxs].mean(axis=1)

    pw_r_per_cond = [safe_pearson(obs_pw[i], pred_pw[i]) for i in range(n)]
    pw_dir_per_cond = [float(np.mean(np.sign(pred_pw[i]) == np.sign(obs_pw[i]))) for i in range(n)]
    pw_r_per_mod = {m: round(safe_pearson(obs_pw[:, j], pred_pw[:, j]), 4) for j, m in enumerate(mod_names)}

    return {
        "n_conditions": int(n),
        "n_genes": int(g),
        "pearson_all_mean": round(float(np.mean(r_all)), 5),
        "pearson_all_sd": round(float(np.std(r_all, ddof=1)), 5) if n > 1 else 0.0,
        "spearman_all_mean": round(float(np.mean(rho_all)), 5),
        "pearson_top500_mean": round(float(np.mean(r_top500)), 5),
        "rmse_mean": round(float(np.mean(rmse_all)), 5),
        "deg_auprc_top100_mean": round(float(np.mean(auprc_all)), 5),
        "deg_dir_acc_top100_mean": round(float(np.mean(dir_top100)), 5),
        "pds_l1_mean": round(float(np.mean(pds)), 5),
        "target_kd_neg_rate": round(kd_correct / max(kd_total, 1), 4),
        "pathway_pearson_mean": round(float(np.mean(pw_r_per_cond)), 5),
        "pathway_dir_acc_mean": round(float(np.mean(pw_dir_per_cond)), 5),
        "pathway_r_by_module": pw_r_per_mod,
        "per_cond_pearson": [round(x, 6) for x in r_all],
        "per_cond_pearson_top500": [round(x, 6) for x in r_top500],
        "per_cond_pds": [round(float(x), 6) for x in pds],
        "per_cond_pathway_r": [round(x, 6) for x in pw_r_per_cond],
    }


def evaluate_e04a_residual_ranking(
    obs_res: np.ndarray,
    genes: list[str],
    pred_up_lists: list[list[str]],
    pred_dn_lists: list[list[str]],
) -> dict[str, Any]:
    """Arm E04A: Decoder-independent residual ranking evaluation of CellGemma +GENE/-GENE outputs."""
    g2i = {g: i for i, g in enumerate(genes)}
    n = obs_res.shape[0]
    sp20, sp50, sp100, dir_acc_all, ov50, rank_r_pred, rank_r_all = [], [], [], [], [], [], []
    n_toks_up, n_toks_dn = [], []

    for i in range(n):
        r = obs_res[i]
        up = [g for g in pred_up_lists[i] if g in g2i]
        dn = [g for g in pred_dn_lists[i] if g in g2i]
        n_toks_up.append(len(up))
        n_toks_dn.append(len(dn))

        # Interleaved ranked signed list (matching CellGemma alternating + / - rank order)
        signed_pred: list[tuple[str, int]] = []
        seen = set()
        for k in range(max(len(up), len(dn))):
            if k < len(up) and up[k] not in seen:
                signed_pred.append((up[k], +1))
                seen.add(up[k])
            if k < len(dn) and dn[k] not in seen:
                signed_pred.append((dn[k], -1))
                seen.add(dn[k])

        if not signed_pred:
            for lst in (sp20, sp50, sp100, dir_acc_all, ov50, rank_r_pred, rank_r_all):
                lst.append(0.0)
            continue

        # Signed Precision@K: among top-K predicted residual genes, fraction in top-K observed |residual| with matching sign
        for K, bucket in ((20, sp20), (50, sp50), (100, sp100)):
            obs_topK = set(np.argsort(np.abs(r))[::-1][:K].tolist())
            sub = signed_pred[:K]
            hits = sum(1 for (g, sgn) in sub if g2i[g] in obs_topK and (1 if r[g2i[g]] > 0 else -1) == sgn)
            bucket.append(hits / max(len(sub), 1))

        obs_top50_set = set(np.argsort(np.abs(r))[::-1][:50].tolist())
        pred_top50_set = {g2i[g] for g, _ in signed_pred[:50]}
        ov50.append(len(obs_top50_set & pred_top50_set) / 50.0)

        # Directional accuracy on ALL predicted residual genes (chance = 0.500)
        correct_dir = sum(1 for g, sgn in signed_pred if (1 if r[g2i[g]] > 0 else -1) == sgn)
        dir_acc_all.append(correct_dir / len(signed_pred))

        # Rank-weighted signed score correlation
        score_vec = np.zeros(len(genes), dtype=np.float64)
        for rank, g in enumerate(up):
            score_vec[g2i[g]] = +1.0 / math.log2(rank + 2.0)
        for rank, g in enumerate(dn):
            score_vec[g2i[g]] = -1.0 / math.log2(rank + 2.0)
        pred_idxs = [g2i[g] for g, _ in signed_pred]
        rank_r_pred.append(safe_pearson(r[pred_idxs], score_vec[pred_idxs]))
        rank_r_all.append(safe_pearson(r, score_vec))

    return {
        "n_conditions": int(n),
        "mean_n_up": round(float(np.mean(n_toks_up)), 1),
        "mean_n_down": round(float(np.mean(n_toks_dn)), 1),
        "signed_precision_at_20": round(float(np.mean(sp20)), 5),
        "signed_precision_at_50": round(float(np.mean(sp50)), 5),
        "signed_precision_at_100": round(float(np.mean(sp100)), 5),
        "unsigned_top50_overlap": round(float(np.mean(ov50)), 5),
        "directional_accuracy_predicted_genes": round(float(np.mean(dir_acc_all)), 5),
        "rank_score_pearson_predicted_genes": round(float(np.mean(rank_r_pred)), 5),
        "rank_score_pearson_all_genes": round(float(np.mean(rank_r_all)), 5),
        "per_cond_dir_acc": [round(x, 5) for x in dir_acc_all],
        "per_cond_sp50": [round(x, 5) for x in sp50],
    }


def evaluate_e04a_from_continuous_residual(obs_res: np.ndarray, pred_res: np.ndarray) -> dict[str, Any]:
    """Matched Arm E04A residual ranking metrics for any continuous model (Ridge, MLP, PIE)."""
    n, g = obs_res.shape
    sp20, sp50, sp100, ov50, dir50, r_all = [], [], [], [], [], []
    for i in range(n):
        o = obs_res[i]
        p = pred_res[i]
        p_ord = np.argsort(np.abs(p))[::-1]
        for K, bucket in ((20, sp20), (50, sp50), (100, sp100)):
            obs_topK = set(np.argsort(np.abs(o))[::-1][:K].tolist())
            sub = p_ord[:K]
            hits = sum(1 for j in sub if int(j) in obs_topK and np.sign(p[j]) == np.sign(o[j]))
            bucket.append(hits / K)
        obs_top50 = set(np.argsort(np.abs(o))[::-1][:50].tolist())
        ov50.append(len(obs_top50 & set(p_ord[:50].tolist())) / 50.0)
        dir50.append(float(np.mean(np.sign(p[p_ord[:50]]) == np.sign(o[p_ord[:50]]))))
        r_all.append(safe_pearson(o, p))
    return {
        "n_conditions": int(n),
        "signed_precision_at_20": round(float(np.mean(sp20)), 5),
        "signed_precision_at_50": round(float(np.mean(sp50)), 5),
        "signed_precision_at_100": round(float(np.mean(sp100)), 5),
        "unsigned_top50_overlap": round(float(np.mean(ov50)), 5),
        "directional_accuracy_top50_pred": round(float(np.mean(dir50)), 5),
        "residual_pearson_all_genes": round(float(np.mean(r_all)), 5),
    }


def reconstruct_cellgemma_k562_decoder(
    pred_up_lists: list[list[str]],
    pred_dn_lists: list[list[str]],
    genes: list[str],
    ctrl_mat: np.ndarray,
    ref_delta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Arm E04B (Uncalibrated Transfer): Official CellGemma k562 ExpressionDecoder (zero target fitting)."""
    import safetensors.torch
    import torch
    from torch import nn
    from huggingface_hub import hf_hub_download

    class ExpressionDecoder(nn.Module):
        def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
            super().__init__()
            self.bn0 = nn.BatchNorm1d(input_dim + 1)
            layers, d = [self.bn0], input_dim + 1
            for h in hidden_dims:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))
            self.max_exp_arg = max_exp_arg

        def forward(self, features, control_expression):
            eps, ctrl = 1e-6, control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x > 0, x, neg_delta) + eps

    cfg = json.loads(Path(hf_hub_download(CELLGEMMA_ID, "decoders/k562/config.json", revision=CELLGEMMA_REV)).read_text(encoding="utf-8"))
    dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    dec.load_state_dict(safetensors.torch.load_file(hf_hub_download(CELLGEMMA_ID, "decoders/k562/model.safetensors", revision=CELLGEMMA_REV)))
    dec.eval()

    g2i = {g: i for i, g in enumerate(genes)}
    n, G = ctrl_mat.shape
    pred_delta = np.zeros((n, G), dtype=np.float64)
    pred_res = np.zeros((n, G), dtype=np.float64)
    task_oh = [0.0] * 7 + [1.0]

    for i in range(n):
        base = np.maximum(0.0, ctrl_mat[i] + ref_delta)
        # Match official CellGemma engine.py deduplication: first emitted sign wins per gene
        seen_g: set[str] = set()
        up, dn = [], []
        for g in pred_up_lists[i]:
            if g in g2i and g not in seen_g:
                seen_g.add(g)
                up.append(g)
        for g in pred_dn_lists[i]:
            if g in g2i and g not in seen_g:
                seen_g.add(g)
                dn.append(g)
        res = np.zeros(G, dtype=np.float64)
        if up or dn:
            feats, cvals, idxs = [], [], []
            for is_up, glist in ((1.0, up), (0.0, dn)):
                for rank, g in enumerate(glist):
                    idx = g2i[g]
                    feats.append([is_up, float(rank), float(len(up)), float(len(dn))] + task_oh)
                    cvals.append(float(base[idx]))
                    idxs.append(idx)
            with torch.no_grad():
                d_out = dec(torch.tensor(feats, dtype=torch.float32), torch.tensor(cvals, dtype=torch.float32)).numpy().flatten()
            res[idxs] = d_out
        pred_res[i] = res
        pred_delta[i] = (base + res) - ctrl_mat[i]
    return pred_delta, pred_res


def reconstruct_cellgemma_dev_calibrated(
    pred_up_lists: list[list[str]],
    pred_dn_lists: list[list[str]],
    genes: list[str],
    ref_delta: np.ndarray,
    dev_res_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Arm E04B (Dev-Only Rank-Magnitude Calibrated, Track B):
    Maps ranked +GENE/-GENE tokens to empirical residual magnitudes strictly from GSE273677 `dev`
    order statistics (zero pilot outcome leakage!).
    """
    g2i = {g: i for i, g in enumerate(genes)}
    n, G = len(pred_up_lists), len(genes)
    # Empirical sorted positive and negative residual magnitudes strictly from dev!
    pos_curves = [np.sort(np.maximum(row, 0.0))[::-1] for row in dev_res_matrix]
    neg_curves = [np.sort(np.minimum(row, 0.0)) for row in dev_res_matrix]
    med_pos = np.median(np.vstack(pos_curves), axis=0)
    med_neg = np.median(np.vstack(neg_curves), axis=0)

    pred_res = np.zeros((n, G), dtype=np.float64)
    for i in range(n):
        up = [g for g in pred_up_lists[i] if g in g2i]
        dn = [g for g in pred_dn_lists[i] if g in g2i]
        for rank, g in enumerate(up):
            if rank < G:
                pred_res[i, g2i[g]] = float(med_pos[rank])
        for rank, g in enumerate(dn):
            if rank < G:
                pred_res[i, g2i[g]] = float(med_neg[rank])
    pred_delta = ref_delta[None, :] + pred_res
    return pred_delta, pred_res


def paired_power_table(sigma_d: float, label: str) -> list[dict[str, Any]]:
    """Corrected paired-difference sample size table across Delta in {0.02, 0.03, 0.05} & DEFF in {1.0, 1.25, 1.5}."""
    rows = []
    for alpha in (0.05, 0.01):
        for power in (0.80, 0.90):
            z_a = float(norm.ppf(1.0 - alpha / 2.0))
            z_b = float(norm.ppf(power))
            for delta in (0.02, 0.03, 0.05):
                # Iterative t-distribution refinement for exact paired t-test N
                n_z = max(4, int(math.ceil(((z_a + z_b) * sigma_d / delta) ** 2)))
                n_t = n_z
                for _ in range(10):
                    t_a = float(student_t.ppf(1.0 - alpha / 2.0, df=max(n_t - 1, 1)))
                    t_b = float(student_t.ppf(power, df=max(n_t - 1, 1)))
                    n_new = max(4, int(math.ceil(((t_a + t_b) * sigma_d / delta) ** 2)))
                    if n_new == n_t:
                        break
                    n_t = n_new
                for deff in (1.0, 1.25, 1.5):
                    rows.append({
                        "comparison": label,
                        "empirical_paired_sd": round(sigma_d, 5),
                        "alpha_two_sided": alpha,
                        "target_power": power,
                        "min_effect_delta": delta,
                        "deff": deff,
                        "required_n": int(math.ceil(n_t * deff)),
                    })
    return rows


def analyze_precision_parity() -> dict[str, Any]:
    """Problem 1 & Experiment E08: CPU BF16 reference vs Modal A100 GPU BF16 vs FP16 vs 4-bit NF4."""
    cpu_path = ROOT / "08_predictions" / "raw" / "nb03_cpu_bf16" / "nb03_cpu_bf16_reference.json"
    gpu_path = ROOT / "08_predictions" / "raw" / "modal_cellgemma_g01_g04_report.json"
    out: dict[str, Any] = {"cpu_present": cpu_path.exists(), "gpu_g01_g04_present": gpu_path.exists()}
    if not (cpu_path.exists() and gpu_path.exists()):
        return out

    cpu_data = json.loads(cpu_path.read_text(encoding="utf-8"))
    gpu_data = json.loads(gpu_path.read_text(encoding="utf-8"))
    cpu_case = cpu_data["cases"][0]
    cpu_up = cpu_case["pred_up"]
    cpu_dn = cpu_case["pred_down"]
    cpu_signed64 = [(g, "+") for g in cpu_up] + [(g, "-") for g in cpu_dn]

    suites_summary = []
    bf16_greedy = None
    for s in gpu_data.get("suites", []):
        rec = {
            "precision": s["precision"],
            "status": s["status"],
            "load_seconds": s.get("load_seconds"),
            "load_vram_gb": s.get("load_vram_gb"),
            "forward_has_nan": s.get("forward_has_nan"),
            "forward_has_inf": s.get("forward_has_inf"),
            "n_official_cases": len(s.get("official_cases", [])),
            "n_external_cases": len(s.get("external_pilot_cases", [])),
        }
        greedy_list = [c for c in s.get("official_cases", []) if c["case_id"] == "official_k562_MYC_greedy"]
        if greedy_list:
            gc = greedy_list[0]
            if s["precision"].startswith("gpu_bfloat16"):
                bf16_greedy = gc
            g_up = gc["pred_up"]
            g_dn = gc["pred_down"]
            # Compare against CPU BF16 128-token prefix (32 up + 32 down)
            g_up32 = g_up[: len(cpu_up)]
            g_dn32 = g_dn[: len(cpu_dn)]
            j_up = len(set(cpu_up) & set(g_up32)) / max(len(set(cpu_up) | set(g_up32)), 1)
            j_dn = len(set(cpu_dn) & set(g_dn32)) / max(len(set(cpu_dn) | set(g_dn32)), 1)
            exact_prefix_match = sum(1 for a, b in zip(cpu_up, g_up32) if a == b) + sum(1 for a, b in zip(cpu_dn, g_dn32) if a == b)
            rec.update({
                "greedy_new_tokens": gc["new_tokens"],
                "greedy_hit_eos": gc["hit_eos"],
                "greedy_runtime_sec": gc["batch_runtime_seconds"],
                "greedy_tok_per_sec": gc.get("tokens_per_sec_single"),
                "greedy_peak_vram_gb": gc["peak_vram_gb"],
                "greedy_n_up": gc["n_up_valid"],
                "greedy_n_down": gc["n_down_valid"],
                "greedy_n_invalid": gc["n_invalid_tokens"],
                "greedy_n_dup": gc["n_duplicate_tokens"],
                "vs_cpu_bf16_up32_jaccard": round(j_up, 4),
                "vs_cpu_bf16_dn32_jaccard": round(j_dn, 4),
                "vs_cpu_bf16_exact_pos_match_of_64": int(exact_prefix_match),
            })
        suites_summary.append(rec)

    # Also compare GPU NF4 vs GPU BF16 full greedy outputs (top-50/100/all Jaccard & external pilot overlap)
    if bf16_greedy:
        for s, rec in zip(gpu_data.get("suites", []), suites_summary):
            greedy_list = [c for c in s.get("official_cases", []) if c["case_id"] == "official_k562_MYC_greedy"]
            if greedy_list and s["precision"] != "gpu_bfloat16_native_A100":
                gc = greedy_list[0]
                b_up50, g_up50 = set(bf16_greedy["pred_up"][:50]), set(gc["pred_up"][:50])
                b_dn50, g_dn50 = set(bf16_greedy["pred_down"][:50]), set(gc["pred_down"][:50])
                b_all = set(bf16_greedy["pred_up"]) | set(bf16_greedy["pred_down"])
                g_all = set(gc["pred_up"]) | set(gc["pred_down"])
                rec["vs_gpu_bf16_top50_up_jaccard"] = round(len(b_up50 & g_up50) / max(len(b_up50 | g_up50), 1), 4)
                rec["vs_gpu_bf16_top50_dn_jaccard"] = round(len(b_dn50 & g_dn50) / max(len(b_dn50 | g_dn50), 1), 4)
                rec["vs_gpu_bf16_all_genes_jaccard"] = round(len(b_all & g_all) / max(len(b_all | g_all), 1), 4)

    out["hardware"] = gpu_data.get("hardware")
    out["cpu_bf16_tok_per_sec"] = cpu_case["tokens_per_sec"]
    out["suites"] = suites_summary
    return out


def make_publication_figure(summary: dict[str, Any], out_png: Path):
    """Generate clean, non-overlapping 4-panel Phase 0 / Stage B v1.1 diagnostic summary figure."""
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "figure.dpi": 220,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), constrained_layout=True)

    # --- Panel A: Horizontal Model & Reference-Dependence Comparison on GSE273677 (n=25 pilot) ---
    ax = axes[0, 0]
    m_rows = summary.get("gse273677_continuous_models_19138", {})
    ordered_keys = [
        ("B02_external_R0_crispri_mean", "B02 External Mean (R0)", "#94a3b8"),
        ("CellGemma_R0_k562_transfer", "CellGemma R0 (k562 dec.)", "#f97316"),
        ("CellGemma_R0_dev_calibrated", "CellGemma R0 (dev cal.)", "#fb923c"),
        ("B03_context_mean_R5", "B03 Context Mean (R5)", "#64748b"),
        ("CellGemma_R5_k562_transfer", "CellGemma R5 (k562 dec.)", "#ea580c"),
        ("CellGemma_R5_dev_calibrated", "CellGemma R5 (dev cal.)", "#dc2626"),
        ("B07_mlp_val_tuned_R5", "B07 Residual MLP (R5)", "#3b82f6"),
        ("B05_ridge_val_tuned_R5", "B05 Ridge Regression (R5)", "#1d4ed8"),
    ]
    labels, vals, sds, cols = [], [], [], []
    for k, lbl, col in ordered_keys:
        if k in m_rows:
            labels.append(lbl)
            vals.append(m_rows[k]["pearson_all_mean"])
            sds.append(m_rows[k]["pearson_all_sd"] / math.sqrt(max(m_rows[k]["n_conditions"], 1)))
            cols.append(col)
    # Add PIE on its harmonized 6,642 gene subset if available (clearly labeled!)
    pie_h = summary.get("pie_harmonized_subset_comparison", {})
    if "PIE_delta_p_pred" in pie_h:
        labels.insert(2, f"PIE Zero-Shot ({pie_h['n_shared_genes']}g)")
        vals.insert(2, pie_h["PIE_delta_p_pred"]["pearson_all_mean"])
        sds.insert(2, pie_h["PIE_delta_p_pred"]["pearson_all_sd"] / math.sqrt(max(pie_h["PIE_delta_p_pred"]["n_conditions"], 1)))
        cols.insert(2, "#10b981")

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, xerr=sds, color=cols, alpha=0.9, height=0.65, capsize=3, ecolor="#334155")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.axvline(0.0, color="#334155", linewidth=0.8)
    ax.set_xlabel("Mean Pearson r (Predicted vs Observed Δ, ± SE)")
    ax.set_title("A. GSE273677 (EndoC-βH1, n=25 Pilot): Foundation Models vs Baselines")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, v, se in zip(bars, vals, sds):
        if v >= 0:
            ax.text(v + se + 0.010, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=8.5, fontweight="bold")
        else:
            ax.text(v + se + 0.025, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=8.5, fontweight="bold")
    ax.set_xlim(min(-0.06, min(vals) - 0.05), max(v + s for v, s in zip(vals, sds)) + 0.09)

    # --- Panel B: Multi-Metric Control-Cell Convergence (NB07b, Problem 8) ---
    ax = axes[0, 1]
    conv_path = ROOT / "09_analysis" / "nb07b_corrections" / "gse273677_multimetric_control_convergence.tsv"
    if conv_path.exists():
        cdf = pd.read_csv(conv_path, sep="\t")
        gwas = cdf[cdf["library"] == "GWAS"].sort_values("n_control_cells_pooled")
        xs = gwas["n_control_cells_pooled"].values
        ax.plot(xs, gwas["all_genes_pearson_mean"], "o-", lw=2, color="#1d4ed8", label="All 19,138 genes Pearson r")
        ax.plot(xs, gwas["top1000_source_jaccard"], "s-", lw=2, color="#0d9488", label="CellGemma Top-1000 Source Jaccard")
        ax.plot(xs, gwas["low_expr_pearson_mean"], "^-", lw=2, color="#f59e0b", label="Low-expr genes Pearson r")
        ax.plot(xs, gwas["pathway_score_pearson"], "D-", lw=2, color="#9333ea", label="Pathway-score Pearson r")
        ax.plot(xs, gwas["residual_top50_overlap"], "v-", lw=2, color="#dc2626", label="Residual Top-50 overlap")
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(int(x)) for x in xs])
        ax.set_ylim(0.12, 1.04)
        ax.set_xlabel("Number of Sampled NTC Control Cells (log2 scale, 20 repeats)")
        ax.set_ylabel("Agreement with Full NTC Pseudobulk")
        ax.set_title("B. Multi-Metric Control-Cell Convergence (Why Full NTC Pool Is Required)")
        ax.legend(loc="lower right", fontsize=8.0, frameon=True)
        ax.grid(True, linestyle="--", alpha=0.4)

    # --- Panel C: Corrected Paired-Difference Statistical Power Curves (Problem 4) ---
    ax = axes[1, 0]
    sigma_main = summary.get("corrected_power_primary_sigma_d", 0.08)
    sigma_lbl = summary.get("corrected_power_primary_label", "Empirical paired σ_d")
    ns = np.arange(10, 221, 2)
    z_a = float(norm.ppf(0.975))
    for delta, col in [(0.05, "#16a34a"), (0.03, "#2563eb"), (0.02, "#dc2626")]:
        for deff, ls in [(1.0, "-"), (1.25, "--"), (1.5, ":")]:
            n_eff = ns / deff
            pwr = norm.cdf(np.sqrt(n_eff) * delta / max(sigma_main, 1e-6) - z_a)
            lbl = f"Δ={delta:.2f} (DEFF={deff})" if deff in (1.0, 1.5) else None
            ax.plot(ns, pwr, color=col, linestyle=ls, lw=1.8 if deff == 1.0 else 1.2, label=lbl)
    ax.axhline(0.80, color="#334155", ls="-.", lw=1.0, label="80% power target")
    # Annotate actual Stage C sealed test capacities cleanly without colliding with legend
    for x_cap, y_cap, txt_cap in [
        (22, 0.85, "GSE273677\ntest=22"),
        (167, 0.44, "GSE327644\ntest=167"),
        (208, 0.72, "Combined\nsealed=208"),
    ]:
        ax.axvline(x_cap, color="#64748b", ls=":", lw=1.0)
        ax.text(x_cap + 2.5, y_cap, txt_cap, fontsize=7.6, color="#334155",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.82))
    ax.set_xlabel("Confirmatory Test Perturbations (N)")
    ax.set_ylabel("Statistical Power (Two-Sided α = 0.05)")
    ax.set_title(f"C. Corrected Paired Power Curves ({sigma_lbl}, σ_d={sigma_main:.4f})")
    ax.set_ylim(0.0, 1.03)
    ax.set_xlim(10, 235)
    ax.legend(loc="lower right", fontsize=7.5, ncol=2, frameon=True, framealpha=0.95)
    ax.grid(True, linestyle="--", alpha=0.4)

    # --- Panel D: Cross-Cohort Reference-Dependence Replication Across External Studies ---
    ax = axes[1, 1]
    cohorts = summary.get("cross_cohort_reference_replication", [])
    if cohorts:
        c_names = [c["cohort_label"] for c in cohorts]
        r0_vals = [c["R0_external"] for c in cohorts]
        r5_vals = [c["R5_context"] for c in cohorts]
        x = np.arange(len(c_names))
        w = 0.35
        b1 = ax.bar(x - w / 2, r0_vals, width=w, color="#94a3b8", label="R0 External Reference")
        b2 = ax.bar(x + w / 2, r5_vals, width=w, color="#2563eb", label="R5 Context-Specific Mean")
        ax.set_xticks(x)
        ax.set_xticklabels(c_names, fontsize=8.3)
        ax.axhline(0.0, color="#334155", lw=0.8)
        ax.set_ylabel("Mean Pearson r (Reference-Only Baseline)")
        ax.set_title("D. Context-Specific Reference Shift Across Independent External Cohorts")
        ax.legend(loc="upper right", fontsize=8.2)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bars_g in (b1, b2):
            for bar in bars_g:
                h = bar.get_height()
                va = "bottom" if h >= 0 else "top"
                off = 0.012 if h >= 0 else -0.015
                ax.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:.3f}", ha="center", va=va, fontsize=7.8, fontweight="bold")
        ax.set_ylim(min(-0.10, min(r0_vals) - 0.08), max(r5_vals) + 0.12)

    fig.suptitle("CellPerturb-Audit — Phase 0 / Stage B v1.1 Multi-Model & Feasibility Summary", fontsize=13, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main():
    out_dir = ROOT / "09_analysis" / "stage_b_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load GSE273677 quarantined pilot ground truth (SEPARATE file) & leakage-free references
    gt = np.load(ROOT / "09_analysis" / "pilot_gse273677" / "pilot_ground_truth_SEPARATE_gse273677.npz", allow_pickle=True)
    refs = np.load(ROOT / "05_references" / "pilot_references_gse273677.npz", allow_pickle=True)
    genes = [str(g) for g in gt["genes"].tolist()]
    pilot_cids = [str(c) for c in gt["pilot_cids"].tolist()]
    obs_delta = gt["obs_delta"].astype(np.float64)
    dev_cids = [str(c) for c in gt["dev_cids"].tolist()]
    dev_delta = gt["dev_delta"].astype(np.float64)
    g2i = {g: i for i, g in enumerate(genes)}

    ref_r0 = refs["ref_R0_external_crispri_mean"].astype(np.float64)
    ref_r5 = refs["ref_R5_target_dev_mean"].astype(np.float64)
    ctrl_gwas = refs["ctrl_GWAS"].astype(np.float64)
    ctrl_rqc = refs["ctrl_RQC"].astype(np.float64)

    # Parse condition metadata (library, target_gene) from cid format: D03_GSE273677::GWAS::ABCC8::CRISPRi
    pilot_libs = [c.split("::")[1] for c in pilot_cids]
    pilot_genes = [c.split("::")[2].upper() for c in pilot_cids]
    dev_libs = [c.split("::")[1] for c in dev_cids]
    dev_genes = [c.split("::")[2].upper() for c in dev_cids]

    pilot_ctrl_mat = np.vstack([ctrl_gwas if lb == "GWAS" else ctrl_rqc for lb in pilot_libs])
    dev_ctrl_mat = np.vstack([ctrl_gwas if lb == "GWAS" else ctrl_rqc for lb in dev_libs])

    # Exact 7 pre-perturbation features matching NB07b (ZERO post-perturbation outcome leakage!)
    def build_7_features(t_genes: list[str], libs: list[str], ctrl_m: np.ndarray) -> np.ndarray:
        X = np.zeros((len(t_genes), 7), dtype=np.float64)
        ext_keys = ["ref_R0_external_k562", "ref_R0_external_rpe1", "ref_R0_external_hepg2", "ref_R0_external_jurkat"]
        ext_vecs = [refs[k].astype(np.float64) for k in ext_keys]
        for i, (tg, lb) in enumerate(zip(t_genes, libs)):
            idx = g2i.get(tg, -1)
            X[i, 0] = ctrl_m[i, idx] if idx >= 0 else 0.0
            for j, ev in enumerate(ext_vecs):
                X[i, 1 + j] = ev[idx] if idx >= 0 else 0.0
            X[i, 5] = 1.0 if lb == "GWAS" else 0.0
            X[i, 6] = 1.0 if lb == "RQC" else 0.0
        return X

    X_dev = build_7_features(dev_genes, dev_libs, dev_ctrl_mat)
    X_pilot = build_7_features(pilot_genes, pilot_libs, pilot_ctrl_mat)
    dev_res = dev_delta - ref_r5[None, :]

    # Fit validation-tuned B05 Ridge (alpha=1.0) & B07 Residual MLP ((32,), alpha=1.0) strictly on dev
    ridge = Ridge(alpha=1.0).fit(X_dev, dev_res)
    pred_b05_res = ridge.predict(X_pilot)
    pred_b05 = ref_r5[None, :] + pred_b05_res

    mlp = MLPRegressor(hidden_layer_sizes=(32,), alpha=1.0, max_iter=500, random_state=42).fit(X_dev, dev_res)
    pred_b07_res = mlp.predict(X_pilot)
    pred_b07 = ref_r5[None, :] + pred_b07_res

    pred_b01 = np.zeros_like(obs_delta)
    pred_b02 = np.tile(ref_r0, (len(pilot_cids), 1))
    pred_b03 = np.tile(ref_r5, (len(pilot_cids), 1))

    continuous_19138: dict[str, Any] = {
        "B01_zero_shift": evaluate_continuous_matrix(obs_delta, pred_b01, genes, pilot_genes),
        "B02_external_R0_crispri_mean": evaluate_continuous_matrix(obs_delta, pred_b02, genes, pilot_genes),
        "B03_context_mean_R5": evaluate_continuous_matrix(obs_delta, pred_b03, genes, pilot_genes),
        "B05_ridge_val_tuned_R5": evaluate_continuous_matrix(obs_delta, pred_b05, genes, pilot_genes),
        "B07_mlp_val_tuned_R5": evaluate_continuous_matrix(obs_delta, pred_b07, genes, pilot_genes),
    }

    e04a_results: dict[str, Any] = {
        "B05_ridge_residual_R5": evaluate_e04a_from_continuous_residual(obs_delta - ref_r5[None, :], pred_b05_res),
        "B07_mlp_residual_R5": evaluate_e04a_from_continuous_residual(obs_delta - ref_r5[None, :], pred_b07_res),
    }

    # 2. Load CellGemma G05 (all 25 conditions) or fallback to G01-G04 (5 conditions)
    cg_g05_path = ROOT / "08_predictions" / "raw" / "modal_cellgemma_g05_pilot25_raw.json"
    cg_g04_path = ROOT / "08_predictions" / "raw" / "modal_cellgemma_g01_g04_report.json"
    cg_preds_by_ref: dict[str, dict[str, dict]] = {"R0_external_crispri_mean": {}, "R5_target_dev_mean": {}}
    cg_source = None
    cg_telemetry = {}

    if cg_g05_path.exists():
        cg_raw = json.loads(cg_g05_path.read_text(encoding="utf-8"))
        cg_source = "G05_full_25_pilot_A100_bf16"
        cg_telemetry = {k: cg_raw.get(k) for k in ("gpu", "batch_size", "load_seconds", "total_loop_seconds", "mean_seconds_per_prediction", "n_predictions")}
        for rec in cg_raw["predictions"]:
            cg_preds_by_ref[rec["reference_type"]][rec["condition_id"]] = rec
    elif cg_g04_path.exists():
        cg_raw = json.loads(cg_g04_path.read_text(encoding="utf-8"))
        cg_source = "G01_G04_5_pilot_A100_bf16"
        for s in cg_raw.get("suites", []):
            if s["precision"].startswith("gpu_bfloat16"):
                for rec in s.get("external_pilot_cases", []):
                    cg_preds_by_ref[rec["reference_type"]][rec["condition_id"]] = rec

    cg_pred_mats: dict[str, np.ndarray] = {}
    cg_eval_indices = [i for i, cid in enumerate(pilot_cids) if cid in cg_preds_by_ref["R0_external_crispri_mean"] and cid in cg_preds_by_ref["R5_target_dev_mean"]]
    if cg_eval_indices:
        sub_cids = [pilot_cids[i] for i in cg_eval_indices]
        sub_obs = obs_delta[cg_eval_indices]
        sub_ctrl = pilot_ctrl_mat[cg_eval_indices]
        sub_tgenes = [pilot_genes[i] for i in cg_eval_indices]

        for ref_key, ref_vec, tag in [
            ("R0_external_crispri_mean", ref_r0, "R0"),
            ("R5_target_dev_mean", ref_r5, "R5"),
        ]:
            recs = [cg_preds_by_ref[ref_key][cid] for cid in sub_cids]
            up_l = [r["pred_up_genes"] for r in recs]
            dn_l = [r["pred_down_genes"] for r in recs]
            e04a_results[f"CellGemma_{tag}"] = evaluate_e04a_residual_ranking(sub_obs - ref_vec[None, :], genes, up_l, dn_l)
            e04a_results[f"CellGemma_{tag}"]["eos_rate"] = round(float(np.mean([r["hit_eos"] for r in recs])), 4)
            e04a_results[f"CellGemma_{tag}"]["truncation_rate"] = round(float(np.mean([r["truncated"] for r in recs])), 4)
            e04a_results[f"CellGemma_{tag}"]["mean_invalid_tokens"] = round(float(np.mean([r["n_invalid_tokens"] for r in recs])), 2)
            e04a_results[f"CellGemma_{tag}"]["mean_duplicate_tokens"] = round(float(np.mean([r["n_duplicate_tokens"] for r in recs])), 2)

            # E04B-1: Uncalibrated k562 ExpressionDecoder transfer
            d_k562, _ = reconstruct_cellgemma_k562_decoder(up_l, dn_l, genes, sub_ctrl, ref_vec)
            continuous_19138[f"CellGemma_{tag}_k562_transfer"] = evaluate_continuous_matrix(sub_obs, d_k562, genes, sub_tgenes)
            cg_pred_mats[f"CellGemma_{tag}_k562_transfer"] = d_k562

            # E04B-2: Dev-Only Calibrated residual rank magnitude (Track B — explicitly labeled!)
            d_cal, _ = reconstruct_cellgemma_dev_calibrated(up_l, dn_l, genes, ref_vec, dev_res)
            continuous_19138[f"CellGemma_{tag}_dev_calibrated"] = evaluate_continuous_matrix(sub_obs, d_cal, genes, sub_tgenes)
            cg_pred_mats[f"CellGemma_{tag}_dev_calibrated"] = d_cal

    # 3. Evaluate PIE (NB17a) on harmonized exact shared gene universe against ALL models!
    pie_path = ROOT / "08_predictions" / "raw" / "pie_nb17a_gse273677_pilot25.json"
    pie_comp: dict[str, Any] = {"present": pie_path.exists()}
    if pie_path.exists():
        pie_raw = json.loads(pie_path.read_text(encoding="utf-8"))
        pie_comp["status"] = pie_raw.get("status")
        pie_comp["infer_elapsed_sec"] = pie_raw.get("infer_elapsed_sec")
        pie_comp["n_predictions"] = pie_raw.get("n_predictions")
        pie_comp["sources_coverage_audit"] = pie_raw.get("sources_coverage_audit")
        if pie_raw.get("status") == "COMPLETE" and pie_raw.get("pie_genes"):
            raw_pg = pie_raw["pie_genes"]
            if isinstance(raw_pg, dict):
                raw_pg = next(iter(raw_pg.values()))
            pie_genes = [str(g).upper() for g in raw_pg]
            p_g2i = {g: i for i, g in enumerate(pie_genes)}
            shared_pg = [g for g in genes if g in p_g2i]
            idx_ours = np.array([g2i[g] for g in shared_pg], dtype=int)
            idx_pie = np.array([p_g2i[g] for g in shared_pg], dtype=int)

            # Match predictions to pilot_cids by (library, perturbation_gene)
            by_key = {}
            for rec in pie_raw["predictions"]:
                pert = str(rec.get("perturbation", rec.get("pert", ""))).upper()
                ctx = str(rec.get("context", ""))
                lib = "GWAS" if "GWAS" in ctx.upper() else ("RQC" if "RQC" in ctx.upper() else "ANY")
                by_key[(lib, pert)] = rec
                by_key[("ANY", pert)] = rec

            matched_i, pie_dp, pie_lfc, pie_pde = [], [], [], []
            for i, (lb, tg) in enumerate(zip(pilot_libs, pilot_genes)):
                rec = by_key.get((lb, tg)) or by_key.get(("ANY", tg))
                if rec is not None:
                    matched_i.append(i)
                    pie_dp.append(np.asarray(rec["delta_p_pred"], dtype=np.float64)[idx_pie])
                    pie_lfc.append(np.asarray(rec["lfc_pred"], dtype=np.float64)[idx_pie])
                    pie_pde.append(np.asarray(rec["p_de"], dtype=np.float64)[idx_pie])

            if matched_i:
                m_obs = obs_delta[matched_i][:, idx_ours]
                m_tgenes = [pilot_genes[i] for i in matched_i]
                pie_dp_m = np.vstack(pie_dp)
                pie_lfc_m = np.vstack(pie_lfc)
                pie_pde_m = np.vstack(pie_pde)
                pie_comp["n_matched_conditions"] = len(matched_i)
                pie_comp["n_shared_genes"] = len(shared_pg)
                pie_comp["PIE_delta_p_pred"] = evaluate_continuous_matrix(m_obs, pie_dp_m, shared_pg, m_tgenes)
                pie_comp["PIE_lfc_pred"] = evaluate_continuous_matrix(m_obs, pie_lfc_m, shared_pg, m_tgenes)
                # Direct p_de DEG AUPRC check!
                pde_auprcs = []
                for k_i in range(len(matched_i)):
                    t100 = np.argsort(np.abs(m_obs[k_i]))[::-1][:100]
                    yb = np.zeros(len(shared_pg), dtype=np.int32)
                    yb[t100] = 1
                    pde_auprcs.append(float(average_precision_score(yb, pie_pde_m[k_i])))
                pie_comp["PIE_p_de_deg_auprc_top100_mean"] = round(float(np.mean(pde_auprcs)), 5)
                # Matched baselines & CellGemma on EXACT SAME shared_pg subset!
                pie_comp["matched_B02_R0"] = evaluate_continuous_matrix(m_obs, pred_b02[matched_i][:, idx_ours], shared_pg, m_tgenes)
                pie_comp["matched_B03_R5"] = evaluate_continuous_matrix(m_obs, pred_b03[matched_i][:, idx_ours], shared_pg, m_tgenes)
                pie_comp["matched_B05_ridge"] = evaluate_continuous_matrix(m_obs, pred_b05[matched_i][:, idx_ours], shared_pg, m_tgenes)
                if len(cg_eval_indices) == len(pilot_cids):
                    for ck in ("CellGemma_R0_k562_transfer", "CellGemma_R5_k562_transfer", "CellGemma_R5_dev_calibrated"):
                        if ck in cg_pred_mats:
                            pie_comp[f"matched_{ck}"] = evaluate_continuous_matrix(m_obs, cg_pred_mats[ck][matched_i][:, idx_ours], shared_pg, m_tgenes)
                # Paired tests on harmonized PIE gene axis!
                pie_comp["paired_PIE_dp_minus_B02_R0"] = paired_bootstrap_and_perm(
                    pie_comp["PIE_delta_p_pred"]["per_cond_pearson"], pie_comp["matched_B02_R0"]["per_cond_pearson"]
                )
                pie_comp["paired_PIE_dp_minus_B03_R5"] = paired_bootstrap_and_perm(
                    pie_comp["PIE_delta_p_pred"]["per_cond_pearson"], pie_comp["matched_B03_R5"]["per_cond_pearson"]
                )
                if "matched_CellGemma_R0_k562_transfer" in pie_comp:
                    pie_comp["paired_PIE_dp_minus_CellGemma_R0"] = paired_bootstrap_and_perm(
                        pie_comp["PIE_delta_p_pred"]["per_cond_pearson"], pie_comp["matched_CellGemma_R0_k562_transfer"]["per_cond_pearson"]
                    )

    # 4. Evaluate STATE (NB18a) — S2-supported subset ONLY + explicit UNSUPPORTED tracking!
    state_path = ROOT / "08_predictions" / "raw" / "state_nb18a_gse273677_pilot.json"
    state_comp: dict[str, Any] = {"present": state_path.exists()}
    if state_path.exists():
        st_raw = json.loads(state_path.read_text(encoding="utf-8"))
        state_comp["status"] = st_raw.get("status")
        state_comp["se600m_transform_sec"] = st_raw.get("se600m_transform_sec")
        state_comp["vocabulary_audit"] = st_raw.get("vocabulary_audit")
        state_comp["per_condition_status_counts"] = pd.Series(
            [r["prediction_status"] for r in st_raw.get("per_condition_status", [])]
        ).value_counts().to_dict()
        for variant_key in ("st_se_replogle", "st_hvg_replogle"):
            v = st_raw.get(variant_key, {})
            if v.get("status") == "COMPLETE" and v.get("predicted_deltas"):
                v_genes = [str(g).upper() for g in v.get("var_names", [])]
                v_g2i = {g: i for i, g in enumerate(v_genes)}
                shared_sg = [g for g in genes if g in v_g2i]
                if len(shared_sg) >= 50:
                    idx_o = np.array([g2i[g] for g in shared_sg], dtype=int)
                    idx_v = np.array([v_g2i[g] for g in shared_sg], dtype=int)
                    m_i, m_pred = [], []
                    for i, tg in enumerate(pilot_genes):
                        if tg in v["predicted_deltas"]:
                            m_i.append(i)
                            m_pred.append(np.asarray(v["predicted_deltas"][tg]["delta"], dtype=np.float64)[idx_v])
                    if m_i:
                        m_obs = obs_delta[m_i][:, idx_o]
                        m_tgenes = [pilot_genes[i] for i in m_i]
                        state_comp[variant_key] = {
                            "n_supported_scored": len(m_i),
                            "n_shared_genes": len(shared_sg),
                            "infer_sec": v.get("infer_sec"),
                            "metrics": evaluate_continuous_matrix(m_obs, np.vstack(m_pred), shared_sg, m_tgenes),
                            "matched_B02_R0": evaluate_continuous_matrix(m_obs, pred_b02[m_i][:, idx_o], shared_sg, m_tgenes),
                            "matched_B03_R5": evaluate_continuous_matrix(m_obs, pred_b03[m_i][:, idx_o], shared_sg, m_tgenes),
                        }
                else:
                    state_comp[variant_key] = {
                        "status": v.get("status"),
                        "infer_sec": v.get("infer_sec"),
                        "note": f"Output space is latent/non-gene-symbol ({len(v_genes)} dims, {len(shared_sg)} HGNC overlap); evaluated via ST-HVG for gene-space comparison.",
                        "n_predicted_perts": len(v.get("predicted_deltas", {})),
                    }
            else:
                state_comp[variant_key] = {"status": v.get("status")}

    # 5. Paired Hypothesis Tests & Corrected Statistical Power Analysis (Problem 4!)
    paired_tests: dict[str, Any] = {}
    power_tables: list[dict[str, Any]] = []
    primary_sigma_d = 0.08
    primary_sigma_lbl = "B05_ridge - B03_R5"

    # Always compute baseline paired comparisons
    paired_tests["B03_R5_minus_B02_R0"] = paired_bootstrap_and_perm(
        continuous_19138["B03_context_mean_R5"]["per_cond_pearson"],
        continuous_19138["B02_external_R0_crispri_mean"]["per_cond_pearson"],
    )
    paired_tests["B05_ridge_minus_B03_R5"] = paired_bootstrap_and_perm(
        continuous_19138["B05_ridge_val_tuned_R5"]["per_cond_pearson"],
        continuous_19138["B03_context_mean_R5"]["per_cond_pearson"],
    )
    power_tables.extend(paired_power_table(paired_tests["B05_ridge_minus_B03_R5"]["paired_sd"], "B05_ridge - B03_R5"))

    if len(cg_eval_indices) >= 5:
        b02_sub = [continuous_19138["B02_external_R0_crispri_mean"]["per_cond_pearson"][i] for i in cg_eval_indices]
        b03_sub = [continuous_19138["B03_context_mean_R5"]["per_cond_pearson"][i] for i in cg_eval_indices]
        b05_sub = [continuous_19138["B05_ridge_val_tuned_R5"]["per_cond_pearson"][i] for i in cg_eval_indices]

        cg_r0_k = continuous_19138["CellGemma_R0_k562_transfer"]["per_cond_pearson"]
        cg_r5_k = continuous_19138["CellGemma_R5_k562_transfer"]["per_cond_pearson"]
        cg_r5_c = continuous_19138["CellGemma_R5_dev_calibrated"]["per_cond_pearson"]

        paired_tests["H1_TrackA_CellGemma_R0_k562_minus_B02_R0"] = paired_bootstrap_and_perm(cg_r0_k, b02_sub)
        paired_tests["H1_TrackB_CellGemma_R5_k562_minus_B03_R5"] = paired_bootstrap_and_perm(cg_r5_k, b03_sub)
        paired_tests["H1_TrackB_CellGemma_R5_devcal_minus_B03_R5"] = paired_bootstrap_and_perm(cg_r5_c, b03_sub)
        paired_tests["H2_RefDep_CellGemma_R5_minus_CellGemma_R0_k562"] = paired_bootstrap_and_perm(cg_r5_k, cg_r0_k)
        paired_tests["Comp_CellGemma_R5_k562_minus_B05_ridge"] = paired_bootstrap_and_perm(cg_r5_k, b05_sub)
        paired_tests["Comp_CellGemma_R5_devcal_minus_B05_ridge"] = paired_bootstrap_and_perm(cg_r5_c, b05_sub)

        # Primary power calculation uses REAL CellGemma_R5 vs B03_R5 empirical paired sigma_d!
        sig_cg_r5 = paired_tests["H1_TrackB_CellGemma_R5_k562_minus_B03_R5"]["paired_sd"]
        sig_cg_r0 = paired_tests["H1_TrackA_CellGemma_R0_k562_minus_B02_R0"]["paired_sd"]
        power_tables.extend(paired_power_table(sig_cg_r5, "CellGemma_R5_k562 - B03_R5"))
        power_tables.extend(paired_power_table(sig_cg_r0, "CellGemma_R0_k562 - B02_R0"))
        if len(cg_eval_indices) == 25:
            primary_sigma_d = max(sig_cg_r5, 0.01)
            primary_sigma_lbl = "CellGemma_R5 − B03_R5"

    if "paired_PIE_dp_minus_B02_R0" in pie_comp:
        power_tables.extend(paired_power_table(pie_comp["paired_PIE_dp_minus_B02_R0"]["paired_sd"], "PIE_delta_p - B02_R0"))

    # 6. Cross-Cohort Reference-Dependence Summary (GSE273677, GSE285092, GSE327644, GSE314342)
    cross_cohorts = [
        {"cohort_label": "GSE273677\nEndoC-βH1 (n=25)", "R0_external": continuous_19138["B02_external_R0_crispri_mean"]["pearson_all_mean"], "R5_context": continuous_19138["B03_context_mean_R5"]["pearson_all_mean"]},
    ]
    p285 = ROOT / "09_analysis" / "pilot_power_grade_a" / "gse285092_grade_a_baseline_eval.tsv"
    if p285.exists():
        df285 = pd.read_csv(p285, sep="\t")
        r0_285 = float(df285["r_R0_external"].mean())
        r5_285 = float(df285["r_B03_same_line_ctx"].mean())
        cross_cohorts.append({"cohort_label": "GSE285092\nOsteosarcoma (n=25)", "R0_external": round(r0_285, 5), "R5_context": round(r5_285, 5)})

    p327 = ROOT / "09_analysis" / "cohort_gse327644" / "gse327644_condition_baselines.tsv"
    if p327.exists():
        df327 = pd.read_csv(p327, sep="\t")
        for st_lbl, st_key in [("GSE327644\nMac Ctrl (n=110)", "Ctrl"), ("GSE327644\nMac LPS (n=110)", "LPS")]:
            sub_st = df327[df327["state"] == st_key]
            r0_v = float(sub_st.loc[sub_st["reference_level"] == "R0", "pearson_mean"].iloc[0])
            r5_v = float(sub_st.loc[sub_st["reference_level"] == "R5", "pearson_mean"].iloc[0])
            cross_cohorts.append({"cohort_label": st_lbl, "R0_external": round(r0_v, 5), "R5_context": round(r5_v, 5)})

    p314 = ROOT / "09_analysis" / "cohort_gse314342" / "nb05c_gse314342_report.json"
    if p314.exists():
        d314 = json.loads(p314.read_text(encoding="utf-8"))
        rows_314 = d314.get("baselines_D4_unseen_donor", [])
        if rows_314:
            r0_v = [r["pearson_mean"] for r in rows_314 if r["reference_level"] == "R0"][0]
            r5_v = [r["pearson_mean"] for r in rows_314 if r["reference_level"] == "R5"][0]
            n_val_314 = rows_314[0].get("n_val_conds_D4", 20)
            cross_cohorts.append({"cohort_label": f"GSE314342\nT-Cell D4 (n={n_val_314})", "R0_external": round(float(r0_v), 5), "R5_context": round(float(r5_v), 5)})

    # 6b. GWAS vs RQC Library Stratification (Hypothesis H4 Pilot!) + Greedy Sensitivity Check
    h4_lib_strat: dict[str, Any] = {}
    if len(cg_eval_indices) == len(pilot_cids):
        for lib_name in ("GWAS", "RQC"):
            l_idx = [i for i, lb in enumerate(pilot_libs) if lb == lib_name]
            h4_lib_strat[lib_name] = {
                "n_conditions": len(l_idx),
                "B02_R0_mean": round(float(np.mean([continuous_19138["B02_external_R0_crispri_mean"]["per_cond_pearson"][i] for i in l_idx])), 5),
                "B03_R5_mean": round(float(np.mean([continuous_19138["B03_context_mean_R5"]["per_cond_pearson"][i] for i in l_idx])), 5),
                "B05_ridge_mean": round(float(np.mean([continuous_19138["B05_ridge_val_tuned_R5"]["per_cond_pearson"][i] for i in l_idx])), 5),
                "CellGemma_R0_k562_mean": round(float(np.mean([continuous_19138["CellGemma_R0_k562_transfer"]["per_cond_pearson"][i] for i in l_idx])), 5),
                "CellGemma_R5_k562_mean": round(float(np.mean([continuous_19138["CellGemma_R5_k562_transfer"]["per_cond_pearson"][i] for i in l_idx])), 5),
                "CellGemma_R5_devcal_mean": round(float(np.mean([continuous_19138["CellGemma_R5_dev_calibrated"]["per_cond_pearson"][i] for i in l_idx])), 5),
                "CellGemma_R5_dir_acc": round(float(np.mean([e04a_results["CellGemma_R5"]["per_cond_dir_acc"][i] for i in l_idx])), 5),
                "PIE_delta_p_mean": round(float(np.mean([pie_comp["PIE_delta_p_pred"]["per_cond_pearson"][i] for i in l_idx])), 5) if "PIE_delta_p_pred" in pie_comp else None,
            }

    greedy_sens = []
    if cg_g05_path.exists():
        greedy_sens = json.loads(cg_g05_path.read_text(encoding="utf-8")).get("greedy_sensitivity_checks", [])

    # 7. Assemble full JSON & TSV outputs + Diagnostic Figure
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cellgemma_source": cg_source,
        "cellgemma_n_scored": len(cg_eval_indices),
        "cellgemma_telemetry": cg_telemetry,
        "cellgemma_greedy_sensitivity": greedy_sens,
        "precision_and_parity_e08": analyze_precision_parity(),
        "e04a_residual_ranking": e04a_results,
        "gse273677_continuous_models_19138": continuous_19138,
        "gse273677_h4_library_stratification": h4_lib_strat,
        "pie_harmonized_subset_comparison": pie_comp,
        "state_external_evaluation": state_comp,
        "paired_hypothesis_tests": paired_tests,
        "corrected_power_primary_sigma_d": round(float(primary_sigma_d), 5),
        "corrected_power_primary_label": primary_sigma_lbl,
        "corrected_power_table": power_tables,
        "cross_cohort_reference_replication": cross_cohorts,
    }

    (out_dir / "stage_b_multi_model_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(power_tables).to_csv(out_dir / "corrected_paired_power_table.tsv", sep="\t", index=False)

    # Generate publication diagnostic figure in BOTH workspace & artifacts dir!
    fig_ws = out_dir / "phase0_v1_1_diagnostic_summary.png"
    make_publication_figure(summary, fig_ws)
    if ARTIFACT_DIR.exists():
        make_publication_figure(summary, ARTIFACT_DIR / "phase0_v1_1_diagnostic_summary.png")

    # Compact stdout summary
    print("=== STAGE B MULTI-MODEL EVALUATION COMPLETE ===")
    print(f"CellGemma source: {cg_source} (n={len(cg_eval_indices)})")
    print("\n--- GSE273677 (19,138 genes) Continuous Summary ---")
    for k, v in continuous_19138.items():
        print(f"  {k:32s}: r={v['pearson_all_mean']:.4f} | top500={v['pearson_top500_mean']:.4f} | AUPRC={v['deg_auprc_top100_mean']:.4f} | PDS={v['pds_l1_mean']:.4f} | PW_r={v['pathway_pearson_mean']:.4f} | KD<0={v['target_kd_neg_rate']:.2f}")
    print("\n--- Arm E04A Residual Ranking Summary ---")
    for k, v in e04a_results.items():
        print(f"  {k:28s}: SP@20={v['signed_precision_at_20']:.4f} | SP@50={v['signed_precision_at_50']:.4f} | Ov@50={v['unsigned_top50_overlap']:.4f} | Dir={v.get('directional_accuracy_predicted_genes', v.get('directional_accuracy_top50_pred')):.4f}")
    print("\n--- Key Paired Hypothesis Tests ---")
    for k, v in paired_tests.items():
        print(f"  {k:44s}: diff={v['mean_diff']:+.4f} (sd={v['paired_sd']:.4f}, 95%CI=[{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}], p={v['perm_p_two_sided']:.4f})")
    if "PIE_delta_p_pred" in pie_comp:
        print(f"\n--- PIE Harmonized ({pie_comp['n_shared_genes']} genes, n={pie_comp['n_matched_conditions']}) ---")
        print(f"  PIE delta_p_pred: r={pie_comp['PIE_delta_p_pred']['pearson_all_mean']:.4f} | p_de AUPRC={pie_comp['PIE_p_de_deg_auprc_top100_mean']:.4f} | PDS={pie_comp['PIE_delta_p_pred']['pds_l1_mean']:.4f}")
        print(f"  Matched B02 R0  : r={pie_comp['matched_B02_R0']['pearson_all_mean']:.4f} | AUPRC={pie_comp['matched_B02_R0']['deg_auprc_top100_mean']:.4f}")
        print(f"  Matched B03 R5  : r={pie_comp['matched_B03_R5']['pearson_all_mean']:.4f} | AUPRC={pie_comp['matched_B03_R5']['deg_auprc_top100_mean']:.4f}")
    print(f"\nSaved evaluation JSON -> {out_dir / 'stage_b_multi_model_evaluation.json'}")
    print(f"Saved figure -> {fig_ws}")


if __name__ == "__main__":
    main()
