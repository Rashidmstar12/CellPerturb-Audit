"""CellPerturb-Audit: A validated four-layer reliability audit toolkit for cellular perturbation models.

Provides model-agnostic primitives covering:
  - Layer 1: Empirical reference dependence and clipping audits
  - Layer 2: Raw and variance-standardized signed residual ranking (SP@K) with cluster-aware inference
  - Layer 3: Autoregressive signed-token generation integrity and defect atlas
  - Layer 4: Systema-style centroid accuracy, DEG-weighted calibrated metrics, DRF, and replicate-aware DE
  - Framework validation suite (C1-C6 positive and negative controls)
  - Standardized JSON/Markdown Reliability Audit Card reporting
"""
from __future__ import annotations

from cellperturb_audit.autoregressive import (
    ParsedSignedOutput,
    audit_autoregressive_outputs,
    parse_signed_gene_output,
    pairwise_topk_signed_jaccard,
)
from cellperturb_audit.calibrated import (
    _pairwise_distance,
    audit_calibrated_metrics,
    centroid_accuracy,
    centroid_accuracy_from_distance,
    dynamic_range_fraction,
    interpolated_duplicate_prediction,
    model_recovery_fraction,
    weighted_delta_r2,
    weighted_mse,
    weighted_residual_cosine,
)
from cellperturb_audit.controls import run_control_suite
from cellperturb_audit.core import (
    AuditConfig,
    AuditDataset,
    PredictionBundle,
    audit_predictions,
    bh_fdr,
    effective_clipped_reference,
    paired_cluster_inference,
    pearson_nan,
    safe_sp_at_k,
    spearman_nan,
    sp_at_k_from_signed_lists,
    standardize_residuals,
)
from cellperturb_audit.replicate_de import (
    audit_replicate_de,
    donor_moderated_t_de,
)
from cellperturb_audit.reporting import render_audit_card, write_audit_card

__version__ = "2.2.1"

__all__ = [
    "__version__",
    "AuditConfig",
    "AuditDataset",
    "PredictionBundle",
    "ParsedSignedOutput",
    "audit_predictions",
    "run_control_suite",
    "audit_autoregressive_outputs",
    "audit_calibrated_metrics",
    "audit_replicate_de",
    "render_audit_card",
    "write_audit_card",
    "parse_signed_gene_output",
    "pairwise_topk_signed_jaccard",
    "centroid_accuracy",
    "centroid_accuracy_from_distance",
    "dynamic_range_fraction",
    "interpolated_duplicate_prediction",
    "model_recovery_fraction",
    "weighted_mse",
    "weighted_delta_r2",
    "weighted_residual_cosine",
    "donor_moderated_t_de",
    "effective_clipped_reference",
    "pearson_nan",
    "spearman_nan",
    "bh_fdr",
    "paired_cluster_inference",
    "safe_sp_at_k",
    "sp_at_k_from_signed_lists",
    "standardize_residuals",
]
