"""Standardized schemas and job status enums for CellPerturb-Audit (Sections 9, 27, 28)."""
from __future__ import annotations

from enum import Enum
from typing import Sequence
import pandas as pd

DATASET_MANIFEST_COLUMNS: list[str] = [
    "dataset_id", "dataset_name", "geo_accession", "sra_accession", "bioproject",
    "publication_doi", "publication_date", "first_public_data_release",
    "data_source_url", "download_url", "file_sha256", "species", "cell_type",
    "cell_line", "perturbation_type", "number_of_cells", "number_of_genes",
    "number_of_perturbations", "number_of_donors", "number_of_biological_replicates",
    "control_type", "data_license", "cellgemma_overlap_status", "pie_overlap_status",
    "state_overlap_status", "gears_overlap_status", "scgpt_overlap_status",
    "eligibility_status", "exclusion_reason",
]

PREDICTION_MANIFEST_COLUMNS: list[str] = [
    "prediction_id", "run_id", "model_name", "model_revision", "dataset_id",
    "evaluation_track", "split_id", "condition_id", "perturbation_gene",
    "perturbation_type", "cell_context", "donor_id", "reference_level",
    "reference_type", "control_profile_id", "random_seed", "gene_id",
    "observed_expression_scale", "predicted_expression", "predicted_delta",
    "predicted_residual", "predicted_rank", "predicted_direction",
    "precision", "runtime_seconds", "peak_gpu_memory", "prediction_status",
]


class PredictionStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETE = "COMPLETE"
    RETRY = "RETRY"
    OOM = "OOM"
    INVALID = "INVALID"
    UNSUPPORTED = "UNSUPPORTED"
    FAILED = "FAILED"


VALID_STATUSES = {s.value for s in PredictionStatus}
VALID_TRACKS = {"Track_A", "Track_B", "Track_C"}
VALID_REF_LEVELS = {"R0", "R1", "R2", "R3", "R4", "R5", "NONE"}


def validate_columns(df: pd.DataFrame, expected: Sequence[str], name: str = "table") -> None:
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def validate_prediction_manifest(df: pd.DataFrame) -> None:
    validate_columns(df, PREDICTION_MANIFEST_COLUMNS, "prediction_manifest")
    bad_status = set(df["prediction_status"].dropna().unique()) - VALID_STATUSES
    if bad_status:
        raise ValueError(f"Invalid prediction_status values: {bad_status}")
    bad_tracks = set(df["evaluation_track"].dropna().unique()) - VALID_TRACKS
    if bad_tracks:
        raise ValueError(f"Invalid evaluation_track values: {bad_tracks}")
    # Ensure observed ground-truth columns are NOT accidentally embedded in raw predictions
    forbidden_obs = {"observed_expression", "observed_delta", "observed_residual", "true_delta", "y_true"}
    leaked = forbidden_obs.intersection(set(df.columns))
    if leaked:
        raise ValueError(f"Leakage error: raw prediction manifest contains observed outcome columns {leaked}")
