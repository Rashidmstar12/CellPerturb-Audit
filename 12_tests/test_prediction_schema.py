"""Unit tests for standardized prediction_manifest.parquet schema (Section 27)."""
from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "07_src"))
from evaluation.schema import (
    PREDICTION_MANIFEST_COLUMNS,
    validate_prediction_manifest,
)


def _sample_valid_row() -> dict:
    return {
        "prediction_id": "pred_0001",
        "run_id": "run_pilot_001",
        "model_name": "B02_global_mean",
        "model_revision": "v1.0",
        "dataset_id": "D03_GSE273677",
        "evaluation_track": "Track_A",
        "split_id": "S5",
        "condition_id": "D03_GSE273677::INS::CRISPRi",
        "perturbation_gene": "INS",
        "perturbation_type": "CRISPRi",
        "cell_context": "EndoC-betaH1",
        "donor_id": "cell_line",
        "reference_level": "R0",
        "reference_type": "global_external",
        "control_profile_id": "ctrl_pool_01",
        "random_seed": 42,
        "gene_id": "ENSG00000254647",
        "observed_expression_scale": "log1p_cp10k",
        "predicted_expression": 1.25,
        "predicted_delta": -0.45,
        "predicted_residual": -0.10,
        "predicted_rank": 1,
        "predicted_direction": -1,
        "precision": "fp64_cpu",
        "runtime_seconds": 0.05,
        "peak_gpu_memory": 0.0,
        "prediction_status": "COMPLETE",
    }


def test_valid_prediction_manifest():
    df = pd.DataFrame([_sample_valid_row()])
    assert list(df.columns) == PREDICTION_MANIFEST_COLUMNS
    validate_prediction_manifest(df)


def test_rejects_leaked_ground_truth_column():
    row = _sample_valid_row()
    row["observed_delta"] = -0.50
    df = pd.DataFrame([row])
    with pytest.raises(ValueError, match="Leakage error"):
        validate_prediction_manifest(df)
