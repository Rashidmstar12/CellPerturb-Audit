"""Leakage-prevention unit tests for empirical reference banks (Section 34)."""
from __future__ import annotations

import pandas as pd
import pytest


def assert_reference_excludes_test(
    ref_source_conditions: set[str],
    test_conditions: set[str],
    reference_level: str,
    target_dataset_id: str,
    ref_source_datasets: set[str],
) -> None:
    overlap = ref_source_conditions & test_conditions
    assert not overlap, f"Reference bank leaked test conditions: {overlap}"
    if reference_level == "R0":
        assert target_dataset_id not in ref_source_datasets, (
            f"R0 zero-reference bank illegally includes target dataset {target_dataset_id}"
        )


def test_reference_leakage_guards():
    assert_reference_excludes_test(
        ref_source_conditions={"ext_1", "ext_2"},
        test_conditions={"tgt_test_1"},
        reference_level="R0",
        target_dataset_id="D01_GSE314342",
        ref_source_datasets={"D00_Replogle"},
    )
    with pytest.raises(AssertionError):
        assert_reference_excludes_test(
            ref_source_conditions={"tgt_dev_1"},
            test_conditions={"tgt_test_1"},
            reference_level="R0",
            target_dataset_id="D01_GSE314342",
            ref_source_datasets={"D01_GSE314342"},
        )
    with pytest.raises(AssertionError):
        assert_reference_excludes_test(
            ref_source_conditions={"tgt_dev_1", "tgt_test_1"},
            test_conditions={"tgt_test_1"},
            reference_level="R3",
            target_dataset_id="D01_GSE314342",
            ref_source_datasets={"D01_GSE314342"},
        )
