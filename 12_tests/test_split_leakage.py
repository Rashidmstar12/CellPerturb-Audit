"""Leakage-prevention unit tests for train/val/test split partitions (Section 34)."""
from __future__ import annotations

import pandas as pd
import pytest


def assert_zero_condition_overlap(dev_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, key: str = "condition_id") -> None:
    dev_ids = set(dev_df[key])
    val_ids = set(val_df[key])
    test_ids = set(test_df[key])
    assert dev_ids.isdisjoint(test_ids), f"Train/test condition overlap: {dev_ids & test_ids}"
    assert val_ids.isdisjoint(test_ids), f"Val/test condition overlap: {val_ids & test_ids}"
    assert dev_ids.isdisjoint(val_ids), f"Train/val condition overlap: {dev_ids & val_ids}"


def assert_zero_donor_overlap(dev_df: pd.DataFrame, test_df: pd.DataFrame, donor_col: str = "donor_id") -> None:
    dev_d = set(dev_df[donor_col].dropna())
    test_d = set(test_df[donor_col].dropna())
    assert dev_d.isdisjoint(test_d), f"Forbidden donor overlap in S4 holdout: {dev_d & test_d}"


def assert_nested_reference_budgets(budget_map: dict[str, set[str]]) -> None:
    """Verify R0 <= R1 <= R2 <= R3 <= R4 <= R5 nested inclusion."""
    order = ["R0", "R1", "R2", "R3", "R4", "R5"]
    present = [lvl for lvl in order if lvl in budget_map]
    for a, b in zip(present, present[1:]):
        assert budget_map[a].issubset(budget_map[b]), f"Reference budget {a} is not a subset of {b}"


def test_split_overlap_detection():
    dev = pd.DataFrame({"condition_id": ["c1", "c2"], "donor_id": ["d1", "d1"]})
    val = pd.DataFrame({"condition_id": ["c3"], "donor_id": ["d2"]})
    test = pd.DataFrame({"condition_id": ["c4"], "donor_id": ["d3"]})
    assert_zero_condition_overlap(dev, val, test)
    assert_zero_donor_overlap(dev, test)

    leaked_test = pd.DataFrame({"condition_id": ["c2"], "donor_id": ["d1"]})
    with pytest.raises(AssertionError):
        assert_zero_condition_overlap(dev, val, leaked_test)
    with pytest.raises(AssertionError):
        assert_zero_donor_overlap(dev, leaked_test)


def test_nested_reference_budgets():
    good = {"R0": set(), "R1": {"p1"}, "R2": {"p1", "p2"}, "R3": {"p1", "p2", "p3"}}
    assert_nested_reference_budgets(good)
    bad = {"R1": {"p1", "p4"}, "R2": {"p1", "p2"}}
    with pytest.raises(AssertionError):
        assert_nested_reference_budgets(bad)
