from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_paper_experiments as paper  # noqa: E402


def test_canonical_and_strict_feature_boundary() -> None:
    frame = pd.DataFrame(
        {
            "FraudFound_P": [0, 1],
            "Year": [1994, 1995],
            "PolicyNumber": [1, 2],
            "RepNumber": [3, 4],
            "NumberOfSuppliments": [0, 1],
            "Fault": ["Policy Holder", "Third Party"],
            "Age": [30, 40],
        }
    )
    columns = paper.feature_columns(
        frame,
        target_column="FraudFound_P",
        year_column="Year",
        excluded_canonical=[
            "fraudfoundp",
            "year",
            "policynumber",
            "repnumber",
            "numberofsuppliments",
            "fault",
        ],
    )
    assert columns == ["Age"]
    assert paper.canonical("Number_Of Suppliments") == "numberofsuppliments"


def test_feature_manifest_marks_uncertain_and_post_intake_fields() -> None:
    frame = pd.DataFrame(
        {
            "FraudFound_P": [0],
            "Year": [1994],
            "PolicyNumber": [1],
            "RepNumber": [2],
            "NumberOfSuppliments": [0],
            "Fault": ["Policy Holder"],
            "Age": [30],
        }
    )
    manifest = paper.feature_manifest(frame, "FraudFound_P", "Year").set_index("column")
    assert manifest.loc["FraudFound_P", "availability"] == "target"
    assert manifest.loc["PolicyNumber", "availability"] == "identifier"
    assert manifest.loc["RepNumber", "availability"] == "post_intake"
    assert manifest.loc["NumberOfSuppliments", "availability"] == "post_intake"
    assert manifest.loc["Fault", "availability"] == "uncertain"
    assert manifest.loc["Age", "availability"] == "intake_candidate"


def test_adaptive_ece_is_zero_for_perfect_two_bin_calibration() -> None:
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.0, 0.0, 1.0, 1.0])
    assert paper.adaptive_ece(y_true, scores, n_bins=2) == pytest.approx(0.0)


def test_stratified_bootstrap_preserves_class_counts() -> None:
    y_true = np.array([0, 0, 0, 1, 1])
    indices = paper.stratified_bootstrap_indices(y_true, np.random.default_rng(42))
    sampled = y_true[indices]
    assert len(sampled) == len(y_true)
    assert int(sampled.sum()) == 2


def test_missingness_mechanisms_preserve_shape_and_create_missing_cells() -> None:
    frame = pd.DataFrame(
        {
            "Age": np.arange(20, 120),
            "Fault": ["Policy Holder", "Third Party"] * 50,
            "BasePolicy": ["Collision", "Liability"] * 50,
        }
    )
    for mechanism in ("mcar", "block", "targeted"):
        stressed = paper.apply_missingness(frame, 0.20, mechanism, seed=42)
        assert stressed.shape == frame.shape
        assert int(stressed.isna().sum().sum()) > 0


def test_prevalence_sampling_moves_prevalence_in_requested_direction() -> None:
    y_true = np.array([1] * 20 + [0] * 80)
    scores = np.linspace(0.99, 0.01, 100)
    lower_y, lower_scores = paper.prevalence_sample(y_true, scores, 0.10, seed=42)
    higher_y, higher_scores = paper.prevalence_sample(y_true, scores, 0.40, seed=42)
    assert len(lower_y) == len(lower_scores)
    assert len(higher_y) == len(higher_scores)
    assert lower_y.mean() < y_true.mean()
    assert higher_y.mean() > y_true.mean()


def test_economic_sensitivity_keeps_probability_and_value_strategies_separate() -> None:
    y_true = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    rows = paper.economic_sensitivity(
        y_true,
        scores,
        fractions=[0.20],
        review_costs=[85.0],
        recovery_rates=[0.55],
        correlations=[0.0],
        seed=42,
    )
    assert {row["strategy"] for row in rows} == {
        "probability_ranking",
        "expected_value_ranking",
    }
    assert all("semi_synthetic_net_value" in row for row in rows)


def test_split_is_strictly_chronological() -> None:
    frame = pd.DataFrame(
        {
            "Year": [1994, 1994, 1995, 1995, 1996, 1996],
            "FraudFound_P": [0, 1, 0, 1, 0, 1],
            "Age": [20, 21, 22, 23, 24, 25],
        }
    )
    split = paper.make_split(
        frame,
        target_column="FraudFound_P",
        year_column="Year",
        columns=["Age"],
        test_year=1996,
    )
    assert split.train_years == [1994, 1995]
    assert split.test_year == 1996
    assert len(split.train_x) == 4
    assert len(split.test_x) == 2
