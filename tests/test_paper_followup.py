from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_paper_followup as followup  # noqa: E402


def test_logit_is_finite_at_probability_boundaries() -> None:
    transformed = followup.logit(np.array([0.0, 0.5, 1.0]))
    assert np.isfinite(transformed).all()
    assert transformed[1] == pytest.approx(0.0)


def test_paired_bootstrap_detects_identical_scores() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    result = followup.paired_bootstrap_difference(
        y_true,
        scores,
        scores,
        lambda y, p: float(np.mean((p >= 0.5) == y)),
        repetitions=50,
        seed=42,
    )
    assert result["difference"] == pytest.approx(0.0)
    assert result["ci_low"] == pytest.approx(0.0)
    assert result["ci_high"] == pytest.approx(0.0)


def test_half_year_period_excludes_invalid_month() -> None:
    frame = pd.DataFrame(
        {
            "Year": [1994, 1994, 1995],
            "MonthClaimed": ["Jan", "0", "Oct"],
        }
    )
    dated, invalid = followup.add_half_year_period(frame, "Year")
    assert invalid == 1
    assert dated["_period_label"].tolist() == ["1994H1", "1995H2"]


def test_suspect_feature_sets_cover_all_combinations() -> None:
    result = followup.suspect_feature_sets(
        ["fraudfoundp", "year", "fault", "repnumber", "numberofsuppliments"]
    )
    assert len(result) == 8
    assert "plus_fault" in result
    assert "fault" not in result["plus_fault"]
    assert "repnumber" in result["plus_fault"]
    assert result["plus_fault_repnumber_numberofsuppliments"] == ["fraudfoundp", "year"]


def test_subgroup_point_metrics_uses_one_global_capacity_cut() -> None:
    groups = np.array(["a", "a", "b", "b", "b", "a"])
    y_true = np.array([1, 0, 1, 0, 0, 0])
    scores = np.array([0.9, 0.1, 0.8, 0.7, 0.2, 0.3])
    metrics = followup.subgroup_point_metrics(groups, y_true, scores, 0.5)
    selected_total = sum(
        round(float(row["selection_rate"]) * int(row["rows"])) for row in metrics.values()
    )
    assert selected_total == 3
    assert metrics["a"]["true_positive_rate"] == pytest.approx(1.0)
    assert metrics["b"]["true_positive_rate"] == pytest.approx(1.0)


def test_top_fraction_metric_returns_lift() -> None:
    y_true = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    scores = np.array([0.9, 0.2, 0.8, 0.1, 0.05, 0.04, 0.03, 0.02, 0.01, 0.0])
    lift = followup.top_fraction_metric(y_true, scores, 0.2, "lift_vs_random")
    assert lift == pytest.approx(5.0)
