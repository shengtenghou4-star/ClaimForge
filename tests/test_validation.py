from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from claimforge.validation import (
    calibration_table,
    capacity_curve,
    expected_calibration_error,
    label_coverage_by_period,
    paired_bootstrap_difference,
    population_stability_index,
    subgroup_diagnostics,
    summarize_stability,
)


def test_capacity_curve_rewards_correct_ranking() -> None:
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    scores = np.array([0.9, 0.2, 0.8, 0.1, 0.05, 0.04, 0.03, 0.02, 0.01, 0.0])
    row = capacity_curve(y, scores, [0.2])[0]
    assert row["capacity"] == 2
    assert row["positives_found"] == 2
    assert row["positive_capture"] == 1.0
    assert row["lift_vs_random"] == 5.0


def test_calibration_and_psi_are_well_formed() -> None:
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    table = calibration_table(y, scores, n_bins=4)
    assert len(table) == 4
    assert expected_calibration_error(y, scores, n_bins=4) == pytest.approx(0.15)
    stable = population_stability_index(scores, scores)
    assert stable["psi"] == pytest.approx(0.0)


def test_subgroup_diagnostics_uses_one_global_queue_cut() -> None:
    groups = pd.Series(["a", "a", "b", "b", "b", "a"])
    y = np.array([1, 0, 1, 0, 0, 0])
    scores = np.array([0.9, 0.1, 0.8, 0.7, 0.2, 0.3])
    rows = subgroup_diagnostics(groups, y, scores, selection_fraction=0.5, min_rows=1)
    assert {row["group"] for row in rows} == {"a", "b"}
    assert sum(round(row["selection_rate"] * row["rows"]) for row in rows) == 3


def test_stability_summary() -> None:
    result = summarize_stability([0.7, 0.8, 0.9])
    assert result["runs"] == 3
    assert result["mean"] == pytest.approx(0.8)
    assert result["min"] == pytest.approx(0.7)
    assert result["max"] == pytest.approx(0.9)


def test_label_coverage_flags_periods_with_almost_no_labels() -> None:
    periods = pd.Series(["Jan"] * 100 + ["Feb"] * 100 + ["Mar"] * 100)
    y = np.array([1] * 10 + [0] * 90 + [0] * 100 + [1] * 8 + [0] * 92)
    rows = label_coverage_by_period(periods, y, quiet_ratio=0.25)
    assert [row["period"] for row in rows] == ["Jan", "Feb", "Mar"]
    assert [row["positives"] for row in rows] == [10, 0, 8]
    assert [row["label_quiet"] for row in rows] == [False, True, False]
    assert sum(row["rows"] for row in rows) == 300


def test_label_coverage_rejects_mismatched_inputs() -> None:
    with pytest.raises(ValueError):
        label_coverage_by_period(pd.Series(["a", "b"]), np.array([1]))
    with pytest.raises(ValueError):
        label_coverage_by_period(pd.Series(["a"]), np.array([1]), quiet_ratio=1.5)


def test_paired_bootstrap_detects_a_better_ranking() -> None:
    random = np.random.default_rng(7)
    y = (random.random(600) < 0.2).astype(int)
    informative = y * 0.6 + random.random(600) * 0.5
    noise = random.random(600)
    result = paired_bootstrap_difference(y, informative, noise, fraction=0.2, repetitions=200)
    assert result["repetitions"] == 200
    assert result["roc_auc_difference_95_ci"][0] > 0
    assert result["positives_found_difference_mean"] > 0
    assert result["roc_auc_share_not_better"] == 0.0
    same = paired_bootstrap_difference(y, noise, noise, repetitions=50)
    assert same["roc_auc_difference_mean"] == pytest.approx(0.0)
    assert same["positives_found_difference_mean"] == pytest.approx(0.0)
