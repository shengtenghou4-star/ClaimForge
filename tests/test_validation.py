from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from claimforge.validation import (
    calibration_table,
    capacity_curve,
    expected_calibration_error,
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
