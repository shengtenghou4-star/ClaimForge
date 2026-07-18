from __future__ import annotations

import numpy as np
import pandas as pd

from claimforge.monitoring import drift_report, population_stability_index, score_drift


def test_psi_detects_shift():
    rng = np.random.default_rng(4)
    reference = pd.Series(rng.normal(0, 1, 4_000))
    stable = pd.Series(rng.normal(0.02, 1, 4_000))
    shifted = pd.Series(rng.normal(1.2, 1, 4_000))
    assert population_stability_index(reference, stable) < 0.10
    assert population_stability_index(reference, shifted) > 0.25


def test_drift_report_and_score_summary():
    reference = pd.DataFrame({"x": np.arange(1000), "y": np.arange(1000)})
    current = pd.DataFrame({"x": np.arange(1000) + 500, "y": np.arange(1000)})
    report = drift_report(reference, current, ["x", "y"])
    assert set(report.feature) == {"x", "y"}
    summary = score_drift(np.linspace(0, 1, 1000), np.linspace(0.2, 1, 1000))
    assert summary["score_psi"] >= 0
