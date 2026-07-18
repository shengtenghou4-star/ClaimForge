from __future__ import annotations

import numpy as np
import pytest

from claimforge.risk import risk_band, segment_performance, stress_test_portfolio


def test_risk_bands_are_monotonic():
    assert risk_band(0.02) == "low"
    assert risk_band(0.15) == "medium"
    assert risk_band(0.45) == "high"
    assert risk_band(0.75) == "critical"


def test_stress_test_has_ordered_downside(claims_frame, model_bundle):
    probabilities = model_bundle.predict_proba(claims_frame)
    report = stress_test_portfolio(claims_frame, probabilities)
    base = report.loc[report.name == "base", "expected_loss"].item()
    combined = report.loc[report.name == "combined downside", "expected_loss"].item()
    assert combined > base
    assert report.loss_ratio.gt(0).all()


def test_segment_report_reconciles_claim_count(claims_frame, model_bundle):
    probabilities = model_bundle.predict_proba(claims_frame)
    report = segment_performance(claims_frame, probabilities, "region")
    assert report.claims.sum() == len(claims_frame)
    assert report.risk_adjusted_loss_ratio.ge(report.gross_loss_ratio).all()


def test_stress_test_rejects_bad_probability_length(claims_frame):
    with pytest.raises(ValueError):
        stress_test_portfolio(claims_frame, np.zeros(3))
