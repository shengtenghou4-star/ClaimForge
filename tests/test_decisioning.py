from __future__ import annotations

import numpy as np

from claimforge.decisioning import (
    DecisionPolicy,
    calibration_table,
    capacity_frontier,
    classification_diagnostics,
    lift_table,
    threshold_frontier,
)


def test_lift_table_reconciles_and_front_loads_fraud(claims_frame, model_bundle):
    probabilities = model_bundle.predict_proba(claims_frame)
    table = lift_table(
        claims_frame.fraud_label,
        probabilities,
        claim_amounts=claims_frame.claim_amount,
    )
    assert table.claims.sum() == len(claims_frame)
    assert table.frauds.sum() == claims_frame.fraud_label.sum()
    assert table.iloc[-1].cumulative_fraud_capture == 1
    assert table.iloc[0].lift > 1


def test_calibration_threshold_and_economic_diagnostics(claims_frame, model_bundle):
    probabilities = model_bundle.predict_proba(claims_frame)
    diagnostics = classification_diagnostics(
        claims_frame.fraud_label,
        probabilities,
        threshold=model_bundle.threshold,
        claim_amounts=claims_frame.claim_amount,
    )
    assert diagnostics["review_count"] >= diagnostics["true_positive"]
    assert 0 <= diagnostics["amount_capture_rate"] <= 1
    assert np.isfinite(diagnostics["realized_net_value"])

    calibration = calibration_table(claims_frame.fraud_label, probabilities)
    assert calibration.claims.sum() == len(claims_frame)

    frontier = threshold_frontier(
        claims_frame.fraud_label,
        probabilities,
        claims_frame.claim_amount,
    )
    assert {"threshold", "realized_net_value", "review_rate"}.issubset(frontier)


def test_capacity_frontier_respects_increasing_capacity(claims_frame, model_bundle):
    probabilities = model_bundle.predict_proba(claims_frame)
    frontier = capacity_frontier(
        claims_frame,
        probabilities,
        capacities=[10, 25, 50],
        policy=DecisionPolicy(review_cost=60),
    )
    assert frontier.capacity.tolist() == [10, 25, 50]
    assert frontier.selected_claims.is_monotonic_increasing
    assert frontier.expected_net_value.is_monotonic_increasing
