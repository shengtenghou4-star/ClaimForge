from __future__ import annotations

from claimforge.investigation import (
    InvestigationPolicy,
    build_investigation_queue,
    queue_summary,
)


def test_investigation_queue_respects_capacity_and_value(claims_frame, model_bundle):
    probabilities = model_bundle.predict_proba(claims_frame)
    policy = InvestigationPolicy(capacity=40, review_cost=60, recovery_rate=0.6)
    queue = build_investigation_queue(claims_frame, probabilities, policy=policy)
    assert len(queue) <= 40
    assert queue.expected_net_value.gt(0).all()
    assert queue.priority_rank.tolist() == list(range(1, len(queue) + 1))
    assert queue.expected_net_value.is_monotonic_decreasing


def test_queue_summary_is_economic(claims_frame, model_bundle):
    probabilities = model_bundle.predict_proba(claims_frame)
    queue = build_investigation_queue(claims_frame, probabilities)
    summary = queue_summary(claims_frame, probabilities, queue)
    assert summary["selected_claims"] == len(queue)
    assert summary["expected_net_value"] >= 0
    assert 0 <= summary["expected_recovery_capture"] <= 1
