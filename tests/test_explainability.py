from __future__ import annotations

from claimforge.explainability import explain_claim, reason_code_string


def test_explanations_are_ranked_and_human_readable():
    claim = {
        "days_to_report": 24,
        "body_shop_distance_km": 80,
        "police_report": False,
        "prior_claims": 3,
        "repair_estimate": 8_000,
        "claim_amount": 14_000,
        "policy_tenure_months": 2,
        "coverage_limit": 20_000,
        "witness_count": 0,
    }
    reasons = explain_claim(claim)
    codes = {reason["code"] for reason in reasons}
    assert {"late_report", "estimate_gap", "weak_corroboration"}.issubset(codes)
    assert all(0 <= float(reason["severity"]) <= 1 for reason in reasons)
    assert reasons == sorted(reasons, key=lambda item: float(item["severity"]), reverse=True)
    assert "late_report" in reason_code_string(claim)


def test_explanation_falls_back_to_model_interaction():
    ordinary = {
        "days_to_report": 1,
        "body_shop_distance_km": 4,
        "police_report": True,
        "prior_claims": 0,
        "repair_estimate": 10_000,
        "claim_amount": 9_500,
        "policy_tenure_months": 48,
        "coverage_limit": 100_000,
        "witness_count": 2,
    }
    assert explain_claim(ordinary) == []
    assert reason_code_string(ordinary) == "model_interaction"
