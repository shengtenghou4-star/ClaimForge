from __future__ import annotations

from fastapi.testclient import TestClient

from claimforge.modeling import save_bundle
from claimforge.service import create_app, get_bundle


def _payload() -> dict[str, object]:
    return {
        "policy_tenure_months": 4,
        "customer_age": 34,
        "vehicle_age": 3,
        "annual_premium": 1650.0,
        "coverage_limit": 50000.0,
        "deductible": 500.0,
        "prior_claims": 2,
        "days_to_report": 16,
        "repair_estimate": 8400.0,
        "claim_amount": 14200.0,
        "body_shop_distance_km": 48.0,
        "police_report": False,
        "weekend_claim": True,
        "region": "west",
        "channel": "partner",
        "vehicle_type": "luxury",
        "coverage_type": "collision",
        "weather_severity": 0,
        "injury_count": 0,
        "witness_count": 0,
    }


def test_explainable_score_and_portfolio_endpoint(tmp_path, monkeypatch, model_bundle):
    model_path = save_bundle(model_bundle, tmp_path / "model.joblib")
    monkeypatch.setenv("CLAIMFORGE_MODEL_PATH", str(model_path))
    monkeypatch.setenv("CLAIMFORGE_ALLOW_UNAUTHENTICATED", "true")
    get_bundle.cache_clear()
    client = TestClient(create_app())

    score = client.post("/score", json=_payload())
    assert score.status_code == 200
    assert score.json()["reason_codes"]
    assert "X-Request-ID" in score.headers

    response = client.post(
        "/portfolio/analyze",
        json={
            "claims": [_payload(), {**_payload(), "region": "south", "claim_amount": 9000}],
            "policy": {"capacity": 2, "review_cost": 50, "recovery_rate": 0.6},
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["claims_scored"] == 2
    assert body["review_count"] <= 2
    assert body["segment_summary"]
    assert body["stress_summary"]


def test_api_key_protection(tmp_path, monkeypatch, model_bundle):
    model_path = save_bundle(model_bundle, tmp_path / "model.joblib")
    monkeypatch.setenv("CLAIMFORGE_MODEL_PATH", str(model_path))
    monkeypatch.setenv("CLAIMFORGE_API_KEY", "secret")
    get_bundle.cache_clear()
    client = TestClient(create_app())
    assert client.post("/score", json=_payload()).status_code == 401
    assert client.post("/score", json=_payload(), headers={"X-API-Key": "secret"}).status_code == 200
