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


def test_api_health_and_score(tmp_path, monkeypatch, model_bundle):
    model_path = save_bundle(model_bundle, tmp_path / "model.joblib")
    monkeypatch.setenv("CLAIMFORGE_MODEL_PATH", str(model_path))
    get_bundle.cache_clear()
    client = TestClient(create_app())
    assert client.get("/health").json()["model_ready"] is True
    response = client.post("/score", json=_payload())
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert body["decision"] in {"review", "clear"}


def test_api_validates_financial_relationships(tmp_path, monkeypatch, model_bundle):
    model_path = save_bundle(model_bundle, tmp_path / "model.joblib")
    monkeypatch.setenv("CLAIMFORGE_MODEL_PATH", str(model_path))
    get_bundle.cache_clear()
    client = TestClient(create_app())
    payload = _payload()
    payload["deductible"] = 100_000
    response = client.post("/score", json=payload)
    assert response.status_code == 422
