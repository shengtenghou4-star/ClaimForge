from __future__ import annotations

from fastapi.testclient import TestClient

from claimforge.modeling import save_bundle
from claimforge.service import (
    create_app,
    get_bundle,
    get_case_store,
    get_evidence_store,
)


ACTOR_HEADERS = {"X-Actor-ID": "alice"}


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


def _client(
    tmp_path,
    monkeypatch,
    model_bundle,
    *,
    allow_unauthenticated: bool = True,
) -> TestClient:
    model_path = save_bundle(model_bundle, tmp_path / "model.joblib")
    monkeypatch.setenv("CLAIMFORGE_MODEL_PATH", str(model_path))
    monkeypatch.setenv("CLAIMFORGE_DB_PATH", str(tmp_path / "claimforge.db"))
    if allow_unauthenticated:
        monkeypatch.setenv("CLAIMFORGE_ALLOW_UNAUTHENTICATED", "true")
    else:
        monkeypatch.delenv("CLAIMFORGE_ALLOW_UNAUTHENTICATED", raising=False)
    get_bundle.cache_clear()
    get_case_store.cache_clear()
    get_evidence_store.cache_clear()
    return TestClient(create_app())


def test_api_health_and_score(tmp_path, monkeypatch, model_bundle):
    client = _client(tmp_path, monkeypatch, model_bundle)
    health = client.get("/health").json()
    assert health["model_ready"] is True
    assert health["case_store_ready"] is True
    assert health["evidence_store_ready"] is True
    assert health["authentication_ready"] is True
    response = client.post("/score", json=_payload())
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert body["decision"] in {"review", "clear"}
    assert isinstance(body["reason_codes"], list)


def test_api_fails_closed_when_authentication_is_not_configured(
    tmp_path, monkeypatch, model_bundle
):
    monkeypatch.delenv("CLAIMFORGE_API_KEY", raising=False)
    client = _client(
        tmp_path,
        monkeypatch,
        model_bundle,
        allow_unauthenticated=False,
    )
    health = client.get("/health").json()
    assert health["status"] == "degraded"
    assert health["authentication_ready"] is False
    response = client.post("/score", json=_payload())
    assert response.status_code == 503
    assert "authentication is not configured" in response.json()["detail"]


def test_api_validates_financial_relationships(tmp_path, monkeypatch, model_bundle):
    client = _client(tmp_path, monkeypatch, model_bundle)
    payload = _payload()
    payload["deductible"] = 100_000
    response = client.post("/score", json=payload)
    assert response.status_code == 422


def test_case_mutations_require_trusted_actor_header(tmp_path, monkeypatch, model_bundle):
    client = _client(tmp_path, monkeypatch, model_bundle)
    body = {"claim_id": "CLM-NO-ACTOR", "claim": _payload()}
    assert client.post("/cases/from-score", json=body).status_code == 400
    spoofed = client.post(
        "/cases/from-score",
        json={**body, "actor": "spoofed-user"},
        headers=ACTOR_HEADERS,
    )
    assert spoofed.status_code == 422


def test_case_operations_api_runs_full_investigation_workflow(
    tmp_path, monkeypatch, model_bundle
):
    client = _client(tmp_path, monkeypatch, model_bundle)
    create = client.post(
        "/cases/from-score",
        json={
            "claim_id": "CLM-API-001",
            "claim": _payload(),
            "priority": 1,
            "assignee": "alice",
        },
        headers={"X-Actor-ID": "triage-api"},
    )
    assert create.status_code == 201
    case = create.json()
    assert case["claim_id"] == "CLM-API-001"
    assert case["status"] == "new"
    assert case["version"] == 1

    evidence = client.get(f"/cases/{case['id']}/evidence")
    assert evidence.status_code == 200
    assert evidence.json()["claim_id"] == "CLM-API-001"
    assert evidence.json()["payload"]["claim_amount"] == 14200.0
    assert evidence.json()["model_version"]
    assert evidence.json()["integrity_valid"] is True

    transition = client.patch(
        f"/cases/{case['id']}",
        json={
            "status": "triaged",
            "assignee": "alice",
            "expected_version": 1,
            "note": "Identity and policy checks completed.",
        },
        headers=ACTOR_HEADERS,
    )
    assert transition.status_code == 200
    assert transition.json()["status"] == "triaged"
    assert transition.json()["version"] == 2

    note = client.post(
        f"/cases/{case['id']}/notes",
        json={"body": "Repair invoice requested."},
        headers=ACTOR_HEADERS,
    )
    assert note.status_code == 201

    detail = client.get(f"/cases/{case['id']}")
    assert detail.status_code == 200
    assert len(detail.json()["notes"]) == 2
    assert detail.json()["version"] == 3

    investigating = client.patch(
        f"/cases/{case['id']}",
        json={"status": "investigating", "expected_version": 3},
        headers=ACTOR_HEADERS,
    )
    assert investigating.status_code == 200
    assert investigating.json()["version"] == 4

    cleared = client.patch(
        f"/cases/{case['id']}",
        json={
            "status": "cleared",
            "disposition": "legitimate",
            "expected_version": 4,
        },
        headers=ACTOR_HEADERS,
    )
    assert cleared.status_code == 200
    assert cleared.json()["status"] == "cleared"

    listing = client.get("/cases", params={"status": "cleared"})
    assert listing.status_code == 200
    assert len(listing.json()) == 1

    audit = client.get(f"/cases/{case['id']}/audit")
    assert audit.status_code == 200
    assert len(audit.json()["events"]) == 5
    assert {event["actor"] for event in audit.json()["events"]} == {
        "alice",
        "triage-api",
    }

    metrics = client.get("/cases/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["total_cases"] == 1

    feedback = client.get("/cases/feedback/summary")
    assert feedback.status_code == 200
    assert feedback.json()["adjudicated_cases"] == 1
    assert feedback.json()["negative_cases"] == 1
    assert feedback.json()["integrity_status"] == "passed"

    export = client.get("/cases/feedback/export")
    assert export.status_code == 200
    assert "adjudicated_label" in export.text
    assert "CLM-API-001" in export.text

    duplicate = client.post(
        "/cases/from-score",
        json={"claim_id": "CLM-API-001", "claim": _payload()},
        headers={"X-Actor-ID": "api"},
    )
    assert duplicate.status_code == 409


def test_api_key_can_protect_operational_endpoints(tmp_path, monkeypatch, model_bundle):
    monkeypatch.setenv("CLAIMFORGE_API_KEY", "secret-key")
    client = _client(tmp_path, monkeypatch, model_bundle)
    assert client.post("/score", json=_payload()).status_code == 401
    assert (
        client.post(
            "/score",
            json=_payload(),
            headers={"X-API-Key": "secret-key"},
        ).status_code
        == 200
    )
