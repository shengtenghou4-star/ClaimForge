from __future__ import annotations

import pandas as pd

from claimforge.case_evidence import EvidenceStore
from claimforge.casework import CaseStore


def _seed(claim_id: str, probability: float) -> dict[str, object]:
    return {
        "claim_id": claim_id,
        "fraud_probability": probability,
        "claim_amount": 20_000.0,
        "expected_net_value": 5_000.0,
        "risk_band": "critical" if probability >= 0.60 else "high",
        "reason_codes": ["late_report"],
    }


def _payload(claim_id: str) -> dict[str, object]:
    return {
        "claim_id": claim_id,
        "policy_tenure_months": 3,
        "claim_amount": 20_000.0,
        "repair_estimate": 12_000.0,
        "fraud_label": 1,
    }


def test_evidence_snapshot_is_immutable(tmp_path):
    database = tmp_path / "claimforge.db"
    cases = CaseStore(database)
    case = cases.create_case(_seed("CLM-001", 0.75))
    evidence = EvidenceStore(database)

    first = evidence.put(
        case_id=case["id"],
        claim_id="CLM-001",
        payload=_payload("CLM-001"),
        model_version="model-v1",
        source="test",
    )
    second = evidence.put(
        case_id=case["id"],
        claim_id="CLM-001",
        payload={**_payload("CLM-001"), "claim_amount": 999_999.0},
        model_version="model-v2",
        source="overwrite-attempt",
    )

    assert first["created"] is True
    assert second["created"] is False
    assert second["payload"]["claim_amount"] == 20_000.0
    assert "fraud_label" not in second["payload"]
    assert second["model_version"] == "model-v1"


def test_adjudicated_feedback_exports_conservative_labels(tmp_path):
    database = tmp_path / "claimforge.db"
    cases = CaseStore(database)
    evidence = EvidenceStore(database)

    positive = cases.create_case(_seed("CLM-POS", 0.80))
    negative = cases.create_case(_seed("CLM-NEG", 0.45))
    evidence.put(
        case_id=positive["id"],
        claim_id="CLM-POS",
        payload=_payload("CLM-POS"),
        model_version="model-v1",
        source="test",
    )
    evidence.put(
        case_id=negative["id"],
        claim_id="CLM-NEG",
        payload=_payload("CLM-NEG"),
        model_version="model-v1",
        source="test",
    )

    cases.transition_case(positive["id"], status="triaged", actor="alice")
    cases.transition_case(positive["id"], status="investigating", actor="alice")
    cases.transition_case(positive["id"], status="referred", actor="alice")
    cases.transition_case(
        positive["id"],
        status="recovered",
        actor="alice",
        disposition="suspected_fraud",
    )

    cases.transition_case(negative["id"], status="triaged", actor="bob")
    cases.transition_case(
        negative["id"],
        status="cleared",
        actor="bob",
        disposition="legitimate",
    )

    records = evidence.feedback_records()
    assert len(records) == 2
    assert {record["adjudicated_label"] for record in records} == {0, 1}
    assert all("fraud_label" not in record for record in records)

    summary = evidence.feedback_summary()
    assert summary["adjudicated_cases"] == 2
    assert summary["positive_cases"] == 1
    assert summary["negative_cases"] == 1
    assert summary["positive_rate"] == 0.5

    output = evidence.export_feedback(tmp_path / "feedback.csv")
    exported = pd.read_csv(output)
    assert set(exported["adjudicated_label"]) == {0, 1}
    assert "payload_sha256" in exported
