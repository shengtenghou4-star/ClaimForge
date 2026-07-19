from __future__ import annotations

import sqlite3

import pandas as pd
import pytest

from claimforge.case_evidence import EvidenceConflict, EvidenceStore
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


def test_evidence_snapshot_rejects_conflicting_overwrite(tmp_path):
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
    repeat = evidence.put(
        case_id=case["id"],
        claim_id="CLM-001",
        payload=_payload("CLM-001"),
        model_version="model-v1",
        source="test",
    )

    with pytest.raises(EvidenceConflict):
        evidence.put(
            case_id=case["id"],
            claim_id="CLM-001",
            payload={**_payload("CLM-001"), "claim_amount": 999_999.0},
            model_version="model-v2",
            source="overwrite-attempt",
        )

    assert first["created"] is True
    assert repeat["created"] is False
    assert repeat["payload"]["claim_amount"] == 20_000.0
    assert "fraud_label" not in repeat["payload"]
    assert repeat["integrity_valid"] is True


def test_evidence_and_audit_tables_are_append_only(tmp_path):
    database = tmp_path / "claimforge.db"
    cases = CaseStore(database)
    case = cases.create_case(_seed("CLM-LOCKED", 0.75))
    evidence = EvidenceStore(database)
    evidence.put(
        case_id=case["id"],
        claim_id="CLM-LOCKED",
        payload=_payload("CLM-LOCKED"),
        model_version="model-v1",
        source="test",
    )

    connection = sqlite3.connect(database)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        connection.execute(
            "UPDATE case_evidence SET payload_sha256 = 'tampered' WHERE case_id = ?",
            (case["id"],),
        )
    connection.rollback()
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        connection.execute(
            "DELETE FROM audit_events WHERE case_id = ?",
            (case["id"],),
        )
    connection.close()

    report = evidence.integrity_report()
    assert report["status"] == "passed"
    assert report["invalid_case_ids"] == []


def test_adjudicated_feedback_exports_only_strong_labels(tmp_path):
    database = tmp_path / "claimforge.db"
    cases = CaseStore(database)
    evidence = EvidenceStore(database)

    positive = cases.create_case(_seed("CLM-POS", 0.80))
    negative = cases.create_case(_seed("CLM-NEG", 0.45))
    weak = cases.create_case(_seed("CLM-WEAK", 0.55))
    for case, claim_id in [
        (positive, "CLM-POS"),
        (negative, "CLM-NEG"),
        (weak, "CLM-WEAK"),
    ]:
        evidence.put(
            case_id=case["id"],
            claim_id=claim_id,
            payload=_payload(claim_id),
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

    cases.transition_case(weak["id"], status="triaged", actor="carol")
    cases.transition_case(weak["id"], status="closed", actor="carol")

    records = evidence.feedback_records()
    assert len(records) == 2
    assert {record["adjudicated_label"] for record in records} == {0, 1}
    assert {record["claim_id"] for record in records} == {"CLM-POS", "CLM-NEG"}
    assert all("fraud_label" not in record for record in records)
    assert all(":" in str(record["label_source"]) for record in records)

    summary = evidence.feedback_summary()
    assert summary["adjudicated_cases"] == 2
    assert summary["positive_cases"] == 1
    assert summary["negative_cases"] == 1
    assert summary["positive_rate"] == 0.5
    assert summary["integrity_status"] == "passed"

    output = evidence.export_feedback(tmp_path / "feedback.csv")
    exported = pd.read_csv(output)
    assert set(exported["adjudicated_label"]) == {0, 1}
    assert "payload_sha256" in exported
