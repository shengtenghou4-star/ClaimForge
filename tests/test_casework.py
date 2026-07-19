from __future__ import annotations

import sqlite3

import pytest

from claimforge.casework import CaseStore, InvalidTransition, VersionConflict


def _seed(claim_id: str = "CLM-001") -> dict[str, object]:
    return {
        "claim_id": claim_id,
        "fraud_probability": 0.72,
        "claim_amount": 18_500.0,
        "expected_net_value": 7_238.0,
        "risk_band": "critical",
        "reason_codes": [
            {
                "code": "late_report",
                "description": "Late report",
                "evidence": "18 days",
                "severity": 0.8,
            }
        ],
        "priority": 1,
    }


def test_case_lifecycle_is_persistent_and_audited(tmp_path):
    store = CaseStore(tmp_path / "casework.db")
    created = store.create_case(_seed(), actor="triage-bot")
    assert created["status"] == "new"
    assert created["version"] == 1

    triaged = store.transition_case(
        created["id"],
        status="triaged",
        actor="alice",
        assignee="alice",
        expected_version=1,
        note="Initial document review complete.",
    )
    assert triaged["status"] == "triaged"
    assert triaged["assignee"] == "alice"
    assert triaged["version"] == 2

    note = store.add_note(created["id"], author="alice", body="Requested repair invoice.")
    assert note["case_id"] == created["id"]

    reloaded = CaseStore(tmp_path / "casework.db").get_case(created["id"])
    assert reloaded["status"] == "triaged"
    assert len(reloaded["notes"]) == 2
    assert len(store.audit_log(created["id"])) == 3


def test_case_transitions_and_versions_are_guarded(tmp_path):
    store = CaseStore(tmp_path / "casework.db")
    case = store.create_case(_seed())

    with pytest.raises(InvalidTransition):
        store.transition_case(case["id"], status="recovered", actor="alice")

    updated = store.transition_case(
        case["id"], status="triaged", actor="alice", expected_version=1
    )
    assert updated["version"] == 2

    with pytest.raises(VersionConflict):
        store.transition_case(
            case["id"], status="investigating", actor="bob", expected_version=1
        )


def test_case_import_is_idempotent_and_metrics_reconcile(tmp_path):
    store = CaseStore(tmp_path / "casework.db")
    result = store.bulk_create([_seed("CLM-001"), _seed("CLM-002")])
    assert len(result["created"]) == 2

    duplicate = store.bulk_create([_seed("CLM-001")])
    assert duplicate["duplicates"] == ["CLM-001"]

    with pytest.raises(sqlite3.IntegrityError):
        store.bulk_create([_seed("CLM-001")], skip_duplicates=False)

    metrics = store.metrics()
    assert metrics["total_cases"] == 2
    assert metrics["open_cases"] == 2
    assert sum(row["count"] for row in metrics["by_status"]) == 2
    assert len(store.list_cases(risk_band="critical")) == 2
