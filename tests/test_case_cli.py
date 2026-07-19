from __future__ import annotations

import json

import pandas as pd
from typer.testing import CliRunner

from claimforge.case_cli import app
from claimforge.casework import CaseStore

runner = CliRunner()


def _scored_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "claim_id": "CLM-CLI-001",
                "claim_amount": 20_000.0,
                "fraud_probability": 0.80,
                "repair_estimate": 12_000.0,
                "days_to_report": 18,
                "body_shop_distance_km": 60.0,
                "prior_claims": 3,
                "policy_tenure_months": 2,
                "coverage_limit": 50_000.0,
                "police_report": False,
                "witness_count": 0,
                "fraud_label": 1,
            },
            {
                "claim_id": "CLM-CLI-002",
                "claim_amount": 12_000.0,
                "fraud_probability": 0.55,
                "repair_estimate": 10_000.0,
                "days_to_report": 8,
                "body_shop_distance_km": 20.0,
                "prior_claims": 1,
                "policy_tenure_months": 18,
                "coverage_limit": 50_000.0,
                "police_report": True,
                "witness_count": 1,
                "fraud_label": 0,
            },
            {
                "claim_id": "CLM-CLI-003",
                "claim_amount": 4_000.0,
                "fraud_probability": 0.02,
                "repair_estimate": 4_000.0,
                "days_to_report": 1,
                "body_shop_distance_km": 5.0,
                "prior_claims": 0,
                "policy_tenure_months": 40,
                "coverage_limit": 25_000.0,
                "police_report": True,
                "witness_count": 1,
                "fraud_label": 0,
            },
        ]
    )


def test_case_cli_import_work_and_export_feedback(tmp_path):
    data = tmp_path / "scored.csv"
    database = tmp_path / "claimforge.db"
    feedback = tmp_path / "feedback.csv"
    _scored_frame().to_csv(data, index=False)

    imported = runner.invoke(
        app,
        [
            "import-queue",
            "--data",
            str(data),
            "--database",
            str(database),
            "--capacity",
            "2",
            "--model-version",
            "test-model-v1",
        ],
    )
    assert imported.exit_code == 0, imported.output
    import_result = json.loads(imported.output)
    assert import_result["created_count"] == 2
    assert import_result["evidence_snapshots"] == 2

    listed = runner.invoke(app, ["list", "--database", str(database), "--status", "new"])
    assert listed.exit_code == 0
    assert len(json.loads(listed.output)) == 2

    store = CaseStore(database)
    case = store.list_cases(limit=1)[0]
    shown = runner.invoke(app, ["show", case["id"], "--database", str(database)])
    assert shown.exit_code == 0
    assert json.loads(shown.output)["evidence"]["model_version"] == "test-model-v1"

    triaged = runner.invoke(
        app,
        [
            "transition",
            case["id"],
            "triaged",
            "--actor",
            "alice",
            "--database",
            str(database),
            "--expected-version",
            "1",
        ],
    )
    assert triaged.exit_code == 0, triaged.output

    cleared = runner.invoke(
        app,
        [
            "transition",
            case["id"],
            "cleared",
            "--actor",
            "alice",
            "--database",
            str(database),
            "--disposition",
            "legitimate",
            "--expected-version",
            "2",
        ],
    )
    assert cleared.exit_code == 0, cleared.output

    note = runner.invoke(
        app,
        [
            "note",
            case["id"],
            "Invoice verified.",
            "--author",
            "alice",
            "--database",
            str(database),
        ],
    )
    assert note.exit_code == 0

    metrics = runner.invoke(app, ["metrics", "--database", str(database)])
    assert metrics.exit_code == 0
    metrics_payload = json.loads(metrics.output)
    assert metrics_payload["adjudication_feedback"]["adjudicated_cases"] == 1

    exported = runner.invoke(
        app,
        ["export-feedback", "--database", str(database), "--output", str(feedback)],
    )
    assert exported.exit_code == 0, exported.output
    frame = pd.read_csv(feedback)
    assert len(frame) == 1
    assert frame.iloc[0]["adjudicated_label"] == 0
    assert "fraud_label" not in frame.columns
