from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from claimforge.audit_agent import IndependentAuditAgent, app


def test_independent_audit_agent_passes_all_blocking_controls():
    root = Path(__file__).resolve().parents[1]
    report = IndependentAuditAgent(root).run()
    assert report["status"] == "passed"
    assert report["blocking_findings"] == 0
    controls = {finding["control_id"]: finding for finding in report["findings"]}
    assert controls["AUTH-001"]["status"] == "passed"
    assert controls["AUTH-002"]["status"] == "passed"
    assert controls["EVID-001"]["status"] == "passed"
    assert controls["LABEL-001"]["status"] == "passed"
    assert controls["SQL-001"]["status"] == "passed"
    assert controls["CI-001"]["status"] == "passed"


def test_audit_cli_writes_machine_and_human_readable_evidence(tmp_path):
    result = CliRunner().invoke(app, ["--output-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "audit_report.json").exists()
    assert (tmp_path / "audit_report.md").exists()
    assert '"status": "passed"' in result.output
