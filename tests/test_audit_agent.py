from __future__ import annotations

from pathlib import Path

from claimforge.audit_agent import IndependentAuditAgent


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
