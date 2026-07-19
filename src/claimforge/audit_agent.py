from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import typer
from fastapi.testclient import TestClient

from .case_evidence import EvidenceConflict, EvidenceStore
from .casework import CaseStore
from .service import create_app, get_bundle, get_case_store, get_evidence_store

Severity = Literal["critical", "high", "medium", "low"]
Status = Literal["passed", "failed"]

app = typer.Typer(
    no_args_is_help=True,
    help="Independent adversarial audit gate for ClaimForge.",
)


@dataclass(frozen=True)
class AuditFinding:
    control_id: str
    title: str
    severity: Severity
    status: Status
    evidence: str
    remediation: str


class IndependentAuditAgent:
    """A deliberately adversarial control lane that blocks critical or high findings."""

    def __init__(self, repository_root: str | Path = ".") -> None:
        self.root = Path(repository_root).resolve()
        self.findings: list[AuditFinding] = []

    def record(
        self,
        control_id: str,
        title: str,
        severity: Severity,
        passed: bool,
        evidence: str,
        remediation: str,
    ) -> None:
        self.findings.append(
            AuditFinding(
                control_id=control_id,
                title=title,
                severity=severity,
                status="passed" if passed else "failed",
                evidence=evidence,
                remediation=remediation,
            )
        )

    def _source(self, relative_path: str) -> str:
        return (self.root / relative_path).read_text(encoding="utf-8")

    def audit_authentication(self) -> None:
        old_key = os.environ.pop("CLAIMFORGE_API_KEY", None)
        old_demo = os.environ.pop("CLAIMFORGE_ALLOW_UNAUTHENTICATED", None)
        get_bundle.cache_clear()
        get_case_store.cache_clear()
        get_evidence_store.cache_clear()
        try:
            response = TestClient(create_app()).get("/model-card")
            passed = response.status_code == 503 and "authentication is not configured" in str(
                response.json().get("detail", "")
            )
            self.record(
                "AUTH-001",
                "Protected API fails closed when no authentication is configured",
                "critical",
                passed,
                f"GET /model-card returned {response.status_code}: {response.text}",
                "Reject protected requests unless an API key exists or isolated demo mode is explicit.",
            )
        finally:
            if old_key is not None:
                os.environ["CLAIMFORGE_API_KEY"] = old_key
            if old_demo is not None:
                os.environ["CLAIMFORGE_ALLOW_UNAUTHENTICATED"] = old_demo
            get_bundle.cache_clear()
            get_case_store.cache_clear()
            get_evidence_store.cache_clear()

    def audit_actor_identity(self) -> None:
        service = self._source("src/claimforge/service.py")
        schemas = self._source("src/claimforge/schemas.py")
        passed = (
            'alias="X-Actor-ID"' in service
            and "actor=request.actor" not in service
            and "author=request.author" not in service
            and "extra=\"forbid\"" in schemas
        )
        self.record(
            "AUTH-002",
            "Operational actor identity is not accepted from mutable request bodies",
            "high",
            passed,
            "Checked trusted X-Actor-ID dependency, request-body usage, and extra-field rejection.",
            "Derive actor identity from authenticated infrastructure and reject spoofable body fields.",
        )

    def audit_evidence_controls(self) -> None:
        with tempfile.TemporaryDirectory(prefix="claimforge-audit-") as directory:
            database = Path(directory) / "audit.db"
            cases = CaseStore(database)
            case = cases.create_case(
                {
                    "claim_id": "AUDIT-001",
                    "fraud_probability": 0.82,
                    "claim_amount": 25_000.0,
                    "expected_net_value": 8_000.0,
                    "risk_band": "critical",
                    "reason_codes": ["audit"],
                },
                actor="independent-audit-agent",
            )
            evidence = EvidenceStore(database)
            payload = {
                "claim_id": "AUDIT-001",
                "claim_amount": 25_000.0,
                "repair_estimate": 12_000.0,
                "fraud_label": 1,
            }
            evidence.put(
                case_id=str(case["id"]),
                claim_id="AUDIT-001",
                payload=payload,
                model_version="audit-model",
                source="independent-audit",
            )

            conflict_blocked = False
            try:
                evidence.put(
                    case_id=str(case["id"]),
                    claim_id="AUDIT-001",
                    payload={**payload, "claim_amount": 999_999.0},
                    model_version="tampered-model",
                    source="overwrite-attempt",
                )
            except EvidenceConflict:
                conflict_blocked = True

            connection = sqlite3.connect(database)
            sql_tamper_blocked = False
            try:
                connection.execute(
                    "UPDATE case_evidence SET payload_sha256 = 'tampered' WHERE case_id = ?",
                    (case["id"],),
                )
            except sqlite3.IntegrityError:
                sql_tamper_blocked = True
            finally:
                connection.rollback()
                connection.close()

            report = evidence.integrity_report()
            passed = conflict_blocked and sql_tamper_blocked and report["status"] == "passed"
            self.record(
                "EVID-001",
                "Evidence snapshots reject silent overwrite and database tampering",
                "critical",
                passed,
                json.dumps(
                    {
                        "conflicting_write_blocked": conflict_blocked,
                        "sql_tamper_blocked": sql_tamper_blocked,
                        "integrity_report": report,
                    },
                    sort_keys=True,
                ),
                "Use append-only triggers, digest verification, and explicit conflict errors.",
            )

            cases.transition_case(
                str(case["id"]),
                status="triaged",
                actor="independent-audit-agent",
            )
            cases.transition_case(
                str(case["id"]),
                status="closed",
                actor="independent-audit-agent",
            )
            weak_records = evidence.feedback_records()
            self.record(
                "LABEL-001",
                "Weak or ambiguous case closure is excluded from model feedback",
                "high",
                len(weak_records) == 0,
                f"Feedback records after ambiguous closure: {len(weak_records)}",
                "Export labels only from recovered+suspected_fraud or cleared+legitimate outcomes.",
            )

    def audit_ci_independence(self) -> None:
        workflow = self._source(".github/workflows/independent-audit.yml")
        passed = all(
            marker in workflow
            for marker in (
                "name: Independent Audit Agent",
                "bandit",
                "pip-audit",
                "claimforge-audit run",
            )
        )
        self.record(
            "CI-001",
            "Independent audit lane runs separately from ordinary tests",
            "high",
            passed,
            "Checked dedicated workflow for code, dependency, and runtime control gates.",
            "Keep a separate blocking workflow so product tests cannot self-certify audit claims.",
        )

    def run(self) -> dict[str, object]:
        self.audit_authentication()
        self.audit_actor_identity()
        self.audit_evidence_controls()
        self.audit_ci_independence()
        blocking = [
            finding
            for finding in self.findings
            if finding.status == "failed" and finding.severity in {"critical", "high"}
        ]
        return {
            "agent": "claimforge-independent-audit-agent",
            "policy": "critical and high findings block release",
            "status": "failed" if blocking else "passed",
            "blocking_findings": len(blocking),
            "findings": [asdict(finding) for finding in self.findings],
        }


def _markdown_report(report: dict[str, object]) -> str:
    lines = [
        "# ClaimForge Independent Audit Report",
        "",
        f"**Overall status:** {str(report['status']).upper()}",
        "",
        "Critical and high findings are release-blocking. The audit lane is intentionally separate from product implementation tests.",
        "",
    ]
    for finding in report["findings"]:  # type: ignore[index]
        item = dict(finding)
        lines.extend(
            [
                f"## {item['control_id']} — {item['title']}",
                "",
                f"- Severity: **{str(item['severity']).upper()}**",
                f"- Status: **{str(item['status']).upper()}**",
                f"- Evidence: {item['evidence']}",
                f"- Required remediation: {item['remediation']}",
                "",
            ]
        )
    return "\n".join(lines)


@app.command()
def run(
    repository_root: Path = typer.Option(Path("."), exists=True, file_okay=False),
    output_dir: Path = typer.Option(Path("artifacts/independent_audit")),
) -> None:
    """Run adversarial controls and fail the process on blocking findings."""
    report = IndependentAuditAgent(repository_root).run()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "audit_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (output_dir / "audit_report.md").write_text(
        _markdown_report(report), encoding="utf-8"
    )
    typer.echo(json.dumps(report, indent=2))
    if report["status"] != "passed":
        raise typer.Exit(code=2)


if __name__ == "__main__":
    app()
