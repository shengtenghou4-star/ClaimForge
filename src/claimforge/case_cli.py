from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer

from .case_evidence import EvidenceStore
from .casework import CaseStore
from .explainability import explain_claim
from .investigation import InvestigationPolicy, build_investigation_queue
from .risk import risk_band

app = typer.Typer(
    no_args_is_help=True,
    help="Persistent investigation case operations for ClaimForge.",
)


def _store(database: Path) -> CaseStore:
    return CaseStore(database)


def _evidence(database: Path) -> EvidenceStore:
    _store(database)
    return EvidenceStore(database)


@app.command("import-queue")
def import_queue(
    data: Path = typer.Option(Path("artifacts/scored_claims.csv"), exists=True),
    database: Path = typer.Option(Path("artifacts/claimforge.db")),
    capacity: int = typer.Option(200, min=1, max=5_000),
    review_cost: float = typer.Option(85.0, min=0),
    recovery_rate: float = typer.Option(0.55, min=0, max=1),
    assignee: str | None = typer.Option(None),
    actor: str = typer.Option("case-cli"),
    model_version: str = typer.Option("unknown"),
) -> None:
    """Import the highest-value scored claims and preserve their feature snapshots."""
    frame = pd.read_csv(data)
    required = {"claim_id", "claim_amount", "fraud_probability"}
    missing = required - set(frame.columns)
    if missing:
        raise typer.BadParameter(f"Missing scored columns: {', '.join(sorted(missing))}")
    queue = build_investigation_queue(
        frame,
        frame["fraud_probability"],
        policy=InvestigationPolicy(
            capacity=capacity,
            review_cost=review_cost,
            recovery_rate=recovery_rate,
        ),
    )
    seeds = []
    rows_by_claim: dict[str, dict[str, object]] = {}
    for _, row in queue.iterrows():
        probability = float(row["fraud_probability"])
        claim_id = str(row["claim_id"])
        rows_by_claim[claim_id] = row.to_dict()
        seeds.append(
            {
                "claim_id": claim_id,
                "fraud_probability": probability,
                "claim_amount": float(row["claim_amount"]),
                "expected_net_value": float(row["expected_net_value"]),
                "risk_band": risk_band(probability),
                "reason_codes": explain_claim(row),
                "assignee": assignee,
                "priority": 1 if probability >= 0.60 else 2 if probability >= 0.30 else 3,
            }
        )
    result = _store(database).bulk_create(seeds, actor=actor, skip_duplicates=True)
    evidence = _evidence(database)
    evidence_created = 0
    for case in result["created"]:
        claim_id = str(case["claim_id"])
        snapshot = evidence.put(
            case_id=str(case["id"]),
            claim_id=claim_id,
            payload=rows_by_claim[claim_id],
            model_version=model_version,
            source="case-cli-import",
        )
        evidence_created += int(bool(snapshot["created"]))
    typer.echo(
        json.dumps(
            {
                "created_count": len(result["created"]),
                "duplicate_count": len(result["duplicates"]),
                "evidence_snapshots": evidence_created,
                "database": str(database),
            },
            indent=2,
        )
    )


@app.command("list")
def list_cases(
    database: Path = typer.Option(Path("artifacts/claimforge.db")),
    status: str | None = typer.Option(None),
    assignee: str | None = typer.Option(None),
    risk_band_filter: str | None = typer.Option(None, "--risk-band"),
    limit: int = typer.Option(100, min=1, max=1_000),
) -> None:
    """List prioritized cases as portable JSON."""
    cases = _store(database).list_cases(
        status=status,
        assignee=assignee,
        risk_band=risk_band_filter,
        limit=limit,
    )
    typer.echo(json.dumps(cases, indent=2, default=str))


@app.command()
def show(
    case_id: str,
    database: Path = typer.Option(Path("artifacts/claimforge.db")),
) -> None:
    """Show a case with notes and immutable evidence provenance."""
    result = _store(database).get_case(case_id)
    try:
        result["evidence"] = _evidence(database).get(case_id)
    except KeyError:
        result["evidence"] = None
    typer.echo(json.dumps(result, indent=2, default=str))


@app.command()
def transition(
    case_id: str,
    status: str,
    actor: str = typer.Option(...),
    database: Path = typer.Option(Path("artifacts/claimforge.db")),
    assignee: str | None = typer.Option(None),
    disposition: str | None = typer.Option(None),
    priority: int | None = typer.Option(None, min=1, max=5),
    note: str | None = typer.Option(None),
    expected_version: int | None = typer.Option(None, min=1),
) -> None:
    """Advance a case through a validated, audited workflow transition."""
    result = _store(database).transition_case(
        case_id,
        status=status,
        actor=actor,
        assignee=assignee,
        disposition=disposition,
        priority=priority,
        note=note,
        expected_version=expected_version,
    )
    typer.echo(json.dumps(result, indent=2, default=str))


@app.command()
def note(
    case_id: str,
    body: str,
    author: str = typer.Option(...),
    database: Path = typer.Option(Path("artifacts/claimforge.db")),
) -> None:
    """Append a timestamped investigation note."""
    result = _store(database).add_note(case_id, author=author, body=body)
    typer.echo(json.dumps(result, indent=2, default=str))


@app.command()
def metrics(database: Path = typer.Option(Path("artifacts/claimforge.db"))) -> None:
    """Summarize workload, ownership, overdue cases, and case value."""
    result = {
        "case_operations": _store(database).metrics(),
        "adjudication_feedback": _evidence(database).feedback_summary(),
    }
    typer.echo(json.dumps(result, indent=2, default=str))


@app.command("export-feedback")
def export_feedback(
    output: Path = typer.Option(Path("artifacts/adjudicated_feedback.csv")),
    database: Path = typer.Option(Path("artifacts/claimforge.db")),
) -> None:
    """Export conservatively labeled adjudicated evidence for offline review."""
    destination = _evidence(database).export_feedback(output)
    typer.echo(f"Adjudicated feedback written to {destination}")


if __name__ == "__main__":
    app()
