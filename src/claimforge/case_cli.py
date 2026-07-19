from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer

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


@app.command("import-queue")
def import_queue(
    data: Path = typer.Option(Path("artifacts/scored_claims.csv"), exists=True),
    database: Path = typer.Option(Path("artifacts/claimforge.db")),
    capacity: int = typer.Option(200, min=1, max=5_000),
    review_cost: float = typer.Option(85.0, min=0),
    recovery_rate: float = typer.Option(0.55, min=0, max=1),
    assignee: str | None = typer.Option(None),
    actor: str = typer.Option("case-cli"),
) -> None:
    """Import the highest-value scored claims into the persistent work queue."""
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
    for _, row in queue.iterrows():
        probability = float(row["fraud_probability"])
        seeds.append(
            {
                "claim_id": str(row["claim_id"]),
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
    typer.echo(
        json.dumps(
            {
                "created_count": len(result["created"]),
                "duplicate_count": len(result["duplicates"]),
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
    """Show a case with its notes."""
    typer.echo(json.dumps(_store(database).get_case(case_id), indent=2, default=str))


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
    typer.echo(json.dumps(_store(database).metrics(), indent=2, default=str))


if __name__ == "__main__":
    app()
