from __future__ import annotations

import json
from pathlib import Path

import typer

from .audit_agent import IndependentAuditAgent

app = typer.Typer(
    no_args_is_help=True,
    help=(
        "Run ClaimForge's self-authored automated security and integrity controls. "
        "This command does not represent a third-party audit or assurance opinion."
    ),
)


def render_control_report(report: dict[str, object]) -> str:
    lines = [
        "# ClaimForge Automated Security Control Report",
        "",
        f"**Overall status:** {str(report['status']).upper()}",
        "",
        (
            "This is a self-authored automated release gate. It runs separately from ordinary "
            "product CI, but it is not a third-party audit, penetration test, or assurance opinion."
        ),
        "",
        "Critical and high control failures block release.",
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
    output_dir: Path = typer.Option(Path("artifacts/security_controls")),
) -> None:
    """Execute the automated release-blocking control suite."""
    report = IndependentAuditAgent(repository_root).run()
    scoped_report = {
        **report,
        "agent": "claimforge-automated-security-control-lane",
        "assurance_scope": (
            "self-authored automated controls; separate CI execution; no third-party assurance"
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "control_report.json").write_text(
        json.dumps(scoped_report, indent=2), encoding="utf-8"
    )
    (output_dir / "control_report.md").write_text(
        render_control_report(scoped_report), encoding="utf-8"
    )
    typer.echo(json.dumps(scoped_report, indent=2))
    if scoped_report["status"] != "passed":
        raise typer.Exit(code=2)


if __name__ == "__main__":
    app()
