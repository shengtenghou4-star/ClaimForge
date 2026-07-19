from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from claimforge.security_controls import app


def test_security_control_cli_states_assurance_boundary(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["--output-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path / "control_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "passed"
    assert report["blocking_findings"] == 0
    assert "no third-party assurance" in report["assurance_scope"]
    markdown = (tmp_path / "control_report.md").read_text(encoding="utf-8")
    assert "self-authored automated release gate" in markdown
    assert "not a third-party audit" in markdown
