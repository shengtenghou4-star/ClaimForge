from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_public_evidence_claims_are_scoped() -> None:
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "scripts/validate_public_claims.py"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
