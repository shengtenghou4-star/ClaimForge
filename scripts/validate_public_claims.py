from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PUBLIC_FILES = (
    "README.md",
    "docs/RECRUITER_ONE_PAGER.md",
    "docs/RESUME_AND_INTERVIEW_PROOF.md",
    "docs/VALIDATION_SUITE.md",
    "docs/PROVIDER_BENCHMARK.md",
    "docs/EVIDENCE_CLAIMS.md",
    "docs/ECONOMIC_ASSUMPTIONS.md",
    "docs/INDEPENDENT_AUDIT_AGENT.md",
    "site/index.html",
    "site/video.html",
    "site/validation.html",
)

FORBIDDEN_PATTERNS = {
    r"\bindependent audit passed\b": "Do not imply third-party assurance.",
    r"\bindependent security audit\b": "Use self-authored automated security controls.",
    r"\baudited insurance\b": "Use control-tested or security-gated.",
    r"\baudited model\b": "The model has automated controls, not an external audit opinion.",
    r"\bimmutable evidence\b": "Use append-only constraints and integrity verification.",
    r"\bimmutable result\b": "Use locked or versioned result evidence.",
    r"\bvalidated (economic|financial|dollar) (value|savings|benefit)\b": (
        "Synthetic economics are assumption-driven sensitivity analysis."
    ),
    r"\bsecond fraud dataset\b": "COIL 2000 is an insurance marketing task, not fraud.",
    r"\bcarrier[- ]proven\b": "No carrier pilot has been completed.",
    r"\bproduction[- ]certified\b": "No production certification has been completed.",
}

REQUIRED_PHRASES = {
    "README.md": (
        "1994–1996",
        "COIL 2000 is not a fraud dataset",
        "assumption-driven sensitivity analysis",
        "self-authored automated security controls",
        "not a claim of state-of-the-art fraud detection",
    ),
    "docs/VALIDATION_SUITE.md": (
        "120 of 238",
        "policy ownership—not fraud",
        "1994–1996",
        "not a state-of-the-art claim",
    ),
    "docs/PROVIDER_BENCHMARK.md": (
        "not a future period",
        "total reimbursement alone",
        "label process is not documented",
        "Within-band ROC-AUC",
        "Patient sex and race are not used",
        "scored a second time",
    ),
    "docs/INDEPENDENT_AUDIT_AGENT.md": (
        "not a third-party audit",
        "self-authored automated",
        "append-only",
    ),
    "site/index.html": (
        "Assumption-driven economics",
        "Automated security controls",
        "No production carrier performance is claimed",
    ),
    "site/validation.html": (
        "120 of 238",
        "policy ownership—not fraud",
        "1994–1996",
        "not a state-of-the-art claim",
    ),
}


def validate_public_claims(root: Path = ROOT) -> list[str]:
    errors: list[str] = []
    for relative in PUBLIC_FILES:
        path = root / relative
        if not path.exists():
            errors.append(f"Missing public evidence file: {relative}")
            continue
        text = path.read_text(encoding="utf-8")
        for pattern, explanation in FORBIDDEN_PATTERNS.items():
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                errors.append(
                    f"{relative}: prohibited wording {match.group(0)!r}. {explanation}"
                )
        for phrase in REQUIRED_PHRASES.get(relative, ()):
            if phrase not in text:
                errors.append(f"{relative}: missing required evidence boundary {phrase!r}")

    claims_path = root / "docs/evidence/evidence_claims.json"
    if not claims_path.exists():
        errors.append("Missing docs/evidence/evidence_claims.json")
    else:
        claims = json.loads(claims_path.read_text(encoding="utf-8"))
        if claims.get("schema_version") != "1.0":
            errors.append("Evidence claims schema_version must be 1.0")
        records = claims.get("claims", [])
        claim_ids = {record.get("id") for record in records}
        required_ids = {
            "synthetic-operating-proof",
            "historical-fraud-ranking",
            "coil-cross-task-benchmark",
            "economic-sensitivity",
            "security-control-lane",
            "evidence-integrity",
        }
        missing_ids = required_ids - claim_ids
        if missing_ids:
            errors.append(f"Evidence claims matrix missing IDs: {sorted(missing_ids)}")
        for record in records:
            if not record.get("supported_wording") or not record.get("not_established"):
                errors.append(f"Incomplete evidence claim record: {record.get('id')!r}")
    return errors


def main() -> None:
    errors = validate_public_claims()
    if errors:
        raise SystemExit("\n".join(f"- {error}" for error in errors))
    print(f"Validated evidence wording across {len(PUBLIC_FILES)} public files")


if __name__ == "__main__":
    main()
