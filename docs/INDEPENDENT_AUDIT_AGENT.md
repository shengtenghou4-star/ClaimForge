# Automated Security and Integrity Control Lane

> The filename is retained for compatibility with earlier links. The active public term is **automated security control lane**.

ClaimForge maintains a separate, **self-authored automated** release gate. It has its own GitHub Actions workflow, static and dependency scans, adversarial runtime checks, failure policy, and downloadable evidence.

It is **not a third-party audit**, penetration test, independent assurance opinion, SOC report, or enterprise certification. “Separate” means that the controls execute outside ordinary product CI; it does not mean organizational independence from the project author.

## Purpose and authority

Ordinary CI asks whether the implementation behaves as intended. The security-control lane asks whether specific high-risk behaviors can be exploited or misrepresented.

The lane may:

- classify control failures as critical, high, medium, or low;
- fail a pull request or release workflow;
- require adversarial regression tests;
- reject unsupported claims in public documentation;
- require remediation even when ordinary unit tests pass.

Critical and high failures are release-blocking.

## Current automated controls

| Control | Tested requirement |
|---|---|
| AUTH-001 | Protected endpoints fail closed when authentication is not configured. |
| AUTH-002 | Human actor identity is not accepted from mutable JSON fields. |
| EVID-001 | Conflicting evidence writes fail, SHA-256 integrity is checked, and database update/delete triggers are present. |
| LABEL-001 | Only strongly adjudicated outcomes enter the model-feedback export. |
| SQL-001 | Allowlisted case filters bind values and resist the tested injection payloads. |
| CI-001 | Security and runtime controls execute separately from ordinary product tests. |

Bandit test B608 cannot distinguish the hardcoded filter-clause allowlist from arbitrary SQL interpolation. That heuristic is delegated to SQL-001, which attacks the live query path with malicious status, assignee, and risk-band payloads. Other Bandit checks remain enabled.

## Recorded control evidence

The control workflow has produced:

- six of six mandatory runtime controls passing;
- zero unresolved critical or high control failures;
- zero Bandit findings in the recorded release run;
- zero known dependency vulnerabilities in the recorded release run;
- conflicting evidence overwrite rejected;
- direct tested SQL evidence changes rejected by triggers;
- required append-only triggers detected;
- tested SQL-injection payloads returning no unauthorized matches;
- ambiguous closure producing no feedback labels.

These results are point-in-time automated evidence for the covered paths. They do not establish security against every threat, every dependency version, privileged infrastructure compromise, or a full carrier deployment.

## Local execution

Use the accurately scoped command:

```bash
pip install -e ".[dev,audit]"
claimforge-controls --output-dir artifacts/security_controls
```

Outputs:

```text
artifacts/security_controls/
├── control_report.json
├── control_report.md
├── bandit.json
├── bandit.txt
└── pip-audit.json
```

A non-zero exit code means at least one critical or high control failed.

The legacy `claimforge-audit` command and `artifacts/independent_audit` path remain available for compatibility with earlier releases. Their names should not be interpreted as third-party assurance.

## Mutation identity boundary

Case-creating and case-changing API calls require:

```http
X-Actor-ID: authenticated-user-or-service-id
```

The portable demonstration validates the header and forbids identity fields in request bodies. A real deployment must populate identity through an authenticated gateway or service mesh; a client-supplied header alone is not enterprise identity assurance.

## Authentication boundary

Protected endpoints require `CLAIMFORGE_API_KEY` by default. When no key is configured, the API returns a service-configuration error rather than exposing scoring or case data.

`CLAIMFORGE_ALLOW_UNAUTHENTICATED=true` exists only for an isolated local demonstration and must not be enabled in a shared environment.

## Evidence and model-artifact controls

Evidence snapshots:

- remove hidden synthetic labels before persistence;
- store a canonical payload and SHA-256 digest;
- reject changed repeat writes;
- install **append-only** database triggers that block update and deletion;
- verify integrity before retrieval or feedback export.

These are append-only constraints and integrity verification inside the demonstrated SQLite architecture. They do not provide signed provenance, globally tamper-proof storage, or protection from every fully privileged administrator.

Model bundles have `.sha256` sidecars. ClaimForge verifies the digest before `joblib.load`; a missing or mismatched checksum degrades readiness and blocks scoring.

## Label policy

Feedback labels are deliberately conservative:

- positive: `recovered` and `suspected_fraud`;
- negative: `cleared` and `legitimate`;
- closed, duplicate, settled, and insufficient-evidence cases are excluded.

This does not solve selective-investigation bias. It prevents ambiguous operational states from being treated as training truth.
