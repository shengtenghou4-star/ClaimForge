# Independent Audit Agent

ClaimForge maintains a separate automated adversarial control lane named `claimforge-independent-audit-agent`.

It is independent at the **workflow, policy, test, and evidence** level: it has its own executable, GitHub Actions job, attack simulations, failure policy, and downloadable reports. It is not claimed to be a separately hosted human auditor or a second sentient model.

Its purpose is not to improve presentation or defend prior design decisions. Its purpose is to find reasons the system should **not** be released, sold, or represented as production-shaped.

## Authority

The audit agent may:

- classify findings as critical, high, medium, or low;
- fail the pull-request workflow;
- require adversarial regression tests;
- reject claims made in the README, API, dashboard, reports, or commercial material;
- require a finding to be fixed even when ordinary unit tests pass.

Critical and high findings are release-blocking. They cannot be waived merely because ClaimForge uses synthetic data or is presented as a demonstration.

## Independence boundary

The audit lane is separate from ordinary CI:

- ordinary CI asks whether the implementation behaves as its authors intended;
- the independent audit asks whether those intentions are secure, internally consistent, and honestly represented.

The audit agent has its own workflow, command-line entry point, runtime attack simulations, Bandit scan, dependency vulnerability scan, and downloadable evidence package.

## Current blocking controls

| Control | Requirement |
|---|---|
| AUTH-001 | Protected endpoints fail closed when authentication is not configured. |
| AUTH-002 | Human actor identity is derived from `X-Actor-ID`, not mutable JSON fields. |
| EVID-001 | Evidence rejects conflicting writes, verifies SHA-256 integrity, and is append-only at the database layer. |
| LABEL-001 | Only strongly adjudicated outcomes enter the model-feedback export. |
| SQL-001 | Allowlisted case filters resist SQL-injection payloads and bind all values. |
| CI-001 | Security and runtime audit checks run in a workflow separate from normal product tests. |

Bandit test B608 cannot distinguish the hardcoded filter-clause allowlist from arbitrary SQL interpolation. That single heuristic is delegated to SQL-001, which attacks the live query path with malicious status, assignee, and risk-band payloads. All other Bandit checks remain enabled.

## Verified 0.5 audit evidence

The independent release gate produced:

- six of six runtime controls passed;
- zero critical or high blocking findings remaining;
- zero Bandit findings across 3,810 lines of application code;
- zero known vulnerabilities across 68 audited dependency records;
- conflicting evidence overwrite blocked;
- direct SQL evidence tampering blocked;
- all required append-only triggers present;
- SQL injection payloads returned zero unauthorized matches;
- ambiguous closure produced zero feedback labels.

Ordinary CI independently produced 48 passing tests on Python 3.11 and Python 3.12 with 83.61% total branch-aware coverage, followed by successful product-smoke and non-root Docker build gates.

## Local execution

```bash
pip install -e ".[dev,audit]"
claimforge-audit --output-dir artifacts/independent_audit
```

Outputs:

```text
artifacts/independent_audit/
├── audit_report.json
├── audit_report.md
├── bandit.json
├── bandit.txt
└── pip-audit.json
```

A non-zero exit code means at least one critical or high finding remains unresolved.

## Mutation identity contract

Case-creating and case-changing API calls require:

```http
X-Actor-ID: authenticated-user-or-service-id
```

The demonstration API validates the header and forbids identity fields in request bodies. A real carrier deployment must replace the header trust boundary with identity supplied by its authentication gateway or service mesh.

## Authentication contract

Protected endpoints require `CLAIMFORGE_API_KEY` by default. When no key is configured, the API returns a service-configuration error rather than silently exposing scoring or case data.

`CLAIMFORGE_ALLOW_UNAUTHENTICATED=true` exists only for an isolated local demonstration. It must not be enabled in a shared environment.

## Evidence and model-artifact policy

Evidence snapshots:

- remove hidden synthetic labels before persistence;
- store a canonical payload and SHA-256 digest;
- reject repeat writes with changed payload or metadata;
- install database triggers that block update and deletion;
- verify integrity before retrieval or feedback export.

Model bundles are accompanied by a `.sha256` sidecar. ClaimForge verifies that digest before invoking `joblib.load`; a missing or mismatched checksum marks the service degraded and blocks scoring.

## Label policy

Feedback labels are deliberately conservative:

- positive: `recovered` **and** `suspected_fraud`;
- negative: `cleared` **and** `legitimate`;
- closed, duplicate, settled, and insufficient-evidence cases are excluded.

This does not solve selective-investigation bias. It prevents ambiguous operational states from being mislabeled as training truth.
