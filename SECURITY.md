# Security Policy

## Supported versions

ClaimForge is a demonstration and production-oriented prototype. Security fixes are applied to the latest commit on the default branch.

## Reporting a vulnerability

Do not open a public issue for a vulnerability that could expose data, credentials, or deployment infrastructure. Contact the repository owner privately with:

- the affected component;
- reproduction steps;
- potential impact;
- suggested mitigation when available.

## Security model

The repository implements portable security and integrity controls without claiming production certification or third-party assurance.

Implemented controls include:

- typed request validation and forbidden unknown operational fields;
- financial-consistency checks;
- fail-closed API-key authentication;
- constant-time API-key and evidence-digest comparison;
- `X-Actor-ID` mutation identity outside mutable JSON bodies;
- request IDs and processing-time headers;
- bounded batch sizes;
- non-root container execution;
- append-only evidence, audit-event, and case-note database triggers;
- SHA-256 evidence verification and conflicting-write rejection;
- checksum-gated model loading;
- conservative feedback-label admission policy;
- ordinary CI plus a separate automated security-control workflow;
- Bandit static scanning and pip-audit dependency scanning;
- adversarial checks for authentication, evidence, labels, and SQL filters;
- a public evidence-claim wording gate;
- no external paid APIs or embedded credentials;
- explicit intended and prohibited model use.

These controls cover the demonstrated architecture and tested paths. They do not establish enterprise security, a completed penetration test, signed provenance, or resistance to every privileged infrastructure threat.

## Authentication

Protected endpoints require `CLAIMFORGE_API_KEY`. When it is missing, the service fails closed and reports degraded readiness.

`CLAIMFORGE_ALLOW_UNAUTHENTICATED=true` is an explicit escape hatch for an isolated local demonstration only. Never enable it in a shared or internet-accessible environment.

Case mutation endpoints also require `X-Actor-ID`. This header is a portable trust boundary, not a substitute for enterprise identity. A real deployment must populate actor identity from an authenticated gateway or service mesh.

## Secrets

Never commit:

- API keys;
- database credentials;
- cloud credentials;
- customer claim files;
- model artifacts trained on confidential data;
- production logs containing claim payloads.

Use environment variables or a platform secret manager. Container startup requires an explicit API key unless isolated demo mode is deliberately enabled.

## Automated security-control policy

`claimforge-controls` and `.github/workflows/independent-audit.yml` form a release-blocking lane separate from ordinary product tests. The workflow filename is retained for backward compatibility; its current display name is `Automated Security Control Lane`.

Critical and high control failures block release. The lane runs self-authored automated checks and produces machine- and human-readable evidence. It is **not a third-party audit**, penetration test, independent assurance opinion, SOC report, or security certification. See `docs/INDEPENDENT_AUDIT_AGENT.md`.

The legacy `claimforge-audit` command remains available for compatibility and should not be interpreted as external assurance.

## Evidence integrity boundary

Evidence uses:

- append-only SQLite triggers blocking update and deletion;
- canonical payload serialization;
- SHA-256 digest verification;
- conflicting-write errors;
- integrity checks before retrieval and feedback export.

Model artifacts use checksum sidecars verified before deserialization.

These controls detect or block covered modifications inside the demonstrated system. They do not provide cryptographic signatures, off-host anchoring, durable multi-node consensus, or protection from every fully privileged administrator.

## Real-data deployment requirements

Before processing real claim information, add or verify:

1. TLS for all network traffic.
2. Strong identity and role-based authorization.
3. Network restrictions, abuse controls, and rate limiting.
4. Encryption at rest.
5. Central secret management and rotation.
6. Structured audit logging with redaction and off-host retention.
7. Data retention and deletion controls approved by counsel.
8. Dependency, source, container, and infrastructure scanning.
9. Independent penetration testing appropriate to the deployment risk.
10. Incident response ownership and recovery procedures.
11. Privacy, legal, actuarial, claims, fairness, and model-risk approval.
12. A durable transactional database instead of portable SQLite.
13. Signed artifacts or cryptographic audit anchoring outside the application database.
14. Modern carrier-data validation and monitoring thresholds.

## Model safety

ClaimForge prioritizes qualified human review. It must not be used as the sole basis for automatic claim denial, cancellation, adverse pricing, or accusations of criminal conduct.

Synthetic demonstration data must not be mistaken for validated economics or production performance. Historical 1994–1996 fraud results must not be represented as current carrier validation. Operational feedback remains affected by selective investigation and label maturity even after ambiguous outcomes are excluded.
