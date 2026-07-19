# Security Policy

## Supported versions

ClaimForge is a demonstration and pilot codebase. Security fixes are applied to the latest commit on the default branch.

## Reporting a vulnerability

Do not open a public issue for a vulnerability that could expose data, credentials, or deployment infrastructure. Contact the repository owner privately with:

- the affected component;
- reproduction steps;
- potential impact;
- suggested mitigation when available.

## Security model

The repository demonstrates security controls without claiming production certification.

Implemented controls include:

- typed request validation and forbidden unknown operational fields;
- financial-consistency checks;
- fail-closed API-key authentication;
- constant-time API-key and evidence-digest comparison;
- trusted `X-Actor-ID` mutation identity rather than JSON-supplied actors;
- request IDs and processing-time headers;
- bounded batch sizes;
- non-root container execution;
- append-only evidence, audit-event, and case-note database triggers;
- SHA-256 evidence verification and explicit conflicting-write rejection;
- conservative feedback-label admission policy;
- ordinary CI plus a separate blocking Independent Audit Agent;
- Bandit static security scanning and pip-audit dependency scanning;
- no external paid APIs or embedded credentials;
- explicit intended and prohibited model use.

## Authentication

Protected endpoints require `CLAIMFORGE_API_KEY`. When it is missing, the service fails closed and reports degraded readiness.

`CLAIMFORGE_ALLOW_UNAUTHENTICATED=true` is an explicit escape hatch for an isolated local demonstration only. Never enable it in a shared or internet-accessible environment.

Case mutation endpoints also require `X-Actor-ID`. This header is a demonstration trust boundary, not a substitute for enterprise identity. A real deployment must populate actor identity from an authenticated gateway or service mesh.

## Secrets

Never commit:

- API keys;
- database credentials;
- cloud credentials;
- customer claim files;
- model artifacts trained on confidential data;
- production logs containing claim payloads.

Use environment variables or a platform secret manager. Container startup requires an explicit API key unless isolated demo mode is deliberately enabled.

## Independent audit policy

`claimforge-audit` and `.github/workflows/independent-audit.yml` form a control lane separate from normal product tests.

Critical and high audit findings block release. They cannot be dismissed solely because the project uses synthetic data. See `docs/INDEPENDENT_AUDIT_AGENT.md`.

## Real-data deployment requirements

Before processing real claim information, add or verify:

1. TLS for all network traffic.
2. Strong identity and role-based authorization.
3. Network restrictions and rate limiting.
4. Encryption at rest.
5. Central secret management and rotation.
6. Structured audit logging with redaction and off-host retention.
7. Data retention and deletion controls approved by counsel.
8. Dependency, source, container, and infrastructure scanning.
9. Incident response ownership.
10. Privacy, legal, actuarial, claims, and model-risk approval.
11. A durable transactional database instead of portable SQLite.
12. Cryptographic audit anchoring outside the application database.

## Model safety

ClaimForge prioritizes qualified human review. It must not be used as the sole basis for automatic claim denial, cancellation, adverse pricing, or accusations of criminal conduct.

Synthetic demonstration data must never be mistaken for validated production performance. Operational feedback remains affected by selective investigation and label maturity even after ambiguous outcomes are excluded.
