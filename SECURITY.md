# Security Policy

## Supported versions

ClaimForge is currently a demonstration and pilot codebase. Security fixes are applied to the latest commit on the default branch.

## Reporting a vulnerability

Do not open a public issue for a vulnerability that could expose data, credentials, or deployment infrastructure. Contact the repository owner privately with:

- the affected component;
- reproduction steps;
- potential impact;
- suggested mitigation when available.

## Security model

The repository is designed to demonstrate secure defaults without claiming full production certification.

Implemented controls include:

- typed request validation;
- financial-consistency checks;
- optional API-key authentication;
- constant-time API-key comparison;
- request IDs and processing-time headers;
- bounded batch sizes;
- non-root container execution;
- no external paid APIs or embedded credentials;
- CI tests, linting, coverage, smoke tests, and container builds;
- explicit intended and prohibited model use.

## Secrets

Never commit:

- API keys;
- database credentials;
- cloud credentials;
- customer claim files;
- model artifacts trained on confidential data;
- production logs containing claim payloads.

Use environment variables or a platform secret manager. The example Render Blueprint marks the API key as a manually supplied secret.

## Real-data deployment requirements

Before processing real claim information, add or verify:

1. TLS for all network traffic.
2. Strong identity and role-based authorization.
3. Network restrictions and rate limiting.
4. Encryption at rest.
5. Central secret management and rotation.
6. Structured audit logging with redaction.
7. Data retention and deletion controls.
8. Dependency and container scanning.
9. Incident response ownership.
10. Privacy, legal, and model-risk approval.

## Model safety

ClaimForge is intended to prioritize qualified human review. It must not be used as the sole basis for automatic claim denial, cancellation, adverse pricing, or accusations of criminal conduct.

Synthetic demonstration data must never be mistaken for validated production performance.
