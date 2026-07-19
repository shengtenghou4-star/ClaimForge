# Changelog

All notable changes to ClaimForge are documented here.

## 0.6.0 — Expanded external validation

### Added

- reusable capacity-curve, calibration, score-drift, subgroup, and seed-stability diagnostics;
- expanding-window historical motor-claims tests for 1994→1995 and 1994–1995→1996;
- 200-repeat bootstrap intervals, full 1%–30% review-capacity curves, Brier score, calibration error, and score PSI;
- five-seed Extra Trees stability evidence;
- simulated 5%, 10%, and 20% missing-data stress tests;
- descriptive subgroup diagnostics for sex, accident area, agent type, fault, and base policy;
- second external insurance-domain benchmark using the official UCI COIL 2000 train/test split;
- separate ranking and calibration champion reporting;
- locked compact validation evidence, public result page, recruiter scorecard, and detailed method report;
- dedicated release-blocking `Expanded Validation Suite` workflow with preserved predictions and environment evidence.

### Representative evidence

- future-year motor ROC-AUC 0.739 and 0.757 across two chronological tests;
- five-seed motor AUC range 0.7548–0.7604 with standard deviation 0.0021;
- top-decile motor review lift 2.11× on the 1996 holdout;
- motor AUC 0.710 and top-decile lift 2.07× after 20% simulated missing cells;
- UCI COIL 2000 held-out ROC-AUC 0.718 and top-decile lift 2.86×.

### Changed

- package version advanced to 0.6.0;
- project positioning now distinguishes synthetic economic proof, historical fraud validation, and cross-domain insurance ranking evidence;
- model governance now treats ranking and probability calibration as separate champion objectives;
- public claims explicitly distinguish diagnostic subgroup evidence from fairness or legal certification.

## 0.5.0 — Independent audit and mandatory remediation

### Added

- separate `claimforge-independent-audit-agent` release-blocking control lane;
- dedicated GitHub Actions workflow independent from ordinary product CI;
- Bandit static application security scanning;
- pip-audit dependency vulnerability scanning;
- machine- and human-readable independent audit reports;
- adversarial controls for fail-closed authentication, actor spoofing, evidence overwrite, SQL injection, ambiguous labels, and audit-workflow independence;
- `claimforge-audit` command-line entry point;
- append-only database triggers for case evidence, audit events, and investigator notes;
- evidence integrity verification and conflicting-write errors;
- SHA-256 model-artifact sidecars verified before joblib deserialization;
- explicit authentication and evidence readiness in health checks;
- audit authority, escalation, and remediation documentation.

### Security remediation

- protected API endpoints now fail closed when authentication is not configured;
- unauthenticated operation requires an explicit isolated-demo override;
- mutation actor identity now comes from `X-Actor-ID` rather than spoofable request-body fields;
- operational schemas reject unknown fields;
- evidence writes can no longer silently overwrite an existing snapshot;
- ambiguous closed cases no longer enter the training-feedback export;
- only `recovered + suspected_fraud` and `cleared + legitimate` produce adjudicated labels;
- case-list SQL parameterization is exercised with live injection payloads;
- container deployment requires an explicit API key.

### Changed

- API and package version advanced to 0.5.0;
- README was rebuilt around audited operating evidence and honest security boundaries;
- CI now preserves Ruff auto-fix patches, test diagnostics, model checksums, case state, and pilot artifacts;
- security claims now distinguish portable demonstration controls from enterprise IAM, signed provenance, and durable infrastructure.

## 0.4.0 — Adjudication feedback loop

### Added

- immutable scored-claim feature snapshots linked to persistent cases;
- SHA-256 payload fingerprints and model-version lineage;
- automatic removal of hidden or pre-existing fraud labels from stored evidence;
- conservative adjudicated-label construction from cleared and recovered outcomes;
- feedback completeness, class balance, and model-version summaries;
- CSV feedback export through API and CLI;
- evidence provenance and feedback API endpoints;
- Streamlit adjudication feedback console with observed diagnostics;
- explicit selective-label and label-maturity warnings;
- immutable evidence, conservative labeling, and feedback export tests.

### Changed

- health checks now validate model, case, and evidence stores;
- case intake now preserves the exact feature payload used at scoring time;
- the case CLI now captures evidence during queue import;
- packaged the project as beta version 0.4.0.

## 0.3.0 — Investigation operations

### Added

- persistent SQLite investigation case store;
- scored-claim intake and idempotent bulk import;
- assignment, priority, due date, disposition, and status workflow;
- validated state transitions with reopen support;
- optimistic version locking to prevent silent concurrent overwrites;
- timestamped investigator notes;
- immutable before-and-after audit events;
- workload, overdue, ownership, expected-value, and recovered-value metrics;
- FastAPI case intake, listing, transition, note, audit, and metrics endpoints;
- dedicated `claimforge-cases` command-line interface;
- Streamlit investigator case-operations console;
- shared persistent Docker volume for model artifacts and case state;
- case operations architecture and API documentation;
- case lifecycle, persistence, concurrency, idempotency, and API tests.

### Changed

- expanded health checks to cover both model and case-store readiness;
- expanded the product architecture from decision ranking into human investigation execution;
- packaged the project as beta version 0.3.0.

## 0.2.0 — Pilot-ready product package

### Added

- decision economics module with lift, calibration, threshold, and capacity frontiers;
- realized and expected net-value diagnostics;
- strict out-of-time operational backtesting;
- rules-plus-ML champion benchmarked against ML-only, rules, random, and oracle strategies;
- portable temporal backtest report and interactive dashboard;
- event dates in generated claims for calendar-safe validation;
- model approval and data-quality gates;
- schema fingerprint and model manifest;
- human-readable individual claim explanations;
- self-contained executive HTML report;
- portfolio analysis API endpoint;
- optional API-key authentication;
- request IDs and processing-time headers;
- executive business-case Streamlit page;
- lift, calibration, threshold, and backtest diagnostics pages;
- end-to-end product smoke test;
- CI-generated pilot delivery artifacts;
- non-root self-contained Docker image;
- two-service Docker Compose stack;
- Render deployment Blueprint;
- technical case study, commercial playbook, interview guide, demo script, deployment guide, security policy, and contributing guide.

### Changed

- refit the production model on all available training rows after threshold validation;
- expanded scoring responses with expected value and reason codes;
- upgraded the demo command to export a pilot-ready delivery and validation package;
- upgraded CI to test Python 3.11 and 3.12, run commercial smoke gates, and build the container;
- packaged the project as beta version 0.2.0.

## 0.1.0 — End-to-end foundation

### Added

- reproducible synthetic motor-claims generator;
- feature engineering and schema validation;
- gradient-boosted fraud model;
- cost-sensitive threshold selection;
- investigation queue optimization;
- portfolio segment and stress analytics;
- chain-ladder reserving;
- PSI monitoring;
- FastAPI service;
- Streamlit command center;
- CLI, tests, Docker, Compose, configuration, and CI.
