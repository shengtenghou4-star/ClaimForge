# Changelog

All notable changes to ClaimForge are documented here.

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
