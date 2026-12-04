# Changelog

All notable changes to ClaimForge are documented here.

## Unreleased — Provider-level fraud benchmark

### Added

- `claimforge.provider_benchmark` and `scripts/run_provider_benchmark.py`: provider-level fraud ranking on a public Medicare-style claims dataset (5,410 providers, 558,211 claims), 70 label-free provider features, a stratified provider holdout, checksum-pinned inputs, and release gates;
- holdout result (v1.1): ROC-AUC 0.958 and 112 of 152 fraud-labelled providers in the top 10% (7.38×); within-band ROC-AUC 0.808 against 0.652 for ranking by total reimbursement;
- v1.1 removes patient sex and race from the provider features for policy reasons, decided before scoring; v1.0 results are kept in the version history;
- per-provider review reasons for the top-10% queue, and a queue comparison with ranking by reimbursement;
- `scripts/run_provider_feature_tests.py`: code mix, billing anomalies and network features tested on development providers; none cleared the pre-written bar;
- `scripts/render_label_blocks_chart.py` and `site/assets/label-blocks.svg`: the FraudOracle label-block heatmap, generated from locked evidence and shown in the README and validation page;
- `Provider Benchmark` workflow that re-runs the benchmark from a public mirror and compares it with `docs/evidence/provider_benchmark_results.json`;
- documentation in `docs/PROVIDER_BENCHMARK.md`, README, evidence matrix, one-pager, resume proof and public pages; wording gates for the new document.

## Unreleased — Calendar-field fix and gradient-boosting model

### Added

- `gradient_boosting_no_calendar` benchmark model: histogram gradient boosting with native categoricals and the six calendar-position fields removed; chosen on 1994–1995 chronological folds and scored on 1996 once;
- 1996 holdout result: ROC-AUC 0.783 and 57 fraud labels in 408 reviews (2.68× lift), against 0.757 and 45 (2.11×) for Extra Trees;
- label-coverage table by year and month, showing that fraud labels cluster in multi-month blocks that move between years;
- calendar attribution on the 1996 holdout, a paired bootstrap against Extra Trees, and a random-split methodology diagnostic;
- review-budget curve from 1% to 50% and a signal-ceiling diagnostic (same-year cross-validation, ranking inside the high-risk segment) showing that a 3× top-decile lift on 1996 is not supported by the fields;
- `label_coverage_by_period` and `paired_bootstrap_difference` helpers with tests;
- offline benchmark runs from a local `fraud_oracle.csv`, accepted only when its SHA-256 matches the pinned digest.

### Changed

- validation suite version advanced to 2.1; missing-data stress and subgroup diagnostics now also run for the gradient-boosting model;
- the motor and COIL balanced-logistic ROC-AUC and PR-AUC are locked to 1e-4 in CI because the liblinear solver varies in the sixth decimal across library builds and runner CPUs; found counts stay exact;
- Extra Trees and balanced-logistic results are unchanged and still reproduced.

## Unreleased — Evidence claims hardening

### Added

- machine-readable evidence-claims matrix and human-readable wording contract;
- CI guardrail that rejects unsupported public claims;
- explicit economic-assumption documentation separating sensitivity analysis from validated ROI;
- fraud holdout context against random ordering, balanced logistic, Extra Trees, and the theoretical upper bound;
- official COIL 2000 comparison at the original 800-customer capacity: ClaimForge 120, organizer linear benchmark 118, competition winner 121;
- accurately scoped `claimforge-controls` command and automated security-control report;
- evidence-scoped public demo, validation page, product video, case study, recruiter material, interview guide, demo script, commercial playbook, and security policy.

### Changed

- COIL 2000 is consistently described as a policy-ownership marketing task and cross-task insurance benchmark, not fraud validation;
- synthetic dollar outputs are consistently described as assumption-driven sensitivity analysis;
- the 1994–1996 age of FraudOracle is foregrounded as a limit on modern transfer;
- public “independent audit” wording is replaced with self-authored automated security controls executed separately from ordinary CI;
- evidence claims now use append-only constraints and integrity verification rather than absolute immutability language;
- model results are described as useful historical ranking evidence rather than state-of-the-art performance.

## 0.6.0 — Expanded external validation

### Added

- reusable capacity-curve, calibration, score-drift, subgroup, and seed-stability diagnostics;
- expanding-window historical motor-claims tests for 1994→1995 and 1994–1995→1996;
- 200-repeat bootstrap intervals, full 1%–30% review-capacity curves, Brier score, calibration error, and score PSI;
- five-seed Extra Trees stability evidence;
- simulated 5%, 10%, and 20% missing-data stress tests;
- descriptive subgroup diagnostics for sex, accident area, agent type, fault, and base policy;
- second public insurance task using the official UCI COIL 2000 train/test split;
- separate ranking and calibration reporting;
- locked validation evidence, public result page, recruiter scorecard, and method report;
- dedicated release-blocking validation workflow with preserved predictions and environment evidence.

### Representative evidence

- future-year motor ROC-AUC 0.739 and 0.757 across two chronological tests;
- five-seed motor AUC range 0.7548–0.7604 with standard deviation 0.0021;
- top-decile motor review lift 2.11× on the 1996 holdout;
- motor AUC 0.710 and top-decile lift 2.07× after 20% simulated missing cells;
- UCI COIL 2000 held-out ROC-AUC 0.718 and top-decile lift 2.86×.

### Changed

- package version advanced to 0.6.0;
- project positioning distinguishes synthetic operating proof, historical fraud ranking, and cross-task insurance evidence;
- governance treats ranking and probability calibration as separate objectives;
- subgroup diagnostics are distinguished from fairness or legal certification.

## 0.5.0 — Automated adversarial controls and mandatory remediation

> Earlier releases used “Independent Audit Agent” as the workflow and command name. Current documentation clarifies that the lane is self-authored automation, not third-party assurance.

### Added

- release-blocking security-control workflow separate from ordinary product CI;
- Bandit static scanning and pip-audit dependency scanning;
- machine- and human-readable control reports;
- adversarial controls for fail-closed authentication, actor spoofing, evidence overwrite, SQL injection, ambiguous labels, and workflow separation;
- legacy `claimforge-audit` command-line entry point;
- append-only database triggers for case evidence, audit events, and investigator notes;
- evidence integrity verification and conflicting-write errors;
- SHA-256 model-artifact sidecars verified before deserialization;
- explicit authentication and evidence readiness in health checks.

### Security remediation

- protected API endpoints fail closed when authentication is not configured;
- unauthenticated operation requires an explicit isolated-demo override;
- mutation actor identity comes from `X-Actor-ID` rather than request-body fields;
- operational schemas reject unknown fields;
- evidence writes cannot silently overwrite an existing snapshot;
- ambiguous closed cases do not enter the training-feedback export;
- only `recovered + suspected_fraud` and `cleared + legitimate` produce adjudicated labels;
- case-list SQL parameterization is exercised with live injection payloads;
- container deployment requires an explicit API key.

## 0.4.0 — Adjudication feedback loop

### Added

- scored-claim feature snapshots linked to persistent cases;
- SHA-256 payload fingerprints and model-version lineage;
- removal of hidden or pre-existing fraud labels from stored evidence;
- conservative adjudicated-label construction from cleared and recovered outcomes;
- feedback completeness, class balance, and model-version summaries;
- CSV feedback export through API and CLI;
- evidence provenance and feedback API endpoints;
- Streamlit adjudication feedback console;
- selective-label and label-maturity warnings;
- append-only evidence, conservative labeling, and feedback export tests.

## 0.3.0 — Investigation operations

### Added

- persistent SQLite investigation case store;
- scored-claim intake and idempotent bulk import;
- assignment, priority, due date, disposition, and status workflow;
- validated state transitions with reopen support;
- optimistic version locking;
- timestamped investigator notes;
- append-only before-and-after audit events;
- workload, overdue, ownership, expected-value, and recovered-value metrics;
- FastAPI and CLI case operations;
- Streamlit investigator console;
- shared persistent Docker volume;
- case lifecycle and API documentation.

## 0.2.0 — Production-oriented product package

### Added

- decision economics with lift, calibration, threshold, and capacity frontiers;
- strict out-of-time operational backtesting;
- rules-plus-ML comparison against ML-only, rules, random, and oracle strategies;
- temporal backtest report and interactive dashboard;
- data-quality and model-approval gates;
- schema fingerprint and model manifest;
- scoring and portfolio APIs;
- Docker, Compose, Render configuration, multi-version CI, coverage, and smoke tests;
- case study, commercial playbook, interview guide, demo script, deployment guide, and security policy.

## 0.1.0 — End-to-end foundation

### Added

- reproducible synthetic motor-claims generator;
- feature engineering and schema validation;
- gradient-boosted fraud model;
- cost-sensitive threshold selection;
- investigation queue optimization;
- segment, stress, and chain-ladder analytics;
- PSI monitoring;
- FastAPI, Streamlit, CLI, tests, Docker, Compose, configuration, and CI.
