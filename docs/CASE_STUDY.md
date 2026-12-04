# ClaimForge Case Study

## Executive summary

ClaimForge is a production-oriented insurance claims decision prototype. It connects data quality, fraud ranking, transparent rules, capacity-constrained investigation, persistent case operations, append-only evidence controls, conservative feedback, portfolio analytics, API/UI delivery, and reproducible public evidence.

The project is organized around one operating question:

> Given limited investigator capacity, which claims should receive qualified human review first, and what assumptions drive that recommendation?

The answer is not a single model score. It is a traceable decision workflow with explicit evidence boundaries.

## Business problem

Claims teams face linked constraints:

1. Fraud is rare, so raw accuracy is misleading.
2. Manual review capacity is limited.
3. Claim severity and investigation cost vary.
4. Labels are delayed and selectively observed.
5. Model outputs must become assignable, reviewable cases rather than isolated predictions.
6. Security, evidence integrity, and public performance claims require governance.

## Operating workflow

```mermaid
flowchart LR
    A[Claims intake] --> B[Data quality gate]
    B --> C[Features and rules]
    C --> D[ML challenger]
    C --> E[Hybrid policy]
    D --> E
    E --> F[Assumption-driven value queue]
    F --> G[Persistent case]
    G --> H[Assignment and investigation]
    H --> I[Disposition and recovery]
    I --> J[Append-only controls and audit events]
    J --> K[Conservative feedback]
    E --> L[Temporal and public evidence]
    E --> M[Segments, stress, reserves]
```

## Data layers

### Synthetic operating portfolio

The repository includes a seeded generator with policy, vehicle, claim, financial, reporting, and corroboration variables plus nonlinear fraud signal. It supports end-to-end engineering without distributing customer data.

Synthetic data establishes that the workflow runs. It does not establish current carrier fraud performance, recoveries, savings, or reserve adequacy.

### Historical public fraud data

FraudOracle / `carclaims` contains 15,420 motor claims and 923 fraud labels from **1994–1996**. `PolicyNumber` is removed; `Year` creates chronological holdouts and is excluded from model features.

| Train | Future test | Model | ROC-AUC | Top-10% lift |
|---|---:|---|---:|---:|
| 1994 | 1995 | Extra Trees | 0.739 | 2.26× |
| 1994–1995 | 1996 | Extra Trees | 0.757 | 2.11× |
| 1994–1995 | 1996 | Gradient boosting, no calendar fields | 0.783 | 2.68× |

On the final holdout, random ordering would find about 21 fraud labels among 408 reviews, balanced logistic found 30, Extra Trees found 45, and gradient boosting without calendar fields found 57. The last model exists because fraud labels in this file arrive in month blocks that move between years: accident and claim month describe when labels were recorded, so they were removed. This is useful historical ranking evidence—not modern-carrier validation or a state-of-the-art claim.

### Provider-level fraud ranking

A public Medicare-style dataset links 558,211 claims to 5,410 providers, 506 of them labelled fraud. On 1,623 unseen providers, gradient boosting on 70 label-free provider features (no patient sex or race) reached ROC-AUC 0.958 and found 112 of 152 fraud-labelled providers in a 162-provider queue. Ranking by total reimbursement alone reaches 0.944, so the case for the model rests on the comparison inside billing-size bands: ROC-AUC 0.808 against 0.652. The holdout is unseen providers from the same year, not a future period, and the label process is not documented. See [Provider Benchmark](PROVIDER_BENCHMARK.md).

### Cross-task insurance benchmark

UCI COIL 2000 predicts caravan-policy ownership, not fraud. On the original official scoring capacity of 800 customers, ClaimForge balanced logistic found **120 of 238** policy owners. The organizer's linear benchmark found 118 and the competition winner found 121.

This result establishes portability of the ranking and capacity-evaluation pipeline to a second insurance task. It does not validate fraud detection on a second dataset.

## Modeling and evaluation

The repository uses transparent and nonlinear models rather than treating one algorithm as the product:

- rules and random ordering as operating baselines;
- balanced logistic as a transparent statistical baseline;
- tree ensembles for nonlinear ranking;
- histogram gradient boosting in the synthetic product workflow;
- ROC-AUC and PR-AUC for ranking;
- Brier score and calibration error for probability quality;
- fixed-capacity capture and lift for investigation relevance;
- bootstrap intervals, chronological tests, seed stability, drift, and simulated missingness diagnostics.

The public results are descriptive benchmark evidence. Comparing fixed candidates on a public test set does not create a new untouched confirmation set.

## Assumption-driven investigation economics

ClaimForge computes:

```text
expected recovery = claim amount × estimated fraud probability × assumed recovery rate
expected net value = expected recovery − assumed review cost
```

The default demonstration uses a $85 review cost and 55% recovery rate. Claim amounts and outcomes in the operating demonstration are generated. Capacity, cost, recovery rate, and stress shocks are editable assumptions.

Consequently, the dollar outputs are **sensitivity analysis**, not validated ROI or savings. A real business case requires carrier payments, investigation costs, recoveries, timing, mature outcomes, and a governed shadow-test design. See `docs/ECONOMIC_ASSUMPTIONS.md`.

## Case operations and feedback

Selected claims can become persistent cases with:

- assignment, priority, due date, and status;
- guarded state transitions and optimistic locking;
- timestamped investigator notes;
- evidence snapshots linked to model version;
- before/after audit events;
- disposition, recovery, workload, and overdue metrics;
- conservative feedback export.

Only `recovered + suspected_fraud` and `cleared + legitimate` outcomes become labels. This prevents ambiguous closure from being treated as truth, but it does not solve selective-investigation bias.

## Evidence integrity and automated controls

The demonstrated architecture includes:

- append-only SQLite triggers for evidence, notes, and audit events;
- conflicting-write rejection;
- canonical payloads and SHA-256 verification;
- checksum-gated model loading;
- fail-closed API-key authentication;
- actor fields excluded from mutable request bodies;
- parameterized case filters;
- Bandit, pip-audit, and adversarial runtime tests;
- a public wording gate backed by a machine-readable evidence matrix.

The security-control lane is self-authored automation executed separately from ordinary CI. It is not a third-party audit, penetration test, or enterprise certification. Append-only constraints and hashes are not signed provenance or protection from every privileged infrastructure threat.

## Product surfaces

- **Streamlit:** command center, queue, segment analysis, stress lab, reserve lab, scoring, governance, backtesting, case operations, and feedback.
- **FastAPI:** health, model card, single/batch scoring, portfolio analysis, case intake, transitions, notes, evidence, audit history, and feedback export.
- **CLI:** data generation, quality gates, training, backtesting, case operations, and automated control execution.
- **Delivery:** Docker, Docker Compose, multi-version CI, public demo, code-generated video, reports, evidence artifacts, and deployment configuration.

## What the project establishes

- complete end-to-end system design rather than a notebook-only classifier;
- strong insurance workflow and governance understanding;
- reproducible historical chronological fraud-ranking signal;
- model and operating baseline comparisons;
- robust engineering and delivery discipline;
- directly comparable cross-task COIL performance;
- explicit separation of ranking, calibration, economics, security, and evidence claims.

## What remains unproven

- current performance on a modern insurer portfolio;
- transfer across insurers, products, jurisdictions, and referral policies;
- unbiased labels and legally sufficient subgroup treatment;
- real investigation savings, recoveries, or reserve adequacy;
- enterprise identity, privacy, persistence, security, and signed provenance;
- incremental value in a governed shadow or live pilot.

## Next decisive milestone

The next meaningful step is not another feature. It is a de-identified modern claims sample and a governed shadow pilot that compares existing rules, transparent baselines, and ClaimForge under fixed capacity while measuring actual costs, recoveries, delayed outcomes, segment behavior, and workflow effects.
