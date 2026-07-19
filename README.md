# ClaimForge 🛡️

[![CI](https://github.com/shengtenghou4-star/7/actions/workflows/ci.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/ci.yml)
[![Independent Audit](https://github.com/shengtenghou4-star/7/actions/workflows/independent-audit.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/independent-audit.yml)
[![External Benchmark](https://github.com/shengtenghou4-star/7/actions/workflows/external-benchmark.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/external-benchmark.yml)
[![Expanded Validation](https://github.com/shengtenghou4-star/7/actions/workflows/validation-suite.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/validation-suite.yml)
[![Live Demo](https://img.shields.io/badge/live-demo-59d9ff)](https://shengtenghou4-star.github.io/7/)
[![3-Minute Tour](https://img.shields.io/badge/watch-3--minute%20tour-59e3a7)](https://shengtenghou4-star.github.io/7/video.html)
[![Validation Evidence](https://img.shields.io/badge/external%20validation-2%20datasets-ffca69)](https://shengtenghou4-star.github.io/7/validation.html)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Version](https://img.shields.io/badge/version-0.6.0-orange)
![License](https://img.shields.io/badge/license-MIT-green)

**Audited insurance claims decision intelligence: fraud scoring, investigation economics, persistent case operations, evidence integrity, adjudication feedback, temporal validation, stress testing, reserving, API serving, and reproducible external evidence.**

ClaimForge answers three operating questions:

> Which claims should a constrained investigation team review first?

> How much financial value should that prioritization create?

> Once selected, how do we assign, investigate, audit, adjudicate, and safely reuse the evidence?

The repository runs without private data, paid APIs, or hidden services. Seeded synthetic claims prove the complete operating architecture and economics. Separately published public insurance data tests ranking generalization and robustness. Neither source proves current production performance at a real carrier.

**[Open the interactive demo →](https://shengtenghou4-star.github.io/7/)** · **[Watch the three-minute tour →](https://shengtenghou4-star.github.io/7/video.html)** · **[Inspect expanded validation →](https://shengtenghou4-star.github.io/7/validation.html)**

## Evidence at a glance

### Synthetic end-to-end operating proof

A reproducible 12,000-claim run with seed `42` produced:

| Evidence | Result |
|---|---:|
| Strict out-of-time ROC-AUC | 0.762 |
| Hybrid realized value at 200 reviews | $503,131 |
| Incremental value versus rules | +$29,341 |
| Incremental value versus random selection | +$467,693 |
| Fraud amount captured at 200 reviews | 67.9% |
| Chain-ladder indicated reserve | $2.10M |

These dollar results are generated demonstration economics. Re-estimate them on approved carrier data before making an operating decision.

### Historical motor-claims fraud validation

The separately published FraudOracle / `carclaims` dataset contains 15,420 historical motor claims and 923 fraud labels. `PolicyNumber` is removed and `Year` is used only to create chronological holdouts.

| Train | Future test | ROC-AUC | 95% CI | Top-10% capture | Lift vs random |
|---|---:|---:|---:|---:|---:|
| 1994 | 1995 | 0.739 | 0.715–0.761 | 22.6% | 2.26× |
| 1994–1995 | 1996 | 0.757 | 0.729–0.784 | 21.1% | 2.11× |

Five fixed Extra Trees seeds produced AUC **0.7548–0.7604**, with standard deviation **0.0021**. After randomly masking 20% of holdout feature cells, AUC remained **0.710** and top-decile lift remained **2.07×**.

### Second insurance-domain validation

The official UCI COIL 2000 split contains 5,822 training rows and 4,000 held-out test rows. Its target is caravan-policy ownership—not fraud—so it tests transfer of imbalanced ranking and fixed-capacity decisioning to a second real insurance problem.

| Model role | Model | ROC-AUC | 95% CI | Top-10% capture | Lift vs random |
|---|---|---:|---:|---:|---:|
| Ranking champion | Balanced Logistic | 0.718 | 0.688–0.752 | 28.6% | 2.86× |
| Calibration champion | Extra Trees | 0.700 | 0.667–0.733 | 25.6% | 2.56× |

The ranking and calibration champions differ. ClaimForge therefore reports ROC-AUC, PR-AUC, Brier score, calibration error, score drift, and capacity lift rather than selecting a model from one headline metric.

See the [expanded validation report](docs/VALIDATION_SUITE.md), [locked evidence](docs/evidence/validation_suite_summary.json), and [public evidence page](https://shengtenghou4-star.github.io/7/validation.html).

## Complete operating loop

```mermaid
flowchart LR
    A[Claims intake] --> B[Data quality gate]
    B --> C[Feature engineering]
    C --> D[Rules baseline]
    C --> E[ML challenger]
    D --> F[Hybrid champion]
    E --> F
    F --> G[Expected-value queue]
    G --> H[Persistent case store]
    H --> I[Assignment and investigation]
    I --> J[Disposition and recovery]
    J --> K[Append-only evidence and audit]
    K --> L[Conservative feedback export]
    F --> M[Temporal and external validation]
    F --> N[Segment risk, stress, and reserves]
    M --> O[Governance evidence]
    N --> O
```

A classifier is only one component. ClaimForge includes:

- **Data contracts** — required fields, duplicate checks, finite values, financial consistency, and schema fingerprints.
- **Modeling** — class-balanced gradient boosting, transparent baselines, cost-sensitive thresholding, probability metrics, and production refit.
- **Decision economics** — rank claims by expected recovery less review cost under a hard investigation capacity.
- **Temporal validation** — compare rules, ML, hybrid, random, and oracle strategies on later claims.
- **External validation** — two future-year fraud tests, bootstrap uncertainty, calibration, score drift, seed stability, missing-data stress, subgroup diagnostics, and a second insurance domain.
- **Case operations** — ownership, priority, due dates, notes, valid transitions, optimistic locking, and workload metrics.
- **Evidence governance** — append-only evidence, audit events, and notes with SHA-256 integrity verification.
- **Feedback governance** — only `recovered + suspected_fraud` and `cleared + legitimate` outcomes become model labels.
- **Portfolio analytics** — segment loss ratios, fraud leakage, severity and frequency shocks, and chain-ladder reserves.
- **Delivery** — Streamlit, FastAPI, CLI tools, HTML reports, Docker, CI, public demo, reproducible video, and commercial documentation.

## Five-minute proof

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,dashboard,audit]"
claimforge demo --rows 12000
claimforge-audit --output-dir artifacts/independent_audit
python scripts/run_validation_suite.py --output-dir artifacts/validation_suite
```

Open:

- `artifacts/executive_report.html`
- `artifacts/backtest_report.html`
- `artifacts/model_manifest.json`
- `artifacts/independent_audit/audit_report.md`
- `artifacts/validation_suite/validation_report.md`

Launch the product in explicit isolated-demo mode:

```bash
export CLAIMFORGE_ALLOW_UNAUTHENTICATED=true
streamlit run app/dashboard.py
uvicorn claimforge.service:app --reload
```

For a shared deployment, configure `CLAIMFORGE_API_KEY`. Protected endpoints fail closed when neither a key nor the explicit isolated-demo override exists.

## Product surfaces

The Streamlit application includes:

1. Portfolio Command Center
2. Investigation Queue
3. Segment Risk
4. Stress Lab
5. Reserve Lab
6. Claim Scorer
7. Model Governance
8. Executive Business Case
9. Model Diagnostics
10. Operational Backtest
11. Investigation Case Operations
12. Adjudication Feedback

## API

```bash
export CLAIMFORGE_API_KEY="replace-with-a-random-secret"
uvicorn claimforge.service:app --reload
```

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Model, authentication, case-store, and evidence readiness |
| GET | `/model-card` | Governance metadata and validation evidence |
| POST | `/score` | Explainable single-claim scoring |
| POST | `/score/batch` | Batch scoring up to 5,000 claims |
| POST | `/portfolio/analyze` | Investigation economics, segments, and stress analysis |
| POST | `/cases/from-score` | Score a claim, create a case, and freeze its evidence |
| POST | `/cases/import` | Idempotent case and optional evidence import |
| GET | `/cases` | Filtered prioritized work queue |
| PATCH | `/cases/{id}` | Version-guarded workflow transition |
| POST | `/cases/{id}/notes` | Append an investigation note |
| GET | `/cases/{id}/audit` | Before/after audit history |
| GET | `/cases/{id}/evidence` | Integrity-verified evidence snapshot |
| GET | `/cases/feedback/export` | Conservative adjudicated feedback CSV |

Protected calls require `X-API-Key`. Mutations additionally require trusted `X-Actor-ID` identity supplied by an authenticated gateway in a real deployment.

## Independent Audit Agent

Ordinary CI asks whether the implementation behaves as intended. The separate audit lane asks whether those intentions are secure, internally consistent, and honestly represented.

Release-blocking controls cover:

| Control | Requirement |
|---|---|
| AUTH-001 | Protected APIs fail closed without configured authentication. |
| AUTH-002 | Mutation identity cannot come from spoofable JSON fields. |
| EVID-001 | Evidence rejects overwrite attempts and database tampering. |
| LABEL-001 | Ambiguous operational outcomes cannot become model labels. |
| SQL-001 | Case filters resist injection payloads and bind all values. |
| CI-001 | Audit checks run independently from ordinary product tests. |

The workflow runs Bandit, pip-audit, live attack simulations, and exports machine- and human-readable evidence. Critical or high findings block release.

## Engineering gates

```bash
ruff check .
pytest --cov=claimforge --cov-report=term-missing
claimforge demo --rows 2500
python scripts/smoke_test.py
claimforge-audit --output-dir artifacts/independent_audit
python scripts/render_demo_video.py --output-dir site/media
python scripts/run_external_benchmark.py --output-dir artifacts/external_benchmark
python scripts/run_validation_suite.py --output-dir artifacts/validation_suite
```

GitHub Actions independently verifies Python 3.11/3.12, tests and coverage, product smoke, non-root Docker, static and dependency security, adversarial controls, public demo integrity, video codecs and duration, public-data provenance, locked validation metrics, robustness gates, and honesty boundaries.

## Review paths

**Hiring manager:** [Interactive Demo](https://shengtenghou4-star.github.io/7/) · [Three-Minute Tour](https://shengtenghou4-star.github.io/7/video.html) · [Expanded Validation](https://shengtenghou4-star.github.io/7/validation.html) · [Recruiter One-Pager](docs/RECRUITER_ONE_PAGER.md) · [Technical Case Study](docs/CASE_STUDY.md) · [Interview Guide](docs/INTERVIEW_GUIDE.md)

**Pilot buyer:** [Commercial Playbook](docs/COMMERCIAL_PLAYBOOK.md) · executive report · temporal backtest · case operations console

**Engineer or model reviewer:** `modeling.py` · `backtesting.py` · `validation.py` · `casework.py` · `case_evidence.py` · `audit_agent.py` · `service.py`

## Honest limitations

- Synthetic outcomes demonstrate architecture and economics, not carrier fraud performance.
- Historical public fraud data does not prove transfer to a modern carrier, product, jurisdiction, or investigation policy.
- COIL 2000 validates a second insurance ranking problem, not a second fraud dataset.
- Subgroup tables expose differences but do not establish fairness or legal compliance.
- Simulated missingness cannot reproduce every operational data failure.
- Real labels are delayed, selectively investigated, and influenced by the existing referral policy.
- Public datasets contain no reliable recovery economics, so they support no dollar-savings claim.
- SHA-256 detects artifact changes but does not replace signed provenance and controlled storage.
- SQLite and API-key/header identity are portable demonstration controls, not enterprise infrastructure or IAM.
- Production use requires privacy, security, legal, actuarial, claims, fairness, and model-risk review.
- ClaimForge prioritizes qualified human review. Automatic denial, cancellation, adverse pricing, or criminal accusation is outside its intended use.

## License

MIT
