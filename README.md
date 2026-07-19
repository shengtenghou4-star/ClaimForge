# ClaimForge 🛡️

[![CI](https://github.com/shengtenghou4-star/7/actions/workflows/ci.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![Docker](https://img.shields.io/badge/deploy-Docker-2496ED)
![Version](https://img.shields.io/badge/version-0.3.0-orange)
![License](https://img.shields.io/badge/license-MIT-green)

**Insurance claims decision intelligence with fraud scoring, investigation economics, persistent case operations, out-of-time validation, reserving, stress testing, governance, API serving, and executive reporting.**

ClaimForge answers two operating questions:

> With limited investigators, which claims should be reviewed first, and how much value should that decision create?

> Once a claim is selected, how do we assign it, investigate it, preserve evidence, and prove who changed what?

The project converts motor-claim records into explainable risk scores, a capacity-constrained queue, a transactional investigation workflow, segment loss diagnostics, stress scenarios, reserves, governed model artifacts, and client-ready reports.

The repository runs without private data, paid APIs, or hidden services. Seeded synthetic data proves the system design; it does **not** claim production fraud performance.

## Five-minute proof

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,dashboard]"
claimforge demo --rows 12000
```

Open:

- `artifacts/executive_report.html`
- `artifacts/backtest_report.html`
- `artifacts/model_manifest.json`

Launch the product:

```bash
streamlit run app/dashboard.py
uvicorn claimforge.service:app --reload
```

- Dashboard: `http://localhost:8501`
- Interactive API: `http://localhost:8000/docs`

## Representative seeded result

A reproducible 12,000-claim run with seed `42` produced:

| Evidence | Result |
|---|---:|
| Random validation ROC-AUC | 0.741 |
| Strict out-of-time ROC-AUC | 0.762 |
| Hybrid realized value at 200 reviews | $503,131 |
| Incremental value versus rules | +$29,341 |
| Incremental value versus random selection | +$467,693 |
| Fraud amount captured at 200 reviews | 67.9% |
| Full-portfolio expected queue net value | $4.25M |
| Chain-ladder indicated reserve | $2.10M |

These are synthetic demonstration results. Re-estimate every metric on approved carrier data before making an operating decision.

## What makes this more than a model demo

A classifier is one component. ClaimForge contains the full decision and investigation loop:

- **Data contract** — required fields, financial consistency, duplicate checks, finite values, and schema fingerprint.
- **Feature engineering** — severity ratios, reporting delay, policy tenure, repair gaps, corroboration, prior history, and nonlinear interactions.
- **Modeling** — class-balanced gradient boosting, cost-sensitive threshold selection, probability metrics, and permutation importance.
- **Production refit** — validate first, preserve the selected threshold, then refit the production pipeline on all eligible training rows.
- **Hybrid champion** — retain a transparent rules policy and add a measured ML component.
- **Out-of-time backtest** — train on earlier claims and compare later-period realized value against ML-only, rules, random, and oracle strategies.
- **Investigation economics** — rank by expected recovery less manual-review cost under a hard capacity limit.
- **Persistent case operations** — intake, ownership, priority, due dates, notes, valid transitions, optimistic locking, and audit history.
- **Portfolio analytics** — segment loss ratios, modeled fraud leakage, severity inflation, frequency shock, and combined downside.
- **Actuarial analytics** — cumulative paid triangles and chain-ladder reserve estimation.
- **Governance** — model approval gate, data-quality gate, intended use, prohibited use, lineage, and version metadata.
- **Serving** — typed scoring, portfolio, and case-management APIs with optional API-key protection.
- **Delivery** — command center, case console, product site, executive report, temporal backtest report, case study, and commercial playbook.

## System architecture

```mermaid
flowchart LR
    A[Claims Intake] --> B[Data Quality Gate]
    B --> C[Feature Engineering]
    C --> D[Rules Baseline]
    C --> E[ML Challenger]
    D --> F[Rules plus ML Champion]
    E --> F
    F --> G[Expected Value Queue]
    G --> H[Persistent Case Store]
    H --> I[Assignment and Investigation]
    I --> J[Disposition and Recovery]
    J --> K[Audit and Feedback]
    F --> L[Out-of-Time Backtest]
    F --> M[Segment Risk and Stress]
    M --> N[Executive Reports]
    L --> N
    F --> O[FastAPI and Streamlit]
    F --> P[Model Manifest and Monitoring]
```

## Product surfaces

The Streamlit application includes:

1. **Portfolio Command Center** — volume, exposure, metrics, and the daily action queue.
2. **Investigation Queue** — review cost, recovery rate, capacity, reason codes, and expected value.
3. **Segment Risk** — regional, channel, vehicle, and coverage performance.
4. **Stress Lab** — severity, frequency, fraud leakage, and combined downside.
5. **Reserve Lab** — paid-loss triangles, projected ultimate, and indicated reserve.
6. **Claim Scorer** — interactive individual claim triage.
7. **Model Governance** — version, threshold, metrics, importance, and downloadable evidence.
8. **Executive Business Case** — staffing frontier and report download.
9. **Model Diagnostics** — lift, cumulative gains, calibration, and threshold economics.
10. **Operational Backtest** — strict later-period comparison of the champion and baselines.
11. **Investigation Case Operations** — persistent assignment, workflow transitions, notes, and audit history.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Model and case-store readiness |
| GET | `/version` | Service version |
| GET | `/model-card` | Governance metadata and validation evidence |
| POST | `/score` | Explainable single-claim scoring |
| POST | `/score/batch` | Batch scoring up to 5,000 claims |
| POST | `/portfolio/analyze` | Investigation economics, segments, and stress analysis |
| POST | `/cases/from-score` | Score a claim and create a persistent case |
| POST | `/cases/import` | Bulk-import scored cases idempotently |
| GET | `/cases` | Filtered prioritized work queue |
| GET | `/cases/metrics` | Workload, value, ownership, and overdue metrics |
| GET | `/cases/{id}` | Case detail and notes |
| PATCH | `/cases/{id}` | Version-guarded workflow transition |
| POST | `/cases/{id}/notes` | Add human investigation evidence |
| GET | `/cases/{id}/audit` | Immutable before/after audit history |

Set `CLAIMFORGE_API_KEY` to protect decision endpoints with `X-API-Key`. Responses also carry request IDs and processing-time headers.

Score and create a case:

```bash
curl -X POST http://localhost:8000/cases/from-score \
  -H "Content-Type: application/json" \
  --data @examples/case_from_score.json
```

Advance it with optimistic locking:

```bash
curl -X PATCH http://localhost:8000/cases/CASE_ID \
  -H "Content-Type: application/json" \
  --data @examples/case_transition.json
```

See [Investigation Case Operations](docs/CASE_OPERATIONS.md).

## Command line

```bash
# Generate a dated synthetic portfolio
claimforge generate --rows 20000 --output data/generated/claims.csv

# Train, validate, refit, and persist the model
claimforge train --data data/generated/claims.csv --output artifacts/model.joblib

# Run a strict out-of-time strategy comparison
claimforge backtest --data data/generated/claims.csv --capacity 200

# Validate an incoming file
claimforge quality-gate --data data/generated/claims.csv

# Produce the complete delivery package
claimforge demo --rows 12000

# Import the highest-value claims into persistent case operations
claimforge-cases import-queue --capacity 200 --assignee alice

# Work the queue
claimforge-cases list --status new --risk-band critical
claimforge-cases show CASE_ID
claimforge-cases transition CASE_ID triaged --actor alice --expected-version 1
claimforge-cases note CASE_ID "Repair invoice requested." --author alice
claimforge-cases metrics
```

## Delivery package

`claimforge demo` creates self-contained evidence that can be opened without Python:

```text
artifacts/
├── backtest_holdout.csv
├── backtest_metrics.json
├── backtest_report.html
├── backtest_summary.csv
├── calibration_table.csv
├── capacity_frontier.csv
├── executive_report.html
├── investigation_queue.csv
├── lift_table.csv
├── metrics.json
├── model.joblib
├── model_manifest.json
├── reserve_summary.csv
├── scored_claims.csv
├── segment_report.csv
└── stress_test.csv
```

Case operations add `artifacts/claimforge.db`, which persists work state, notes, versions, and audit events.

## Decision economics

```text
expected recovery
= claim amount × fraud probability × recovery rate

expected net value
= expected recovery − investigation cost

realized net value
= captured confirmed-fraud amount × recovery rate
− selected investigations × review cost
```

The platform exposes threshold, capacity, amount-capture, and net-value frontiers instead of hiding business assumptions inside one model score.

## Validation philosophy

The champion is a conservative rules-plus-ML policy:

```text
hybrid score = 75% transparent rules + 25% ML probability
```

Five strategies remain visible: hybrid champion, ML-only challenger, rules baseline, random selection, and oracle upper bound. A negative result against rules is reported directly; the challenger has not earned replacement.

## Engineering quality

```bash
ruff check .
pytest --cov=claimforge --cov-report=term-missing
claimforge demo --rows 2500
python scripts/smoke_test.py
```

GitHub Actions performs linting and tests on Python 3.11 and 3.12, coverage enforcement, full delivery-package generation, temporal backtesting, artifact validation, API readiness checks, and a Docker image build.

## Deployment

```bash
docker compose up --build
```

- API: `http://localhost:8000`
- Dashboard: `http://localhost:8501`

The non-root API and dashboard containers share a named persistent volume containing model artifacts and the SQLite case database. See [Deployment Guide](docs/DEPLOYMENT.md).

## Review paths

**Hiring manager:** [Recruiter One-Pager](docs/RECRUITER_ONE_PAGER.md) · [Technical Case Study](docs/CASE_STUDY.md) · [Interview Guide](docs/INTERVIEW_GUIDE.md) · [Demo Script](docs/DEMO_SCRIPT.md)

**Pilot buyer:** [Commercial Playbook](docs/COMMERCIAL_PLAYBOOK.md) · executive report · backtest report · case operations console

**Engineer or model reviewer:** `backtesting.py` · `decisioning.py` · `modeling.py` · `casework.py` · `governance.py` · `service.py` · [Security Policy](SECURITY.md)

## Repository layout

```text
claimforge/
├── app/
│   ├── dashboard.py
│   └── pages/
│       ├── 1_Executive_Business_Case.py
│       ├── 2_Model_Diagnostics.py
│       ├── 3_Operational_Backtest.py
│       └── 4_Case_Operations.py
├── docs/
│   ├── CASE_OPERATIONS.md
│   ├── CASE_STUDY.md
│   ├── COMMERCIAL_PLAYBOOK.md
│   ├── DEMO_SCRIPT.md
│   ├── DEPLOYMENT.md
│   ├── INTERVIEW_GUIDE.md
│   └── RECRUITER_ONE_PAGER.md
├── examples/
├── site/index.html
├── src/claimforge/
│   ├── backtesting.py
│   ├── case_cli.py
│   ├── casework.py
│   ├── cli.py
│   ├── data/
│   ├── decisioning.py
│   ├── explainability.py
│   ├── features.py
│   ├── governance.py
│   ├── investigation.py
│   ├── modeling.py
│   ├── monitoring.py
│   ├── reporting.py
│   ├── reserving.py
│   ├── risk.py
│   ├── schemas.py
│   └── service.py
├── tests/
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## Honest limitations

- Synthetic outcomes demonstrate architecture and workflow, not real-carrier fraud performance.
- Real labels are delayed, selectively investigated, and influenced by the current referral policy.
- Investigation cost and recovery rate vary by carrier, claim type, jurisdiction, and investigator.
- Reason codes are operational evidence, not causal proof or an accusation of fraud.
- SQLite is appropriate for the portable demo; a carrier deployment should use approved durable infrastructure.
- Production use requires privacy, security, legal, actuarial, claims, and model-risk review.
- ClaimForge prioritizes qualified human review. Automatic claim denial is outside the intended use.

## Highest-value next milestones

- mature-label and selective-investigation correction;
- graph features and entity resolution for organized fraud rings;
- PostgreSQL, enterprise identity, and role-based permissions;
- document evidence integration and service-level escalation;
- champion/challenger registry and immutable data snapshots;
- investigator disposition feedback into delayed-label training;
- fairness and stability review appropriate to the operating jurisdiction;
- randomized or phased operational impact evaluation.

## License

MIT
