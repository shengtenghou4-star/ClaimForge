# ClaimForge 🛡️

[![CI](https://github.com/shengtenghou4-star/7/actions/workflows/ci.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![Docker](https://img.shields.io/badge/deploy-Docker-2496ED)
![License](https://img.shields.io/badge/license-MIT-green)

**Pilot-ready insurance claims decision intelligence: fraud scoring, investigation economics, out-of-time validation, portfolio stress, reserving, governance, API serving, and executive reporting.**

ClaimForge answers one operating question:

> With limited investigators, which claims should be reviewed first, and how much value should that decision create?

It converts motor-claim records into explainable risk scores, a capacity-constrained investigation queue, expected recovery, segment loss diagnostics, stress scenarios, reserves, governed model artifacts, and client-ready reports.

The repository runs locally without private data, paid APIs, or hidden services. The seeded synthetic portfolio proves the complete system design; it does **not** claim production fraud performance.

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

Then launch the product:

```bash
streamlit run app/dashboard.py
uvicorn claimforge.service:app --reload
```

- Dashboard: `http://localhost:8501`
- API documentation: `http://localhost:8000/docs`

## Representative seeded result

One reproducible 12,000-claim run with seed `42` produced:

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

These are synthetic demonstration results. Re-estimate every metric on approved client data before making an operating decision.

## Why this project is different

A classifier is only one component. ClaimForge includes the complete decision workflow:

- **Data contract:** required fields, financial consistency, duplicate checks, finite values, schema fingerprint.
- **Feature engineering:** claim severity ratios, reporting delay, policy tenure, repair gaps, corroboration, prior history, nonlinear interactions.
- **Modeling:** class-balanced histogram gradient boosting, cost-sensitive threshold selection, probability metrics, permutation importance.
- **Production refit:** validate on a held-out split, preserve the selected threshold, then refit the production pipeline on all available training rows.
- **Hybrid champion:** retain a transparent five-rule referral policy and add a measured 25% ML component.
- **Out-of-time backtest:** train on earlier claims and compare later-period realized value against ML-only, rules, random, and oracle strategies.
- **Investigation economics:** rank by expected recovery less manual-review cost under a hard capacity limit.
- **Portfolio analytics:** segment loss ratios, modeled fraud leakage, severity inflation, frequency shock, combined downside.
- **Actuarial analytics:** paid-loss triangle generation and chain-ladder reserve estimation.
- **Governance:** model approval gate, data-quality gate, intended use, prohibited use, version, threshold, lineage metadata.
- **Serving:** typed single, batch, and portfolio APIs with optional API-key protection.
- **Delivery:** interactive command center, recruiter-facing product site, executive report, temporal backtest report, case study, commercial playbook, and deployment package.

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
    G --> H[Capacity and Staffing Decision]
    F --> I[Out-of-Time Backtest]
    F --> J[Segment Risk and Stress]
    J --> K[Executive Reports]
    I --> K
    F --> L[FastAPI and Streamlit]
    F --> M[Model Manifest and Monitoring]
```

## Product surfaces

### Streamlit command center

The application includes:

1. **Portfolio Command Center** — volume, fraud exposure, metrics, and daily action queue.
2. **Investigation Queue** — review cost, recovery rate, capacity, reason codes, expected net value.
3. **Segment Risk** — regional, channel, vehicle, and coverage performance.
4. **Stress Lab** — severity, frequency, fraud leakage, and combined downside.
5. **Reserve Lab** — paid-loss triangles, development factors, projected ultimate, indicated reserve.
6. **Claim Scorer** — interactive individual claim decision.
7. **Model Governance** — version, threshold, metrics, importance, and downloadable evidence.
8. **Executive Business Case** — staffing frontier and report download.
9. **Model Diagnostics** — lift, cumulative gains, calibration, and threshold economics.
10. **Operational Backtest** — strict later-period comparison of champion and baselines.

### FastAPI service

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Model readiness probe |
| GET | `/version` | Service version |
| GET | `/model-card` | Governance metadata and validation evidence |
| POST | `/score` | Explainable single-claim scoring |
| POST | `/score/batch` | Batch scoring up to 5,000 claims |
| POST | `/portfolio/analyze` | Investigation economics, segments, and stress analysis |

Set `CLAIMFORGE_API_KEY` to protect decision endpoints with `X-API-Key`. Responses also carry request IDs and processing-time headers.

Example:

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  --data @examples/sample_claim.json
```

Representative response:

```json
{
  "fraud_probability": 0.74,
  "decision": "review",
  "threshold": 0.30,
  "risk_band": "critical",
  "model_version": "claimforge-hgb-v2",
  "expected_recovery": 5780.50,
  "expected_net_value": 5695.50,
  "reason_codes": [
    {
      "code": "weak_corroboration",
      "description": "The claim has limited independent corroboration.",
      "evidence": "no witness and no police report",
      "severity": 0.85
    }
  ]
}
```

### CLI

```bash
# Create a dated synthetic portfolio
claimforge generate --rows 20000 --output data/generated/claims.csv

# Train, validate, refit, and persist the model
claimforge train \
  --data data/generated/claims.csv \
  --output artifacts/model.joblib \
  --config config/default.yaml

# Run a strict out-of-time strategy comparison
claimforge backtest \
  --data data/generated/claims.csv \
  --capacity 200 \
  --output-dir artifacts/backtest

# Validate an incoming file
claimforge quality-gate --data data/generated/claims.csv

# Score one claim
claimforge score examples/sample_claim.json

# Regenerate the executive report under new economics
claimforge report \
  --data artifacts/scored_claims.csv \
  --model artifacts/model.joblib \
  --review-cost 100 \
  --recovery-rate 0.60

# Produce the full commercial demonstration package
claimforge demo --rows 12000
```

## Delivery package

`claimforge demo` creates:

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

The HTML reports are self-contained and can be opened by a hiring manager or pilot client without Python.

## Decision economics

Expected operating value:

```text
expected recovery
= claim amount × fraud probability × recovery rate

expected net value
= expected recovery − investigation cost
```

Realized out-of-time value:

```text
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

The project keeps five strategies visible:

- ClaimForge hybrid champion;
- ML-only challenger;
- legacy rules baseline;
- random selection benchmark;
- oracle upper bound.

A negative result against rules is reported directly. That means the challenger has not earned replacement. The correct next action is feature review, label-maturity analysis, recalibration, or a controlled operational test.

## Engineering quality

```bash
ruff check .
pytest --cov=claimforge --cov-report=term-missing
claimforge demo --rows 2500
python scripts/smoke_test.py
```

GitHub Actions performs:

- linting and tests on Python 3.11 and 3.12;
- coverage enforcement;
- full pilot-package generation;
- strict temporal backtest;
- commercial artifact validation;
- API readiness checks;
- Docker image build;
- downloadable CI artifact publication.

## Deployment

### Docker Compose

```bash
docker compose up --build
```

- API: `http://localhost:8000`
- Dashboard: `http://localhost:8501`

The image runs as a non-root user and generates its demonstration model and reports during the build.

### Cloud and product site

- `render.yaml` defines separate Docker services for the API and dashboard.
- `.github/workflows/pages.yml` deploys the responsive product site in `site/` through GitHub Pages once Pages is enabled for the repository.

See [Deployment Guide](docs/DEPLOYMENT.md).

## Review paths

### Hiring manager

1. [Recruiter One-Pager](docs/RECRUITER_ONE_PAGER.md)
2. [Technical Case Study](docs/CASE_STUDY.md)
3. [Interview Guide](docs/INTERVIEW_GUIDE.md)
4. [Seven-Minute Demo Script](docs/DEMO_SCRIPT.md)

### Pilot buyer

1. [Commercial Playbook](docs/COMMERCIAL_PLAYBOOK.md)
2. `artifacts/executive_report.html`
3. `artifacts/backtest_report.html`
4. Executive Business Case dashboard

### Engineer or model reviewer

1. `src/claimforge/backtesting.py`
2. `src/claimforge/decisioning.py`
3. `src/claimforge/modeling.py`
4. `src/claimforge/governance.py`
5. `src/claimforge/service.py`
6. [Security Policy](SECURITY.md)
7. [Deployment Guide](docs/DEPLOYMENT.md)

## Repository layout

```text
claimforge/
├── app/
│   ├── dashboard.py
│   └── pages/
│       ├── 1_Executive_Business_Case.py
│       ├── 2_Model_Diagnostics.py
│       └── 3_Operational_Backtest.py
├── docs/
│   ├── CASE_STUDY.md
│   ├── COMMERCIAL_PLAYBOOK.md
│   ├── DEMO_SCRIPT.md
│   ├── DEPLOYMENT.md
│   ├── INTERVIEW_GUIDE.md
│   └── RECRUITER_ONE_PAGER.md
├── site/index.html
├── src/claimforge/
│   ├── backtesting.py
│   ├── backtest_reporting.py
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
├── render.yaml
└── pyproject.toml
```

## Honest limitations

- Synthetic outcomes demonstrate architecture and workflow, not real-carrier fraud performance.
- Real labels are delayed, selectively investigated, and influenced by the current referral policy.
- Investigation cost and recovery rate vary by carrier, claim type, jurisdiction, and investigator.
- Reason codes are operational evidence, not causal proof or an accusation of fraud.
- Production use requires privacy, security, legal, actuarial, claims, and model-risk review.
- ClaimForge is designed to prioritize qualified human review. Automatic claim denial is outside the intended use.

## Highest-value next milestones

- mature-label and selective-investigation correction;
- graph features for organized fraud rings;
- entity resolution across claims, vehicles, devices, addresses, and repair shops;
- champion/challenger registry and immutable data snapshots;
- investigator feedback and adjudication workflow;
- fairness and stability review appropriate to the operating jurisdiction;
- event-driven scoring and durable audit storage;
- randomized or phased operational impact evaluation.

## License

MIT
