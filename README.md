# ClaimForge 🛡️

[![CI](https://github.com/shengtenghou4-star/7/actions/workflows/ci.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![License](https://img.shields.io/badge/license-MIT-green)

**Pilot-ready insurance fraud, claims risk, investigation economics, reserving, and portfolio stress intelligence.**

ClaimForge turns raw motor-claim records into calibrated fraud scores, human-readable reason codes, a capacity-constrained investigation queue, segment loss diagnostics, chain-ladder reserves, downside stress scenarios, model-governance artifacts, a typed API, and a client-ready executive report.

> The core product decision is simple: with limited investigators, which claims should be reviewed first, and how much value should that decision create?

The repository runs locally without external data, paid APIs, or hidden services. Synthetic data demonstrates the complete system design; it does not claim production fraud performance.

## Start here

### Hiring manager or interviewer

1. Read the [technical case study](docs/CASE_STUDY.md).
2. Review the [seven-minute demo script](docs/DEMO_SCRIPT.md).
3. Open the [interview guide](docs/INTERVIEW_GUIDE.md).
4. Run `claimforge demo --rows 12000` and open `artifacts/executive_report.html`.

### Claims leader or pilot buyer

1. Read the [commercial playbook](docs/COMMERCIAL_PLAYBOOK.md).
2. Launch the **Executive Business Case** dashboard page.
3. Change investigation capacity, review cost, and recovery rate.
4. Download the self-contained executive report.

### Engineer or reviewer

1. Inspect `src/claimforge/decisioning.py`, `service.py`, and `governance.py`.
2. Run the test and smoke gates.
3. Review the [deployment guide](docs/DEPLOYMENT.md) and [security policy](SECURITY.md).

## Why this is more than a fraud notebook

Most fraud demos stop at a classifier and an accuracy score. ClaimForge treats machine learning as one component in a governed operating system:

- **Detection:** rank claims by fraud probability.
- **Economics:** optimize thresholds using asymmetric business costs.
- **Severity:** combine probability with claim amount and recovery assumptions.
- **Capacity:** select the highest-value investigations under a hard staffing limit.
- **Validation:** measure lift, calibration, amount capture, and realized net value.
- **Explainability:** attach operational reason codes to individual claims.
- **Portfolio risk:** analyze segment loss ratios and modeled fraud leakage.
- **Actuarial analytics:** generate paid triangles and estimate reserves with chain ladder.
- **Stress testing:** model severity inflation, frequency shock, fraud leakage, and combined downside.
- **Governance:** produce quality gates, approval checks, schema fingerprints, and model manifests.
- **Serving:** expose single, batch, and portfolio decisions through a typed API.
- **Delivery:** generate an executive HTML report that can be opened without Python.

## System architecture

```mermaid
flowchart LR
    A[Claims Intake] --> B[Data Quality Gate]
    B --> C[Feature Engineering]
    C --> D[Cost-Sensitive ML Pipeline]
    D --> E[Versioned Model Bundle]
    E --> F[Single and Batch API]
    E --> G[Streamlit Command Center]
    E --> H[Decision Economics]
    H --> I[Capacity-Constrained Queue]
    I --> J[Expected Recovery and Net Value]
    E --> K[Lift Calibration and Threshold Frontiers]
    E --> L[Segment Risk and Stress Tests]
    L --> M[Executive HTML Report]
    J --> M
    K --> M
    E --> N[Model Manifest and Approval Gate]
    N --> M
```

## Representative seeded demo

A representative 12,000-row seeded run has produced approximately:

| Output | Representative result |
|---|---:|
| Validation ROC-AUC | 0.73 |
| Claims analyzed | 12,000 |
| Capacity-constrained queue | 500 claims |
| Modeled queue net value | $2.8M |
| Chain-ladder indicated reserve | $2.1M |

Results can change as the generator, model, and assumptions evolve. These figures describe synthetic demonstration data.

## Product surfaces

### Streamlit command center

The main dashboard includes:

- portfolio command center;
- investigation queue;
- segment risk;
- stress lab;
- reserve lab;
- interactive claim scoring;
- model governance card.

Two additional pages make the project commercially and professionally presentable:

- **Executive Business Case:** capacity frontier, recovery economics, operating recommendation, and downloadable report;
- **Model Diagnostics:** gains, lift, calibration, threshold economics, and validation tables.

### FastAPI service

Endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Platform readiness probe |
| GET | `/version` | Service version |
| GET | `/model-card` | Governance metadata and validation metrics |
| POST | `/score` | Explainable single-claim scoring |
| POST | `/score/batch` | Batch scoring up to 5,000 claims |
| POST | `/portfolio/analyze` | Queue economics, segment summary, and stress analysis |

Protected endpoints can require an `X-API-Key` by setting `CLAIMFORGE_API_KEY`. Responses include request IDs and processing-time headers.

### Executive report

`claimforge demo` creates `artifacts/executive_report.html`, a self-contained deliverable with:

- executive recommendation;
- model and economic KPIs;
- lift and calibration tables;
- top investigation queue;
- segment concentration;
- stress losses;
- model and data governance gates;
- commercial interpretation and limitations.

## Quickstart

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,dashboard]"
```

### 2. Build the complete pilot package

```bash
claimforge demo --rows 12000
```

Generated outputs:

```text
artifacts/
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

### 3. Launch the dashboard

```bash
streamlit run app/dashboard.py
```

The dashboard bootstraps demo artifacts when necessary.

### 4. Launch the API

```bash
uvicorn claimforge.service:app --reload
```

Interactive OpenAPI documentation is available at `http://localhost:8000/docs`.

### 5. Run the product smoke test

```bash
python scripts/smoke_test.py
```

## CLI

```bash
# Generate a synthetic claims portfolio
claimforge generate --rows 20000 --output data/generated/claims.csv

# Train and persist the model bundle
claimforge train \
  --data data/generated/claims.csv \
  --output artifacts/model.joblib \
  --config config/default.yaml

# Score one claim
claimforge score examples/sample_claim.json

# Validate an incoming file against the data contract
claimforge quality-gate --data data/generated/claims.csv

# Regenerate an executive report with different economics
claimforge report \
  --data artifacts/scored_claims.csv \
  --model artifacts/model.joblib \
  --review-cost 100 \
  --recovery-rate 0.60

# Produce the full pilot package
claimforge demo --rows 12000 --output-dir artifacts
```

## API examples

Score one claim:

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  --data @examples/sample_claim.json
```

Representative response:

```json
{
  "fraud_probability": 0.741822,
  "decision": "review",
  "threshold": 0.315,
  "risk_band": "critical",
  "model_version": "claimforge-hgb-v1",
  "expected_recovery": 5792.22,
  "expected_net_value": 5707.22,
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

Analyze a portfolio:

```json
{
  "claims": [
    { "...": "one or more valid ClaimInput objects" }
  ],
  "policy": {
    "capacity": 500,
    "review_cost": 85,
    "recovery_rate": 0.55,
    "minimum_probability": 0.05
  }
}
```

The response returns queue economics, up to 100 prioritized claims, segment summaries, and stress scenarios.

## Decision economics

A fraud probability is not yet a business decision.

```text
expected recovery
= claim amount × fraud probability × recovery rate

expected net value
= expected recovery − investigation cost
```

For validation with known outcomes:

```text
realized net value
= captured fraudulent claim amount × recovery rate
− investigations × review cost
```

ClaimForge exposes:

- threshold frontier;
- capacity frontier;
- value per review;
- fraud and amount capture;
- cumulative gains and lift;
- probability calibration.

## Governance

Every pilot package includes:

- model version and creation timestamp;
- operating threshold;
- validation metrics;
- global feature importance;
- schema fingerprint;
- data-quality gate;
- model approval gate;
- intended use;
- prohibited use.

The API and report explicitly define the system as human decision support. Automatic claim denial is outside the intended use.

## Testing and CI

```bash
ruff check .
pytest --cov=claimforge --cov-report=term-missing
claimforge demo --rows 2500
python scripts/smoke_test.py
```

GitHub Actions performs:

- tests on Python 3.11 and 3.12;
- linting and coverage enforcement;
- complete demo generation;
- delivery-artifact and API smoke testing;
- pilot-package upload;
- Docker image build.

## Deployment

### Docker Compose

```bash
docker compose up --build
```

- API: `http://localhost:8000`
- Dashboard: `http://localhost:8501`

The image runs as a non-root user and generates its own demo model during the build.

### Render

The repository includes `render.yaml`, defining separate Docker services for the API and dashboard. See [Deployment Guide](docs/DEPLOYMENT.md).

## Repository layout

```text
claimforge/
├── app/
│   ├── dashboard.py
│   └── pages/
│       ├── 1_Executive_Business_Case.py
│       └── 2_Model_Diagnostics.py
├── config/
├── docs/
│   ├── CASE_STUDY.md
│   ├── COMMERCIAL_PLAYBOOK.md
│   ├── DEMO_SCRIPT.md
│   ├── DEPLOYMENT.md
│   └── INTERVIEW_GUIDE.md
├── examples/
├── scripts/
│   ├── demo.py
│   └── smoke_test.py
├── src/claimforge/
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

## Design principles

1. **Decision value over leaderboard value.** Optimize the operating decision, not a generic score.
2. **Capacity is part of the model.** A queue that ignores staffing is not operational.
3. **Probability and severity belong together.** High-probability, low-value claims are not automatically first.
4. **Reproducibility by default.** Seeds, artifacts, manifests, tests, and configuration make results inspectable.
5. **Governance is a product feature.** Intended use, quality checks, model versions, and thresholds travel with the artifact.
6. **Portable demo.** The complete system runs offline and produces a report a non-technical reviewer can open.
7. **Honest scope.** Synthetic data proves system design, not carrier-level production performance.

## Limitations

- Real fraud labels are delayed, selectively investigated, and subject to feedback bias.
- Random validation should be replaced by temporal validation for a real pilot.
- Recovery economics vary by carrier, jurisdiction, claim type, and investigation process.
- Individual reason codes are operational explanations, not causal proof.
- Production use requires privacy, security, legal, actuarial, claims, and model-risk review.
- The current model bundle is local; production would add a registry, immutable data snapshots, audit storage, and controlled rollout.

## Roadmap

High-value next milestones:

- temporal and out-of-time validation;
- champion/challenger benchmarking;
- delayed-label and selective-investigation correction;
- graph-based organized fraud-ring detection;
- entity resolution;
- investigator feedback loop;
- immutable model registry;
- event-driven scoring and audit persistence;
- randomized or phased operational impact evaluation.

See [ROADMAP](docs/ROADMAP.md), [Case Study](docs/CASE_STUDY.md), and [Commercial Playbook](docs/COMMERCIAL_PLAYBOOK.md).

## License

MIT
