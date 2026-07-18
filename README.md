# ClaimForge 🛡️

**An end-to-end insurance fraud, claims risk, and portfolio stress intelligence platform.**

ClaimForge turns raw motor-claim records into an operational investigation queue, calibrated fraud scores, segment-level loss diagnostics, and downside stress scenarios. It is designed as a compact but production-shaped portfolio project: reproducible synthetic data, feature engineering, cost-sensitive model selection, model governance metadata, a FastAPI scoring service, a Streamlit command center, tests, containers, and CI.

> No external data or paid API is required. A full demo can be generated locally in one command.

## Why this project exists

Most fraud-detection demos stop at a notebook and an accuracy score. ClaimForge treats the model as one component in a decision system:

- **Detection:** rank claims by fraud probability.
- **Economics:** optimize the review threshold using asymmetric false-negative and false-positive costs.
- **Operations:** optimize a capacity-constrained investigation queue by expected net value.
- **Portfolio risk:** estimate fraud leakage, segment loss ratios, and stress losses.
- **Governance:** persist the model, threshold, validation metrics, timestamp, and feature importance together.
- **Serving:** expose single and batch scoring through a typed API.
- **Monitoring:** calculate population stability index (PSI) for features and scores.

## System architecture

```mermaid
flowchart LR
    A[Synthetic Claims Generator] --> B[Schema Validation]
    B --> C[Feature Engineering]
    C --> D[Cost-Sensitive ML Pipeline]
    D --> E[Model Bundle]
    E --> F[FastAPI Scoring Service]
    E --> G[Streamlit Command Center]
    E --> H[Investigation Queue]
    H --> I[Segment Risk & Stress Tests]
    F --> J[Single / Batch Decisions]
    G --> K[Portfolio Monitoring]
```

## Core capabilities

| Layer | What ClaimForge does |
|---|---|
| Data | Generates realistic claim economics, policy attributes, reporting behavior, and nonlinear fraud signals |
| Features | Builds ratios, lag indicators, policy-age signals, corroboration weakness, and interaction terms |
| Modeling | Trains a gradient-boosted classifier with mixed numeric/categorical preprocessing |
| Decisioning | Selects a threshold that minimizes configurable investigation and fraud-miss costs |
| Explainability | Stores permutation feature importance and operational risk reasons |
| Portfolio | Reports risk-adjusted loss ratios and expected fraud leakage by segment |
| Investigation | Ranks claims by expected recovery net of review cost under a hard capacity constraint |
| Reserving | Generates cumulative paid triangles and projects ultimate loss with chain ladder |
| Stress | Models repair inflation, claim-frequency shock, fraud leakage, and combined downside |
| API | Serves typed `/score`, `/score/batch`, `/health`, and `/model-card` endpoints |
| Monitoring | Computes feature and score PSI with stable/watch/action bands |
| Engineering | Ships tests, linting, Docker, Compose, CLI, CI, config, and documentation |

## Quickstart

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,dashboard]"
```

### 2. Run the full pipeline

```bash
claimforge demo --rows 12000
```

This creates:

```text
artifacts/
├── investigation_queue.csv
├── metrics.json
├── model.joblib
├── reserve_summary.csv
├── scored_claims.csv
├── segment_report.csv
└── stress_test.csv
```

### 3. Launch the dashboard

```bash
streamlit run app/dashboard.py
```

The dashboard bootstraps its own demo artifacts if none exist.

### 4. Launch the API

```bash
uvicorn claimforge.service:app --reload
```

Interactive API docs are available at `http://localhost:8000/docs`.

### 5. Score a claim

```bash
claimforge score examples/sample_claim.json
```

Or call the API:

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  --data @examples/sample_claim.json
```

## CLI reference

```bash
# Generate a dataset
claimforge generate --rows 20000 --output data/generated/claims.csv

# Train and persist a model
claimforge train \
  --data data/generated/claims.csv \
  --output artifacts/model.joblib \
  --config config/default.yaml

# Run the complete workflow
claimforge demo --rows 12000 --output-dir artifacts
```

## Decision threshold economics

A fraud model does not create value merely by separating classes. It creates value when the review policy reflects business costs.

ClaimForge searches candidate thresholds and minimizes:

```text
expected decision cost
= false_negative_cost × missed fraud
+ false_positive_cost × unnecessary reviews
```

The default configuration assumes a missed fraudulent claim is eight times more expensive than an unnecessary manual review. This makes the operating threshold explicit, inspectable, and changeable.

## API example

Response from `POST /score`:

```json
{
  "fraud_probability": 0.741822,
  "decision": "review",
  "threshold": 0.315,
  "risk_band": "critical",
  "model_version": "claimforge-hgb-v1"
}
```

## Testing and quality

```bash
pytest
ruff check .
```

The test suite covers:

- reproducible data generation;
- schema and finite-feature guarantees;
- model training and artifact round trips;
- API validation and scoring;
- stress-test reconciliation;
- segment reporting;
- drift detection.

## Docker

First generate a model artifact:

```bash
claimforge demo
```

Then run:

```bash
docker compose up --build
```

## Repository layout

```text
claimforge/
├── app/                    # Streamlit command center
├── config/                 # Business and model configuration
├── docs/                   # Architecture, model card, and roadmap
├── examples/               # Example API payload
├── scripts/                # One-command demo entry point
├── src/claimforge/
│   ├── data/               # Synthetic portfolio generator
│   ├── cli.py              # Typer CLI
│   ├── features.py         # Feature engineering and schema guards
│   ├── investigation.py    # Capacity and expected-value queue optimization
│   ├── modeling.py         # Training, threshold optimization, artifacts
│   ├── monitoring.py       # PSI and drift reports
│   ├── reserving.py        # Paid triangles and chain-ladder reserves
│   ├── risk.py             # Segment economics and stress testing
│   ├── schemas.py          # Pydantic request/response models
│   └── service.py          # FastAPI service
└── tests/                  # Unit and integration tests
```

## Design principles

1. **Decision value over leaderboard value.** The threshold is chosen using business costs, not a hard-coded 0.5.
2. **Reproducible by default.** Seeds, configuration, artifacts, and tests make results repeatable.
3. **Operational outputs.** The system produces queues, risk reasons, segment tables, and stress losses.
4. **Portable demo.** Everything runs offline with generated data.
5. **Honest scope.** Synthetic labels demonstrate system design; they do not prove production fraud performance.

## Limitations

- The included data is synthetic and should not be used to make real claim decisions.
- Fraud labels in production are delayed, selectively investigated, and subject to feedback bias.
- The current artifact is a single-model bundle; a production deployment would add a registry, immutable data snapshots, online feature parity checks, and champion/challenger governance.
- Fairness analysis is not a substitute for legal or actuarial review. Sensitive attributes are intentionally excluded from the default schema.

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md) for planned graph-based fraud rings, temporal validation, reserve forecasting, and event-driven scoring.

## License

MIT
