# Deployment Guide

ClaimForge can run as a local Python package, a two-service Docker Compose stack, or a Docker-based Render Blueprint.

## Local development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,dashboard]"
claimforge demo --rows 12000
```

Start the API:

```bash
uvicorn claimforge.service:app --reload
```

Start the dashboard:

```bash
streamlit run app/dashboard.py
```

Default endpoints:

- API health: `http://localhost:8000/health`
- OpenAPI documentation: `http://localhost:8000/docs`
- Dashboard: `http://localhost:8501`

## Docker Compose

The shared image is built as a non-root user and creates its demo model and delivery artifacts during the image build.

```bash
docker compose up --build
```

Services:

- `claimforge-api` on port `8000`;
- `claimforge-dashboard` on port `8501`.

Set an API key before startup when authentication is required:

```bash
export CLAIMFORGE_API_KEY="replace-with-a-long-random-secret"
docker compose up --build
```

Protected endpoints then require:

```text
X-API-Key: replace-with-a-long-random-secret
```

The health and version endpoints remain available for platform probes.

## Render Blueprint

The root `render.yaml` defines two Docker web services:

- `claimforge-api`;
- `claimforge-dashboard`.

Create a new Blueprint deployment from the repository. Render builds the same Dockerfile for both services and overrides the container command for the dashboard.

The API-key value is intentionally marked `sync: false` so it must be entered as a secret during setup.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `CLAIMFORGE_MODEL_PATH` | `artifacts/model.joblib` | Model bundle location |
| `CLAIMFORGE_API_KEY` | unset | Optional API-key authentication |
| `OPENBLAS_NUM_THREADS` | platform default | Limit numerical-library threads when needed |
| `OMP_NUM_THREADS` | platform default | Limit OpenMP threads when needed |
| `MKL_NUM_THREADS` | platform default | Limit MKL threads when needed |

## Production checklist

Before exposing the service to real claim data:

1. Replace synthetic training data with an approved, de-identified snapshot.
2. Use time-aware validation and a mature label window.
3. Store model artifacts in a registry or immutable object store.
4. Place TLS termination and rate limiting in front of the API.
5. Rotate the API key through a secret manager.
6. Restrict network access where possible.
7. Persist score requests, model versions, and decisions in an audit store.
8. Define data retention and deletion policies.
9. Validate reason codes with claims, legal, and model-risk stakeholders.
10. Add platform monitoring for latency, error rate, drift, review rate, and queue saturation.

## Deployment smoke test

After generating artifacts, run:

```bash
python scripts/smoke_test.py
```

The smoke test verifies the complete delivery package, the model quality floor, the data-quality gate, and API model readiness.

## Build and release process

The GitHub Actions workflow performs:

1. linting and tests on Python 3.11 and 3.12;
2. coverage enforcement;
3. a full 2,500-row product demo;
4. artifact validation and API smoke testing;
5. upload of the executive delivery package;
6. a Docker image build.

Automatic deployment should be gated on passing checks.
