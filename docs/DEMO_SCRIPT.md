# Seven-Minute Demo Script

The purpose of the demo is to prove that ClaimForge is an operating decision system, not a notebook with a classifier.

## 0:00–0:45 — Frame the business problem

Say:

> A fraud team has more incoming claims than it can investigate. The useful question is not whether a model can predict fraud in isolation. The useful question is which claims should be investigated first, given claim severity, review cost, expected recovery, and a hard staffing constraint.

Open the main Streamlit command center.

## 0:45–1:30 — Establish the portfolio

Show the top metrics:

- claims analyzed;
- review queue share;
- ROC-AUC;
- recall;
- expected leakage.

Point out that the project can bootstrap a complete synthetic portfolio locally and does not require a paid service or hidden data source.

## 1:30–2:30 — Show the investigation queue

Open **Investigation Queue**.

Change:

- daily capacity;
- review cost;
- expected recovery rate.

Explain:

```text
expected net value
= claim amount × fraud probability × recovery rate
− investigation cost
```

Show that the queue changes when business assumptions change. Open several reason codes and explain that they are human-readable operational evidence, not a claim that the model is causal.

## 2:30–3:30 — Show the executive business case

Open **Executive Business Case**.

Show:

- expected net value by capacity;
- net value per review;
- recommended operating plan;
- downloadable executive HTML report.

Say:

> This is where the model becomes a staffing and capital-allocation tool. The capacity curve lets a claims leader see when adding investigators still creates value and when marginal efficiency begins to fall.

## 3:30–4:30 — Show model diagnostics

Open **Model Diagnostics**.

Show:

- cumulative gains;
- calibration;
- threshold economics;
- selected operating threshold.

Say:

> I use ROC-AUC for ranking, average precision and lift for the imbalanced problem, calibration for probability quality, and realized net value to connect the validation set to operations.

## 4:30–5:15 — Show portfolio risk

Return to the main dashboard and show:

- segment risk;
- combined downside stress;
- chain-ladder reserve lab.

Explain that the fraud model is integrated into a wider insurance analytics surface rather than treated as a disconnected prediction task.

## 5:15–6:00 — Show the API

Open the FastAPI documentation at `/docs`.

Demonstrate:

- `POST /score`;
- `POST /score/batch`;
- `POST /portfolio/analyze`;
- `GET /model-card`;
- `GET /health`.

Mention optional `X-API-Key` protection, request IDs, typed validation, and processing-time headers.

## 6:00–6:40 — Show governance and engineering

Open:

- `artifacts/model_manifest.json`;
- `docs/CASE_STUDY.md`;
- the CI workflow;
- the test directory.

Say:

> The manifest records the model version, threshold, metrics, schema fingerprint, approval gate, data quality, intended use, and prohibited use. CI runs tests, linting, a full demo package, a smoke test, and a container build.

## 6:40–7:00 — Close honestly

Say:

> The current data is synthetic, so I am not claiming real-carrier fraud performance. The repository proves the full system design. The next step is a time-boxed proof of value on de-identified historical claims with time-aware validation, a current-rules baseline, and agreed investigation economics.

Then open `docs/COMMERCIAL_PLAYBOOK.md` or `docs/INTERVIEW_GUIDE.md` depending on the audience.
