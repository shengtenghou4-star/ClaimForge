# ClaimForge 🛡️

[![CI](https://github.com/shengtenghou4-star/7/actions/workflows/ci.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/ci.yml)
[![Independent Audit](https://github.com/shengtenghou4-star/7/actions/workflows/independent-audit.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/independent-audit.yml)
[![External Benchmark](https://github.com/shengtenghou4-star/7/actions/workflows/external-benchmark.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/external-benchmark.yml)
[![Live Demo](https://img.shields.io/badge/live-demo-59d9ff)](https://shengtenghou4-star.github.io/7/)
[![3-Minute Tour](https://img.shields.io/badge/watch-3--minute%20tour-59e3a7)](https://shengtenghou4-star.github.io/7/video.html)
[![Public Data Proof](https://img.shields.io/badge/public%20benchmark-2.11%C3%97%20lift-ffca69)](https://shengtenghou4-star.github.io/7/benchmark.html)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![Docker](https://img.shields.io/badge/deploy-Docker-2496ED)
![Version](https://img.shields.io/badge/version-0.5.0-orange)
![License](https://img.shields.io/badge/license-MIT-green)

**Audited insurance claims decision intelligence: fraud scoring, investigation economics, persistent case operations, evidence integrity, adjudication feedback, out-of-time validation, reserving, stress testing, API serving, and executive reporting.**

ClaimForge answers three operating questions:

> Which claims should a constrained investigation team review first?

> How much financial value should that prioritization create?

> Once selected, how do we assign, investigate, audit, adjudicate, and safely reuse the resulting evidence?

The repository runs without private data, paid APIs, or hidden services. Seeded synthetic claims prove the complete architecture and workflow; they do **not** prove production fraud performance.

**[Open the interactive public demo →](https://shengtenghou4-star.github.io/7/)** · **[Watch the three-minute product tour →](https://shengtenghou4-star.github.io/7/video.html)** · **[Inspect the external benchmark →](https://shengtenghou4-star.github.io/7/benchmark.html)**

The public demo exposes the product workflow, queue economics, a transparent claim-scenario simulator, and independent audit controls. The tour is generated from repository code with captions and an automated media-integrity gate. The external benchmark adds a separately published historical insurance dataset with locked provenance and a strict future-year test.

## Five-minute proof

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,dashboard,audit]"
claimforge demo --rows 12000
claimforge-audit --output-dir artifacts/independent_audit
```

Open:

- `artifacts/executive_report.html`
- `artifacts/backtest_report.html`
- `artifacts/model_manifest.json`
- `artifacts/independent_audit/audit_report.md`

Launch the product in explicit isolated-demo mode:

```bash
export CLAIMFORGE_ALLOW_UNAUTHENTICATED=true
streamlit run app/dashboard.py
uvicorn claimforge.service:app --reload
```

For a shared deployment, configure `CLAIMFORGE_API_KEY` instead. Protected endpoints fail closed when neither a key nor the explicit isolated-demo override exists.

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

Re-estimate every economic metric on approved carrier data before making an operating decision.

## External public-data result

A locked run on the separately published historical FraudOracle / `carclaims` motor-insurance dataset used 1994–1995 for training and held out all 1996 claims for testing:

| Evidence | Result |
|---|---:|
| Public claims | 15,420 |
| Future-year test claims | 4,083 |
| Extra Trees ROC-AUC | 0.757 |
| 95% bootstrap interval | 0.732–0.783 |
| Fraud found in top 10% queue | 45 of 213 |
| Fraud amount captured in top 10% queue | 21.1% |
| Review yield versus random ordering | 2.11× |
| Review yield at top 5% capacity | 2.73× |

The benchmark removes `PolicyNumber`, uses `Year` only for splitting, performs no resampling or test-set tuning, and records the public file checksum. It measures ranking and constrained review capture—not dollar savings—because the source has no reliable recovery economics. See the [public benchmark page](https://shengtenghou4-star.github.io/7/benchmark.html), [method report](docs/EXTERNAL_BENCHMARK.md), and [locked machine-readable evidence](docs/evidence/external_benchmark_results.json).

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
    F --> M[Out-of-time backtest]
    F --> N[Segment risk and stress]
    N --> O[Executive reports]
    M --> O
```

A classifier is only one component. ClaimForge includes:

- **Data contract** — required fields, duplicate checks, finite values, financial consistency, and schema fingerprint.
- **Feature engineering** — severity ratios, reporting delay, policy tenure, repair gaps, corroboration, prior history, and nonlinear interactions.
- **Modeling** — class-balanced gradient boosting, cost-sensitive threshold selection, probability metrics, permutation importance, and production refit.
- **Model integrity** — every persisted joblib bundle receives a SHA-256 sidecar that is verified before deserialization.
- **Hybrid decisioning** — transparent rules remain visible while ML contributes measured incremental value.
- **Temporal validation** — earlier claims train the model; later claims compare hybrid, ML-only, rules, random, and oracle strategies.
- **External validation** — separately published public claims, locked provenance, a future-year holdout, uncertainty intervals, and fixed-capacity review metrics.
- **Investigation economics** — rank claims by expected recovery less review cost under a hard capacity limit.
- **Case operations** — ownership, priority, due dates, notes, validated transitions, optimistic locking, and workload metrics.
- **Evidence governance** — conflicting writes are rejected; evidence, notes, and audit events are append-only at the database layer.
- **Feedback governance** — only `recovered + suspected_fraud` and `cleared + legitimate` outcomes become labels.
- **Portfolio analytics** — segment loss ratios, fraud leakage, severity inflation, frequency shock, and combined downside.
- **Actuarial analytics** — cumulative paid triangles and chain-ladder reserve estimation.
- **Delivery** — Streamlit product surfaces, FastAPI, CLI tools, HTML reports, Docker, CI, public demo, video, and commercial documentation.

## Independent Audit Agent

Ordinary CI asks whether the implementation behaves as intended. The separate Independent Audit Agent asks whether those intentions are secure, internally consistent, and honestly represented.

Critical and high findings block release. Current mandatory controls cover:

| Control | Requirement |
|---|---|
| AUTH-001 | Protected APIs fail closed without configured authentication. |
| AUTH-002 | Mutation identity comes from `X-Actor-ID`, not spoofable JSON fields. |
| EVID-001 | Evidence rejects overwrite attempts and database tampering. |
| LABEL-001 | Ambiguous operational outcomes cannot become model labels. |
| SQL-001 | Case filters resist injection payloads and bind all values. |
| CI-001 | Audit checks run independently from ordinary product tests. |

The dedicated workflow runs Bandit, pip-audit, live attack simulations, and exports machine- and human-readable evidence. See [Independent Audit Agent](docs/INDEPENDENT_AUDIT_AGENT.md).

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

```bash
streamlit run app/dashboard.py
```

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

Protected calls require `X-API-Key`. Case mutations additionally require a trusted actor header:

```bash
curl -X POST http://localhost:8000/cases/from-score \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $CLAIMFORGE_API_KEY" \
  -H "X-Actor-ID: investigator-alice" \
  --data @examples/case_from_score.json
```

A real deployment must populate actor identity through an authenticated gateway or service mesh; the header is a portable demonstration boundary.

## Command line

```bash
claimforge generate --rows 20000 --output data/generated/claims.csv
claimforge quality-gate --data data/generated/claims.csv
claimforge train --data data/generated/claims.csv --output artifacts/model.joblib
claimforge backtest --data data/generated/claims.csv --capacity 200
claimforge demo --rows 12000

claimforge-cases import-queue --capacity 200 --assignee alice
claimforge-cases list --status new --risk-band critical
claimforge-cases transition CASE_ID triaged --actor alice --expected-version 1
claimforge-cases note CASE_ID "Repair invoice requested." --author alice
claimforge-cases metrics

claimforge-audit --output-dir artifacts/independent_audit
python scripts/run_external_benchmark.py --output-dir artifacts/external_benchmark
```

## Engineering gates

```bash
ruff check .
pytest --cov=claimforge --cov-report=term-missing
claimforge demo --rows 2500
python scripts/smoke_test.py
claimforge-audit --output-dir artifacts/independent_audit
python scripts/render_demo_video.py --output-dir site/media
python scripts/run_external_benchmark.py --output-dir artifacts/external_benchmark
```

GitHub Actions independently verifies:

- Ruff on Python 3.11 and 3.12;
- tests and branch-coverage enforcement;
- full delivery-package generation;
- persistent case and evidence operations;
- temporal business-value smoke gates;
- model checksum artifacts;
- Bandit static analysis;
- pip-audit dependency analysis;
- adversarial runtime controls;
- three-minute video duration, codec, frame size, captions, and poster;
- public benchmark provenance, strict future-year split, locked metrics, and queue lift;
- non-root Docker image construction.

## Deployment

```bash
cp .env.example .env
# Replace CLAIMFORGE_API_KEY with a strong random secret.
docker compose up --build
```

The API and dashboard share a named persistent volume containing model artifacts and the portable SQLite case database. `docker-compose.yml` refuses to start the API without an explicit key. See [Deployment Guide](docs/DEPLOYMENT.md) and [Security Policy](SECURITY.md).

## Review paths

**Hiring manager:** [Interactive Demo](https://shengtenghou4-star.github.io/7/) · [Three-Minute Tour](https://shengtenghou4-star.github.io/7/video.html) · [External Benchmark](https://shengtenghou4-star.github.io/7/benchmark.html) · [Recruiter One-Pager](docs/RECRUITER_ONE_PAGER.md) · [Technical Case Study](docs/CASE_STUDY.md) · [Interview Guide](docs/INTERVIEW_GUIDE.md) · [Demo Script](docs/DEMO_SCRIPT.md)

**Pilot buyer:** [Commercial Playbook](docs/COMMERCIAL_PLAYBOOK.md) · executive report · temporal backtest · case operations console

**Engineer or model reviewer:** `modeling.py` · `backtesting.py` · `casework.py` · `case_evidence.py` · `audit_agent.py` · `service.py` · [external benchmark runner](scripts/run_external_benchmark.py)

## Honest limitations

- Synthetic outcomes demonstrate architecture and economics, not carrier fraud performance.
- The external benchmark is historical public data, not a modern carrier pilot or proof of cross-carrier transfer.
- The public benchmark has no reliable recovery economics, so it supports no dollar-savings claim.
- Real labels are delayed, selectively investigated, and influenced by the current referral policy.
- Excluding ambiguous outcomes does not remove selective-investigation bias.
- Protected-class, subgroup, privacy, and jurisdictional reviews remain required.
- SHA-256 checks detect accidental or unauthorized artifact changes but do not replace signed provenance and controlled storage.
- SQLite is appropriate for a portable demonstration, not a multi-node carrier deployment.
- API-key and header identity are demonstration controls, not enterprise IAM or RBAC.
- Production use requires privacy, security, legal, actuarial, claims, and model-risk review.
- ClaimForge prioritizes qualified human review. Automatic claim denial, cancellation, adverse pricing, or criminal accusation is outside its intended use.

## License

MIT
