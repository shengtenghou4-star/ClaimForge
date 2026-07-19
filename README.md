# ClaimForge 🛡️

[![CI](https://github.com/shengtenghou4-star/7/actions/workflows/ci.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/ci.yml)
[![Automated Security Controls](https://github.com/shengtenghou4-star/7/actions/workflows/independent-audit.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/independent-audit.yml)
[![Historical Fraud Benchmark](https://github.com/shengtenghou4-star/7/actions/workflows/external-benchmark.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/external-benchmark.yml)
[![Evidence Suite](https://github.com/shengtenghou4-star/7/actions/workflows/validation-suite.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/validation-suite.yml)
[![Live Demo](https://img.shields.io/badge/live-demo-59d9ff)](https://shengtenghou4-star.github.io/7/)
[![3-Minute Tour](https://img.shields.io/badge/watch-3--minute%20tour-59e3a7)](https://shengtenghou4-star.github.io/7/video.html)
[![Evidence Boundaries](https://img.shields.io/badge/evidence-claims%20matrix-ffca69)](https://github.com/shengtenghou4-star/7/blob/main/docs/EVIDENCE_CLAIMS.md)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Version](https://img.shields.io/badge/version-0.6.0-orange)
![License](https://img.shields.io/badge/license-MIT-green)

**A production-oriented insurance claims decision prototype: fraud ranking, capacity-constrained investigation, persistent case operations, evidence integrity controls, adjudication feedback, portfolio analytics, API/UI delivery, and reproducible public benchmarks.**

ClaimForge answers three operating questions:

> Which claims should a constrained investigation team review first?

> How do we turn a score into a traceable human workflow?

> Which conclusions are actually supported by the available evidence?

The repository runs without private data, paid APIs, or hidden services. Synthetic data demonstrates the complete operating architecture. Historical public data tests fraud ranking under chronological holdouts. A second insurance task tests whether the ranking pipeline transfers across tasks. None of these sources proves current carrier performance.

**[Open the interactive demo →](https://shengtenghou4-star.github.io/7/)** · **[Watch the three-minute tour →](https://shengtenghou4-star.github.io/7/video.html)** · **[Inspect the evidence page →](https://shengtenghou4-star.github.io/7/validation.html)**

## Evidence at a glance

### 1. End-to-end operating demonstration

A reproducible 12,000-claim synthetic run with seed `42` produced:

| Demonstration output | Result |
|---|---:|
| Strict out-of-time ROC-AUC | 0.762 |
| Scenario value at 200 reviews | $503,131 |
| Scenario difference versus rules | +$29,341 |
| Scenario difference versus random selection | +$467,693 |
| Generated fraud amount captured | 67.9% |
| Synthetic chain-ladder indicated reserve | $2.10M |

These dollar outputs are **assumption-driven sensitivity analysis**. They use generated claim amounts and outcomes plus a default $85 review cost and 55% recovery rate. They are not validated savings, ROI, recoveries, or reserve adequacy at an insurer. See [Economic Assumptions](docs/ECONOMIC_ASSUMPTIONS.md).

### 2. Historical motor-claims fraud ranking

FraudOracle / `carclaims` contains 15,420 historical motor claims and 923 fraud labels from **1994–1996**. `PolicyNumber` is removed and `Year` is used only to create chronological holdouts.

| Train | Future test | Model | ROC-AUC | 95% CI | Top-10% fraud capture | Lift vs random |
|---|---:|---|---:|---:|---:|---:|
| 1994 | 1995 | Extra Trees | 0.739 | 0.715–0.761 | 22.6% | 2.26× |
| 1994–1995 | 1996 | Extra Trees | 0.757 | 0.729–0.784 | 21.1% | 2.11× |

On the final holdout, model context is:

| Ordering | ROC-AUC | PR-AUC | Fraud found in 408 reviews | Lift |
|---|---:|---:|---:|---:|
| Random expectation | 0.500 | 0.052 | about 21 | 1.00× |
| Balanced logistic | 0.739 | 0.096 | 30 | 1.41× |
| Extra Trees | 0.757 | 0.117 | 45 | 2.11× |
| Perfect-ordering upper bound | 1.000 | 1.000 | 213 | 10.00× |

Five fixed Extra Trees seeds produced AUC **0.7548–0.7604**, standard deviation **0.0021**. After randomly masking 20% of holdout feature cells, AUC remained **0.710** and top-decile lift remained **2.07×**.

This is useful historical ranking evidence. It is **not a claim of state-of-the-art fraud detection**, modern fraud transfer, cross-carrier validity, fairness, or commercial value. The data predates current digital claims systems and contemporary fraud behavior by decades.

### 3. COIL 2000 cross-task insurance benchmark

**COIL 2000 is not a fraud dataset.** Its target is caravan-policy ownership in an insurance marketing problem. It tests whether the same imbalanced-ranking and fixed-capacity evaluation discipline works on a second real insurance task.

The original competition scored the number of policy owners found in a list of 800 customers from the official 4,000-row holdout:

| Official 800-customer benchmark | Policy owners found |
|---|---:|
| Random selection reported by organizers | 42 |
| k-nearest-neighbor benchmark | 94 |
| naive Bayes benchmark | 102 |
| neural-network benchmark | 105 |
| official linear benchmark | 118 |
| **ClaimForge balanced logistic** | **120 of 238** |
| Competition winner | 121 |

ClaimForge is one policy owner below the 2000 competition winner at the same official capacity. This is strong directly comparable evidence for the general ranking pipeline, not an additional fraud result. At a separate top-10% diagnostic cut, the model found 68 of 238 policy owners, or 2.86× random yield.

See [Validation Suite](docs/VALIDATION_SUITE.md), [Evidence Claims Matrix](docs/EVIDENCE_CLAIMS.md), [locked evidence](docs/evidence/validation_suite_summary.json), and the [public evidence page](https://shengtenghou4-star.github.io/7/validation.html).

## Complete operating loop

```mermaid
flowchart LR
    A[Claims intake] --> B[Data quality gate]
    B --> C[Feature engineering]
    C --> D[Rules baseline]
    C --> E[ML challenger]
    D --> F[Hybrid policy]
    E --> F
    F --> G[Assumption-driven value queue]
    G --> H[Persistent case store]
    H --> I[Assignment and investigation]
    I --> J[Disposition and recovery]
    J --> K[Append-only controls and audit events]
    K --> L[Conservative feedback export]
    F --> M[Temporal and public benchmarks]
    F --> N[Segments, stress, and reserves]
    M --> O[Governance evidence]
    N --> O
```

A classifier is only one component. ClaimForge includes:

- **Data contracts** — required fields, duplicate checks, finite values, financial consistency, and schema fingerprints.
- **Modeling** — class-balanced gradient boosting, balanced logistic and tree baselines, cost-sensitive thresholding, probability metrics, and production refit.
- **Decision framework** — rank claims by expected recovery less review cost under a hard capacity, with assumptions kept explicit.
- **Temporal evaluation** — compare rules, ML, hybrid, random, and oracle strategies on later synthetic claims.
- **Historical public evaluation** — two future-year fraud tests, bootstrap uncertainty, calibration, score drift, seed stability, missing-data stress, and subgroup diagnostics.
- **Cross-task benchmarking** — official COIL 2000 holdout and organizer competition baselines.
- **Case operations** — ownership, priority, due dates, notes, valid transitions, optimistic locking, and workload metrics.
- **Evidence controls** — append-only database triggers, conflicting-write rejection, audit events, and SHA-256 integrity verification.
- **Feedback governance** — only `recovered + suspected_fraud` and `cleared + legitimate` outcomes become labels.
- **Portfolio analytics** — segment loss ratios, fraud leakage, severity/frequency scenarios, and chain-ladder reserving on generated data.
- **Delivery** — Streamlit, FastAPI, CLI tools, reports, Docker, CI, public demo, reproducible video, and evidence documentation.

## Automated security and integrity controls

ClaimForge has **self-authored automated security controls** in a workflow separate from ordinary product CI. The lane runs Bandit, pip-audit, and adversarial checks for authentication, actor spoofing, evidence overwrite, SQL injection, ambiguous labels, and model-artifact integrity. Critical or high failures block release.

This separation reduces the chance that ordinary product tests silently self-certify security claims. It is not a third-party audit, penetration test, independent assurance opinion, SOC report, or enterprise certification.

| Control | Requirement |
|---|---|
| AUTH-001 | Protected APIs fail closed without configured authentication. |
| AUTH-002 | Mutation identity cannot come from spoofable JSON fields. |
| EVID-001 | Conflicting evidence writes and direct database changes are rejected in the tested paths. |
| LABEL-001 | Ambiguous operational outcomes cannot become model labels. |
| SQL-001 | Case filters resist tested injection payloads and bind values. |
| CI-001 | Security controls execute separately from ordinary product tests. |

Run the accurately scoped report with:

```bash
pip install -e ".[dev,audit]"
claimforge-controls --output-dir artifacts/security_controls
```

The legacy `claimforge-audit` command remains for compatibility. Public claims use the narrower automated-control terminology. See [Security Control Lane](docs/INDEPENDENT_AUDIT_AGENT.md).

## Five-minute proof

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,dashboard,audit]"
claimforge demo --rows 12000
claimforge-controls --output-dir artifacts/security_controls
python scripts/run_validation_suite.py --output-dir artifacts/validation_suite
python scripts/validate_public_claims.py
```

Launch the product in explicit isolated-demo mode:

```bash
export CLAIMFORGE_ALLOW_UNAUTHENTICATED=true
streamlit run app/dashboard.py
uvicorn claimforge.service:app --reload
```

For a shared deployment, configure `CLAIMFORGE_API_KEY`. Protected endpoints fail closed when neither a key nor the explicit isolated-demo override exists.

## Engineering gates

GitHub Actions verifies Python 3.11/3.12, tests and branch coverage, product smoke, non-root Docker, static and dependency scanning, adversarial runtime controls, public-site integrity, video duration/codecs, public-data provenance, locked metrics, robustness gates, and public wording boundaries.

```bash
ruff check .
pytest --cov=claimforge --cov-report=term-missing
claimforge demo --rows 2500
python scripts/smoke_test.py
claimforge-controls --output-dir artifacts/security_controls
python scripts/run_external_benchmark.py --output-dir artifacts/external_benchmark
python scripts/run_validation_suite.py --output-dir artifacts/validation_suite
python scripts/validate_public_claims.py
```

## Review paths

**Hiring manager:** [Interactive Demo](https://shengtenghou4-star.github.io/7/) · [Three-Minute Tour](https://shengtenghou4-star.github.io/7/video.html) · [Evidence Page](https://shengtenghou4-star.github.io/7/validation.html) · [Recruiter One-Pager](docs/RECRUITER_ONE_PAGER.md) · [Resume and Interview Proof](docs/RESUME_AND_INTERVIEW_PROOF.md)

**Model reviewer:** [Validation Suite](docs/VALIDATION_SUITE.md) · [Evidence Claims Matrix](docs/EVIDENCE_CLAIMS.md) · [Economic Assumptions](docs/ECONOMIC_ASSUMPTIONS.md) · `modeling.py` · `backtesting.py` · `validation.py`

**Engineer or governance reviewer:** [Security Control Lane](docs/INDEPENDENT_AUDIT_AGENT.md) · `casework.py` · `case_evidence.py` · `security_controls.py` · `service.py`

## Honest limitations

- Synthetic outcomes demonstrate architecture and scenario mechanics, not carrier fraud performance or validated economics.
- FraudOracle is a public historical dataset from 1994–1996; it cannot establish modern fraud transfer.
- COIL 2000 tests policy-ownership ranking, not fraud detection.
- Comparing two fixed models on one public test set is descriptive benchmark analysis, not an untouched post-selection confirmation set.
- Subgroup tables expose differences but do not establish fairness or legal compliance.
- Simulated missingness cannot reproduce every operational data failure.
- Real labels are delayed, selectively investigated, and affected by the existing referral policy.
- Append-only SQLite triggers and SHA-256 checks do not provide signed provenance or protection from every privileged infrastructure threat.
- The security lane is self-authored automation, not external assurance.
- SQLite and API-key/header identity are portable demonstration controls, not enterprise persistence or IAM.
- Production use requires privacy, security, legal, actuarial, claims, fairness, and model-risk review.
- ClaimForge prioritizes qualified human review. Automatic denial, cancellation, adverse pricing, or criminal accusation is outside its intended use.

## License

MIT
