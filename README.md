# ClaimForge 🛡️

[![CI](https://github.com/shengtenghou4-star/7/actions/workflows/ci.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/ci.yml)
[![Automated Security Controls](https://github.com/shengtenghou4-star/7/actions/workflows/independent-audit.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/independent-audit.yml)
[![Historical Fraud Benchmark](https://github.com/shengtenghou4-star/7/actions/workflows/external-benchmark.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/external-benchmark.yml)
[![Evidence Suite](https://github.com/shengtenghou4-star/7/actions/workflows/validation-suite.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/validation-suite.yml)
[![Provider Benchmark](https://github.com/shengtenghou4-star/7/actions/workflows/provider-benchmark.yml/badge.svg)](https://github.com/shengtenghou4-star/7/actions/workflows/provider-benchmark.yml)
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

The repository runs without private data, paid APIs, or hidden services. Synthetic data demonstrates the complete operating architecture. Historical public data tests fraud ranking under chronological holdouts. Public Medicare-style claims test provider-level fraud ranking on unseen providers. A further insurance task tests whether the ranking pipeline transfers across tasks. None of these sources proves current carrier performance.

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
| 1994 | 1995 (development year) | Gradient boosting, no calendar fields | 0.819 | 0.801–0.836 | 31.9% | 3.19× |
| 1994–1995 | 1996 | **Gradient boosting, no calendar fields** | **0.783** | 0.763–0.807 | **26.8%** | **2.68×** |

On the final holdout, model context is:

| Ordering | ROC-AUC | PR-AUC | Fraud found in 408 reviews | Lift |
|---|---:|---:|---:|---:|
| Random expectation | 0.500 | 0.052 | about 21 | 1.00× |
| Balanced logistic | 0.739 | 0.096 | 30 | 1.41× |
| Extra Trees | 0.757 | 0.117 | 45 | 2.11× |
| **Gradient boosting, no calendar fields** | **0.783** | **0.157** | **57** | **2.68×** |
| Perfect-ordering upper bound | 1.000 | 1.000 | 213 | 10.00× |

The gradient-boosting specification was chosen on 1994–1995 chronological folds and frozen before 1996 was scored, so 1995 is a development year for that model and only the 1996 row is an untouched holdout. A paired bootstrap on 1996 puts its gain over Extra Trees at **+0.026 AUC** (95% interval +0.011 to +0.041) and **+12 fraud labels** in 408 reviews (interval +1 to +20).

Five fixed Extra Trees seeds produced AUC **0.7548–0.7604**, standard deviation **0.0021**. After randomly masking 20% of holdout feature cells, Extra Trees AUC remained **0.710** with top-decile lift **2.07×**; the gradient-boosting model, which has no random component, remained at **0.747** and **2.07×**.

#### Why six calendar fields were removed

Fraud labels in this file arrive in multi-month blocks that move from year to year. They do not follow a season.

![Heatmap of the share of claims labelled fraud by accident month, 1994–1996: near-empty blocks fall in October 1994, May–August 1995, and January–March plus December 1996](site/assets/label-blocks.svg)

| Accident months | 1994 fraud labels / claims | 1995 | 1996 |
|---|---:|---:|---:|
| January–March | 140 / 1,720 | 129 / 1,411 | 2 / 906 |
| May–August | 187 / 2,077 | 3 / 1,539 | 128 / 1,456 |
| October | 1 / 447 | 50 / 493 | 19 / 365 |

Month-by-month label rates are negatively correlated between consecutive years (−0.57 and −0.78). The accident and claim month, week-of-month and weekday therefore tell a model when labels were recorded, not which claims are fraudulent. A model that keeps them learns the previous years' blocks and carries them into a year where the blocks sit elsewhere.

The effect is visible on 1996. January–March and December 1996 hold **3 fraud labels in 1,240 claims**. Extra Trees spent **189** of its 408 top-ranked slots in those months; the model without calendar fields spent **136**, close to the 124 expected from a model that cannot see the calendar. Inside the months that do carry labels the two models rank about equally (AUC 0.786 and 0.791). The gain comes from removing a spurious time dependence, not from new fraud signal.

Two consequences follow. About 30% of the 1996 holdout is effectively unlabeled, which caps every model's score on this file. And random-split results are not comparable: the same learner scored on five random 70/30 splits with `Year` and the calendar fields kept reaches a mean AUC of **0.839** and **3.88×** top-decile lift, because it can learn which year-month blocks carry labels. Giving the model a single year-month label on top of the non-calendar fields raises random-split AUC from 0.826 to 0.876. The public file does not say why labels cluster this way.

#### How far these fields can go

| 1996 review budget | Claims reviewed | Fraud found | Lift vs random |
|---:|---:|---:|---:|
| 2% | 82 | 17 | 3.97× |
| 5% | 204 | 32 | 3.01× |
| 7% | 286 | 46 | 3.08× |
| 10% | 408 | 57 | 2.68× |
| 50% | 2,042 | 207 | 1.94× |

Yield stays at three times random or better up to a 7% budget. The higher-scored half of the holdout holds 207 of the 213 fraud labels, so the lower-scored half can be set aside with 6.

A 3× lift at a 10% budget is not supported on 1996. Claims where the policy holder is at fault and the policy is not liability-only make up 44% of the holdout and carry 92% of its fraud labels; recognising that segment is nearly all of the model's skill. Inside the segment the remaining fields barely separate fraud from non-fraud: ROC-AUC is 0.52 for the forward model and 0.55 for a model cross-validated on 1996's own labels. That same-year model reaches 3.07× at a 10% budget, which bounds what any forward-looking model could do with these fields. See [Validation Suite](docs/VALIDATION_SUITE.md).

This is useful historical ranking evidence. It is **not a claim of state-of-the-art fraud detection**, modern fraud transfer, cross-carrier validity, fairness, or commercial value. The data predates current digital claims systems and contemporary fraud behavior by decades.

### 3. Provider-level fraud ranking on Medicare-style claims

A public dataset of 558,211 inpatient and outpatient claims from one benefit year, with a fraud label on each of 5,410 providers (506 labelled). Claims are aggregated into 70 label-free provider features; patient sex and race are not used. The model specification was fixed on 3,787 development providers and scored on **1,623 unseen providers, not a future period**.

| Ordering on the holdout | ROC-AUC | Within-band ROC-AUC | Fraud found in top 10% (162 reviews) | Lift vs random |
|---|---:|---:|---:|---:|
| Random expectation | 0.500 | 0.500 | about 15 | 1.00× |
| Rank by total reimbursement (no model) | 0.944 | 0.652 | 101 | 6.66× |
| **Gradient boosting, all fields** | **0.958** | **0.808** | **112 of 152** | **7.38×** |
| Perfect-ordering upper bound | 1.000 | 1.000 | 152 | 10.02× |

The ROC-AUC 95% interval is 0.939–0.972. The top 20% of the queue holds 138 of the 152 fraud-labelled providers.

Size explains most of the headline: total reimbursement alone reaches ROC-AUC 0.944. *Within-band ROC-AUC* compares only providers in the same reimbursement decile, and there the model ranks the fraud-labelled provider first 80.8% of the time against 65.2% for the reimbursement rule (paired bootstrap gain +0.088 to +0.205). Of the 162 providers the model queues, 37 would be missed by ranking on reimbursement; 19 of them are fraud-labelled, against 8 among the providers they replace. Every queued provider carries up to three plain-language reasons, such as a claim longer than 21 days or inpatient costs well above peers of the same size. The label process is not documented by the publisher, so these figures describe ranking against the published labels, not real-world fraud detection. See [Provider Benchmark](docs/PROVIDER_BENCHMARK.md).

### 4. COIL 2000 cross-task insurance benchmark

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
- **Historical public evaluation** — two future-year fraud tests, bootstrap uncertainty, calibration, score drift, seed stability, missing-data stress, subgroup diagnostics, and a label-coverage check that exposes calendar leakage.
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
- The provider benchmark's label process is not documented, and its holdout is unseen providers from the same year, not a future period. Total reimbursement alone reaches ROC-AUC 0.944 on it, so its headline AUC mostly measures billing size.
- Comparing fixed models on one public test set is descriptive benchmark analysis, not an untouched post-selection confirmation set. The gradient-boosting model was scored on 1996 once after its specification was frozen, but the label-coverage finding was read from all three years.
- Fraud labels in FraudOracle cluster in multi-month blocks. Months with almost no labels are scored as if every claim in them were legitimate, so reported AUC and lift are probably conservative for ranking skill; the size of the effect is unknown.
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
