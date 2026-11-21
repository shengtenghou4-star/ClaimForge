# ClaimForge — Recruiter One-Pager

## Candidate signal

ClaimForge connects insurance domain knowledge, applied machine learning, backend engineering, human investigation workflow, model governance, deployment, and evidence communication in one coherent production-oriented prototype.

## What was built

- Reproducible synthetic motor-claims portfolio with event dates and nonlinear fraud signal.
- Data contracts, financial consistency checks, feature engineering, rules, ML challengers, and a conservative hybrid policy.
- Strict out-of-time backtesting against rules, ML-only, random, and oracle ordering.
- Capacity-constrained investigation queue using explicit review-cost and recovery assumptions.
- Persistent case assignment, priority, due dates, notes, guarded transitions, recovery, and feedback export.
- Append-only database constraints, SHA-256 integrity verification, model checksum gates, and optimistic locking.
- FastAPI, Streamlit, CLI, Docker Compose, cloud configuration, GitHub Pages, tests, and release workflows.
- Historical public-data fraud evaluation, cross-task insurance benchmarking, and explicit evidence boundaries.

## External evidence in thirty seconds

| Test | Result | What it establishes |
|---|---:|---|
| 1994 train → 1995 motor claims | ROC-AUC 0.739 · top-10% lift 2.26× | Historical future-year fraud-ranking signal |
| 1994–1995 train → 1996 motor claims | ROC-AUC 0.757 · top-10% lift 2.11× | A second chronological test in the same dataset |
| Five Extra Trees seeds | AUC 0.7548–0.7604 · std 0.0021 | Result is not one lucky seed |
| 20% random feature-cell masking | ROC-AUC 0.710 · lift 2.07× | Limited simulated missingness robustness |
| 1,623 unseen providers, Medicare-style claims | ROC-AUC 0.958 · top-10% lift 7.38× | Provider-level fraud ranking without patient sex or race; within the same billing-size band ROC-AUC 0.808 versus 0.652 for ranking by reimbursement |
| UCI COIL 2000 official 800-customer cut | **120 of 238** policy owners found | Cross-task insurance ranking; official winner found 121 |

The motor fraud data covers **1994–1996**, so it does not prove modern fraud transfer. COIL 2000 is not a fraud dataset; it predicts caravan-policy ownership. Its result is pipeline portability evidence, not a second fraud claim.

## Baseline context

On the final 1996 fraud holdout, random ordering would find about 21 fraud labels in 408 reviews, balanced logistic found 30, and Extra Trees found 45. The theoretical perfect-ordering upper bound is all 213 fraud labels, or 10× top-decile lift. The observed 2.11× lift is useful but is not presented as state-of-the-art fraud detection.

On the provider holdout, random ordering would find about 15 fraud-labelled providers in 162 reviews, ranking by total reimbursement found 101, and the boosting model found 112 of 152. That benchmark's holdout is unseen providers, not a future period, and its label process is not documented.

On the official COIL 2000 scoring capacity of 800 customers, organizer benchmarks found 42 for random selection, 94 for k-nearest neighbors, 102 for naive Bayes, 105 for neural networks, 118 for the official linear benchmark, and 121 for the winner. ClaimForge's balanced logistic found 120.

## Economic and security scope

Dollar outputs use generated claim amounts and outcomes plus explicit assumptions such as $85 review cost and 55% recovery. They are assumption-driven sensitivity analysis, not validated insurer savings or ROI.

The project runs self-authored automated security controls in a workflow separate from ordinary CI. Bandit, pip-audit, and adversarial tests can block release. This is not a third-party audit or enterprise certification.

## Technical stack

Python 3.11/3.12, pandas, NumPy, scikit-learn, FastAPI, Pydantic, Streamlit, Plotly, Typer, pytest, Ruff, Docker, Docker Compose, GitHub Actions, Render Blueprint, GitHub Pages.

## Strongest engineering decisions

1. **Optimize an operating decision.** Scores become a queue under a staffing limit rather than a standalone classifier output.
2. **Keep assumptions visible.** Capacity, review cost, recovery rate, and scenario shocks are parameters rather than hidden facts.
3. **Validate chronologically.** Earlier years train; later years test; identifiers and split fields are excluded from features.
4. **Show baseline scale.** Random, transparent logistic, nonlinear trees, oracle limits, and original COIL competition results are reported.
5. **Separate ranking from probability quality.** AUC, PR-AUC, Brier, calibration error, drift, and capacity capture are reported together.
6. **Connect model and operations.** Every selected claim can become a versioned case with evidence, notes, disposition, and conservative feedback.
7. **Make public claims testable.** A machine-readable evidence matrix and CI guardrail reject unsupported wording.

## Roles this project supports

- Data Scientist — imbalanced classification, temporal evaluation, calibration, uncertainty, baselines, capacity metrics.
- Machine Learning Engineer — typed serving, artifacts, containers, tests, CI, monitoring, deployment.
- Insurance or Claims Analyst — referral workflow, segment diagnostics, investigation assumptions, case operations.
- Actuarial Analyst — generated portfolio stress and chain-ladder implementation with clear data limitations.
- AI Product Manager — user workflow, assumptions, pilot design, success metrics, and evidence communication.
- Risk or Model Governance Analyst — lineage, intended use, prohibited use, subgroup diagnostics, controls, and monitoring plans.

## Suggested interview prompt

> Ask me why the fraud result is useful but not modern validation, why COIL's 120-of-238 result is directly comparable yet not fraud evidence, how ranking and calibration produce different leaders, and how I would design a carrier shadow pilot.

## Honest scope

ClaimForge demonstrates a complete operating architecture and reproducible historical ranking evidence. It does not establish current carrier performance, cross-carrier transfer, fairness, production approval, third-party assurance, or dollar savings. Those require approved de-identified claims, mature outcomes, investigation costs, recoveries, workflow integration, and governed human review.

## Fast review path

1. Open the public interactive demo.
2. Read `docs/EVIDENCE_CLAIMS.md`.
3. Open `site/validation.html` or read `docs/VALIDATION_SUITE.md`.
4. Inspect `docs/evidence/validation_suite_summary.json`.
5. Run `claimforge demo --rows 12000`, `claimforge-controls`, and `python scripts/run_validation_suite.py`.
