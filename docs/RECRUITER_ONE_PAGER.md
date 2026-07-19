# ClaimForge — Recruiter One-Pager

## Candidate signal

ClaimForge demonstrates the ability to connect insurance domain knowledge, machine learning, actuarial analytics, backend engineering, product thinking, model governance, deployment, external validation, and executive communication in one coherent system.

## What was built

A production-oriented motor-claims decision intelligence platform that:

- generates a reproducible claims portfolio with event dates and nonlinear fraud signal;
- validates data contracts and financial relationships;
- trains and refits a cost-sensitive gradient-boosting model;
- combines transparent referral rules with ML in a conservative champion policy;
- runs a strict out-of-time backtest against ML-only, rules, random, and oracle baselines;
- turns scores into a capacity-constrained investigation queue;
- estimates expected recovery, review cost, and net value;
- measures lift, calibration, threshold economics, and amount capture;
- analyzes segment loss ratios, fraud leakage, downside stress, and reserves;
- serves explainable single, batch, and portfolio decisions through FastAPI;
- provides an interactive Streamlit command center;
- generates client-ready executive and backtest reports;
- ships with tests, coverage gates, CI, Docker Compose, cloud deployment configuration, security controls, and documentation;
- validates ranking on 15,420 separately published historical motor claims using two expanding future-year tests;
- repeats the nonlinear challenger across five seeds, with ROC-AUC standard deviation of 0.0021;
- stress-tests simulated missing data, calibration, score drift, and subgroup behavior;
- transfers the ranking framework to the official UCI COIL 2000 insurance holdout, achieving 2.86× top-decile lift.

## External evidence in thirty seconds

| Test | Result |
|---|---:|
| 1994 train → 1995 motor claims | ROC-AUC 0.739 · top-10% lift 2.26× |
| 1994–1995 train → 1996 motor claims | ROC-AUC 0.757 · top-10% lift 2.11× |
| Five Extra Trees seeds | AUC 0.7548–0.7604 · standard deviation 0.0021 |
| 20% simulated missing cells | ROC-AUC 0.710 · top-10% lift 2.07× |
| UCI COIL 2000 official test | ROC-AUC 0.718 · top-10% lift 2.86× |

The UCI task predicts caravan-policy ownership rather than fraud. It is evidence that the ranking and capacity framework transfers to another real insurance business problem—not a second fraud-performance claim.

## Technical stack

Python 3.11/3.12, pandas, NumPy, scikit-learn, FastAPI, Pydantic, Streamlit, Plotly, Typer, pytest, Ruff, Docker, Docker Compose, GitHub Actions, Render Blueprint, GitHub Pages.

## Strongest engineering decisions

### 1. Optimize an operating decision

The system ranks claims by expected recovery less review cost and enforces a hard investigation capacity. This makes the output useful to claims operations rather than merely predictive.

### 2. Validate across time and outside the synthetic portfolio

Earlier records train the system and later years are held out. The external suite tests both 1995 and 1996, records bootstrap uncertainty, and preserves exact public-data hashes. It reports when a model or segment is weak instead of hiding the result.

### 3. Separate ranking quality from probability quality

The COIL benchmark produces different ranking and calibration champions. ClaimForge therefore evaluates AUC, PR-AUC, Brier score, calibration error, capacity lift, and score drift rather than selecting a model from one headline metric.

### 4. Use a practical rules-plus-ML migration path

The champion preserves transparent expert controls and uses ML as a measured ranking component. ML-only remains a challenger until it proves incremental economic value.

### 5. Package governance with the artifact

The model bundle and delivery package include the selected threshold, validation metrics, schema fingerprint, quality gate, approval gate, intended use, prohibited use, creation metadata, append-only evidence, and independent adversarial audit results.

### 6. Make the result portable

The project can be evaluated without a private dataset or paid API. It produces self-contained HTML reports and exposes the same logic through UI, API, CLI, public demo, three-minute video, and reproducible validation workflows.

## Roles this project supports

- Data Scientist — imbalanced classification, calibration, temporal validation, uncertainty, model comparison, capacity metrics.
- Machine Learning Engineer — typed serving, artifacts, containers, tests, CI, monitoring, deployment.
- Insurance or Claims Analyst — referral workflow, fraud leakage, segment diagnostics, recovery economics.
- Actuarial Analyst — portfolio stress testing and chain-ladder reserving.
- AI Product Manager — user workflow, operating assumptions, pilot design, success metrics, executive delivery.
- Risk or Model Governance Analyst — approval gates, lineage, intended use, prohibited use, subgroup diagnostics, monitoring plan.

## Suggested interview prompt

> Ask me why ranking and calibration produce different champions, what the second future-year test adds, which subgroup failed to rank well, and how I would convert public evidence into a governed carrier shadow pilot.

## Honest scope

The synthetic portfolio proves the complete operating architecture and economics. Separately published historical insurance data establishes reproducible ranking signal, chronological generalization, stability, and stress evidence. Neither source proves current carrier performance, cross-carrier transfer, fairness, production approval, or dollar savings. Those require approved de-identified claims, mature outcomes, investigation costs, recoveries, workflow integration, and human claims governance.

## Fast review path

1. Open the public interactive demo.
2. Watch the three-minute product tour.
3. Read `docs/VALIDATION_SUITE.md` or open `site/validation.html`.
4. Inspect `docs/evidence/validation_suite_summary.json`.
5. Run `claimforge demo --rows 12000` and `python scripts/run_validation_suite.py`.
6. Inspect the independent audit workflow and the FastAPI `/docs` surface.
