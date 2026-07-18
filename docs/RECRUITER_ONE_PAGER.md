# ClaimForge — Recruiter One-Pager

## Candidate signal

ClaimForge demonstrates the ability to connect insurance domain knowledge, machine learning, actuarial analytics, backend engineering, product thinking, model governance, deployment, and executive communication in one coherent system.

## What was built

A pilot-ready motor-claims decision intelligence platform that:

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
- ships with tests, coverage gates, CI, Docker Compose, cloud deployment configuration, security controls, and documentation.

## Technical stack

Python 3.11/3.12, pandas, NumPy, scikit-learn, FastAPI, Pydantic, Streamlit, Plotly, Typer, pytest, Ruff, Docker, Docker Compose, GitHub Actions, Render Blueprint, GitHub Pages.

## Strongest engineering decisions

### 1. Optimize an operating decision

The system ranks claims by expected recovery less review cost and enforces a hard investigation capacity. This makes the output useful to claims operations rather than merely predictive.

### 2. Validate out of time

Generated claims carry calendar dates. Earlier claims train the system; later claims are held out once for strategy comparison. The project reports when the ML challenger fails to beat the rules policy instead of hiding that result.

### 3. Use a practical rules-plus-ML migration path

The champion preserves transparent expert controls and uses ML as a measured ranking component. ML-only remains a challenger until it proves incremental economic value.

### 4. Package governance with the artifact

The model bundle and delivery package include the selected threshold, validation metrics, schema fingerprint, quality gate, approval gate, intended use, prohibited use, and creation metadata.

### 5. Make the result portable

The project can be evaluated without a private dataset or paid API. It produces self-contained HTML reports and exposes the same logic through UI, API, and CLI surfaces.

## Roles this project supports

- Data Scientist — imbalanced classification, calibration, temporal validation, model comparison, value metrics.
- Machine Learning Engineer — typed serving, artifacts, containers, tests, CI, monitoring, deployment.
- Insurance or Claims Analyst — referral workflow, fraud leakage, segment loss ratios, recovery economics.
- Actuarial Analyst — portfolio stress testing and chain-ladder reserving.
- AI Product Manager — user workflow, operating assumptions, pilot design, success metrics, executive delivery.
- Risk or Model Governance Analyst — approval gates, lineage, intended use, prohibited use, monitoring plan.

## Suggested interview prompt

> Ask me why the champion is rules plus ML, how the out-of-time backtest prevents a misleading deployment decision, and how I would convert the synthetic demonstration into a carrier proof of value.

## Honest scope

The dataset is synthetic. The project proves end-to-end system design and decision logic; it does not claim validated production fraud performance. Real deployment requires de-identified historical claims, mature outcomes, time-aware validation, security and privacy controls, workflow integration, and human claims governance.

## Fast review path

1. Read `docs/CASE_STUDY.md`.
2. Open `site/index.html` or the GitHub Pages product site when enabled.
3. Run `claimforge demo --rows 12000`.
4. Open `artifacts/executive_report.html` and `artifacts/backtest_report.html`.
5. Launch `streamlit run app/dashboard.py`.
6. Inspect `/docs` after starting the FastAPI service.
