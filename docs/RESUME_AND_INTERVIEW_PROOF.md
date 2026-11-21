# ClaimForge — Resume and Interview Proof

Use the shortest version that fits the context. Every statement below is tied to repository evidence and stays inside the documented evidence boundary.

## Resume bullets

### Data Science / Applied ML

- Built an insurance claims decision prototype that converts fraud probabilities into capacity-constrained investigation queues, persistent case workflows, append-only evidence controls, and conservative adjudication feedback.
- Evaluated fraud ranking on 15,420 historical motor claims from 1994–1996 using two chronological tests: ROC-AUC **0.739** for 1994→1995 and **0.757** for 1994–1995→1996, with **2.11×** top-decile lift on the final holdout.
- Benchmarked the 1996 holdout against random ordering and balanced logistic: Extra Trees found **45** fraud labels in 408 reviews versus about **21** randomly and **30** for logistic.
- Ranked 5,410 healthcare providers from 558,211 Medicare-style claims using 70 label-free provider features (no patient sex or race); on 1,623 held-out providers the model reached ROC-AUC **0.958** and found **112 of 152** fraud-labelled providers in the top 10% (**7.38×** random), and beat a billing-size rule among providers of similar size (within-band ROC-AUC **0.808** versus **0.652**).
- Found that FraudOracle's fraud labels arrive in month blocks that move between years, showed that one year-month field inflates random-split ROC-AUC from 0.83 to 0.88, removed the leaking calendar fields, and raised the honest 1996 result to ROC-AUC **0.783** and **57** fraud labels in 408 reviews (**2.68×**).
- Added bootstrap uncertainty, probability calibration, score drift, five-seed stability, subgroup diagnostics, and simulated missing-data stress; AUC standard deviation was **0.0021**, and AUC remained **0.710** after 20% random feature-cell masking.

### Machine Learning Engineering

- Shipped the platform through Streamlit, FastAPI, CLI, Docker Compose, GitHub Pages, and release-blocking GitHub Actions across Python 3.11/3.12.
- Implemented fail-closed API authentication, trusted mutation identity, append-only SQLite constraints, SHA-256 evidence and model verification, optimistic locking, and a separate automated security-control workflow.
- Created reproducible public proof assets: an interactive demo, code-generated three-minute video, locked benchmark evidence, holdout predictions, environment capture, and automated media, metric, and public-wording gates.

### Insurance / Risk Analytics

- Designed a rules-plus-ML claims referral framework that ranks cases by expected recovery net of review cost under fixed capacity, with review cost and recovery rate explicitly identified as assumptions.
- Connected fraud triage with segment loss diagnostics, severity/frequency scenarios, chain-ladder implementation, investigator workload, disposition, recovery, and conservative feedback labels.
- Applied the ranking pipeline to the official UCI COIL 2000 insurance-marketing holdout; balanced logistic found **120 of 238** policy owners in the top 800 customers, compared with **118** for the organizer's linear benchmark and **121** for the competition winner.

## Thirty-second interview answer

> ClaimForge is an insurance claims decision prototype, not just a classifier. It prioritizes investigations under a staffing limit, creates persistent cases, applies append-only and checksum controls, records transitions, and exports conservative mature outcomes for retraining. On historical 1994–1996 motor claims, the final future-year holdout reached 0.757 AUC and 2.11 times random top-decile yield; five seeds had only 0.0021 AUC standard deviation. I also tested the general ranking pipeline on the official COIL 2000 insurance task, where it found 120 of 238 policy owners at the original 800-customer capacity, one below the competition winner. The dollar outputs are assumption-driven scenarios, and the separate security lane is self-authored automation rather than third-party assurance.

## Three-minute interview structure

1. **Business problem** — investigation teams cannot review every claim; false referrals consume scarce adjuster time.
2. **Decision design** — rank by expected recovery less review cost under a hard capacity, while keeping assumptions and rules visible.
3. **Operating system** — intake, scoring, queue, assignment, notes, transitions, evidence integrity, recovery, feedback.
4. **Historical fraud evidence** — chronological holdouts, uncertainty, calibration, capacity curves, drift, seeds, missingness, and segments.
5. **Baseline context** — random ordering, balanced logistic, Extra Trees, and theoretical upper bound.
6. **Cross-task evidence** — COIL 2000 policy-ownership benchmark and original competition results; explicitly not fraud.
7. **Governance** — human review only, fail-closed authentication, append-only constraints, conservative labels, automated control lane.
8. **Boundary** — old public data and synthetic economics do not establish modern carrier ROI or production approval.

## Technical questions to invite

- Why can ROC-AUC improve while probability calibration remains poor?
- Why does the 2.11× lift remain useful even though the theoretical top-decile ceiling is 10×?
- Total reimbursement alone reaches ROC-AUC 0.944 on the provider data. What does the model add, and how does within-band ROC-AUC show it?
- How did you find the calendar leak, and why does a random split overstate this dataset?
- Why were patient sex and race removed even though accuracy did not need them removed?
- Why did balanced logistic lead COIL ranking while Extra Trees led calibration?
- Why is COIL's 120-of-238 result directly comparable to the original challenge but irrelevant to fraud validation?
- What does the second future-year test add beyond one 1996 holdout?
- Why is the historical Liability subgroup a warning rather than a result to hide?
- How does selective investigation bias feedback labels?
- Which controls belong in the application, database, gateway, and automated security lane?

## Claims not to make

Do not call ClaimForge modern-carrier validated, state of the art, fair, unbiased, production approved, externally assured, or revenue generating. Do not convert public benchmark lift into dollar savings. Do not describe COIL 2000 as fraud evidence.

The defensible claim is:

> ClaimForge is a production-oriented insurance decision prototype with a complete operating workflow, historical chronological fraud-ranking evidence, an official cross-task insurance benchmark, self-authored automated controls, and an explicit path to a governed carrier shadow pilot.
