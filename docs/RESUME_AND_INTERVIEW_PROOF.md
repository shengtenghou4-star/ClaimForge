# ClaimForge — Resume and Interview Proof

Use the shortest version that fits the context. Every statement below is tied to reproducible repository evidence.

## Resume bullets

### Data Science / Applied ML

- Built an audited insurance claims decision-intelligence system that converts fraud probabilities into capacity-constrained investigation queues, persistent case workflows, append-only evidence, and adjudication feedback.
- Validated fraud ranking on 15,420 separately published motor claims using two chronological tests: ROC-AUC **0.739** for 1994→1995 and **0.757** for 1994–1995→1996, with **2.11×** top-decile review lift on the final holdout.
- Added bootstrap uncertainty, probability calibration, score drift, five-seed stability, subgroup diagnostics, and missing-data stress; five-seed AUC standard deviation was **0.0021**, and AUC remained **0.710** after 20% simulated feature-cell missingness.

### Machine Learning Engineering

- Shipped the platform through Streamlit, FastAPI, CLI, Docker Compose, GitHub Pages, and release-blocking GitHub Actions across Python 3.11/3.12.
- Implemented fail-closed API authentication, trusted mutation identity, append-only SQLite evidence controls, SHA-256 model verification, optimistic locking, and a separate adversarial audit workflow.
- Created reproducible public proof assets: an interactive demo, deterministic three-minute video, locked benchmark evidence, downloadable predictions, environment capture, and automated media and metric integrity gates.

### Insurance / Risk Analytics

- Designed a rules-plus-ML claims referral policy that ranks cases by expected recovery net of review cost under fixed investigation capacity rather than optimizing classification accuracy alone.
- Connected fraud triage with segment loss diagnostics, severity/frequency stress, chain-ladder reserving, investigator workload, disposition, recovery, and conservative model-feedback labels.
- Tested the ranking framework on the official UCI COIL 2000 insurance holdout, achieving ROC-AUC **0.718** and **2.86×** top-decile lift; reported a separate calibration champion rather than hiding the ranking/calibration tradeoff.

## Thirty-second interview answer

> ClaimForge is an insurance claims decision system, not just a fraud classifier. It prioritizes investigations under a staffing limit, estimates economic value, creates persistent cases, freezes evidence, records every transition, and safely exports mature outcomes for retraining. I validated it on two future-year motor-claim tests and a second official insurance holdout. The final fraud holdout reached 0.757 AUC and 2.11 times random review yield, while five random seeds had only 0.0021 AUC standard deviation. I also built a separate adversarial audit lane so authentication, evidence integrity, label governance, and model-artifact tampering can block release.

## Three-minute interview structure

1. **Business problem** — investigation teams cannot review every claim; false referrals consume scarce adjuster time.
2. **Decision design** — rank by expected recovery less review cost under a hard capacity, while retaining transparent rules.
3. **Operating system** — intake, scoring, queue, assignment, notes, transitions, evidence integrity, recovery, feedback.
4. **Validation discipline** — chronological holdouts, uncertainty, calibration, capacity curves, drift, seeds, missingness, segments.
5. **External evidence** — two future-year fraud tests plus UCI COIL 2000 official insurance holdout.
6. **Governance** — human review only, fail-closed authentication, append-only evidence, conservative labels, separate audit lane.
7. **Boundary** — public data demonstrates reproducibility and ranking signal; carrier ROI requires a governed shadow pilot.

## Technical questions to invite

- Why can ROC-AUC improve while probability calibration remains poor?
- Why did balanced logistic win COIL ranking while Extra Trees won calibration?
- What does the second future-year test add beyond one 1996 holdout?
- Why is the historical Liability subgroup a warning rather than a result to hide?
- How does selective investigation bias the feedback labels?
- Why is expected net value a better queue objective than a fixed probability threshold?
- Which controls belong in the application, database, gateway, and independent audit lane?

## Claims not to make

Do not call ClaimForge carrier-proven, production-certified, unbiased, fair, or revenue-generating. Do not turn public benchmark lift into dollar savings. The defensible claim is:

> ClaimForge is a production-oriented insurance decision prototype with audited controls, reproducible external validation, and an explicit path to a governed carrier shadow pilot.
