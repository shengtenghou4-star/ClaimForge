# Interview Guide

Use this document to present ClaimForge as a coherent engineering and business project rather than a list of libraries.

## Thirty-second version

> I built ClaimForge, an end-to-end motor-claims fraud and risk intelligence platform. It generates a reproducible portfolio, trains a cost-sensitive fraud model, converts probabilities into a capacity-constrained investigation queue, estimates expected recovery and stress losses, exposes scoring through FastAPI, and provides a Streamlit command center plus a client-ready HTML report. The main design choice was optimizing operational value under limited investigator capacity instead of optimizing accuracy alone.

## Two-minute version

> The business problem is that fraud teams cannot investigate every claim, and false negatives have a very different cost from false positives. I designed the system around the decision workflow. The model produces probabilities, but the operating layer combines probability, claim amount, review cost, expected recovery, and team capacity to rank investigations by expected net value.
>
> I added lift and calibration analysis, a threshold frontier, a capacity frontier, segment loss diagnostics, stress testing, chain-ladder reserving, human-readable reason codes, and explicit data and model approval gates. The model artifact stores its threshold, metrics, creation time, and feature importance. The API supports single, batch, and portfolio scoring with optional API-key protection and request tracing. The dashboard lets a claims manager change staffing and recovery assumptions and immediately see the economic result.
>
> The data is synthetic, so I am careful not to claim production fraud performance. The point of the project is production-shaped system design, reproducibility, governance, and the translation from machine-learning output to an operating decision.

## Five-minute architecture walkthrough

1. **Data layer:** seeded synthetic generator with correlated policy, vehicle, claim, and reporting variables.
2. **Contract layer:** schema requirements and financial-consistency checks.
3. **Feature layer:** ratios, lag indicators, corroboration signals, and nonlinear interactions.
4. **Model layer:** mixed-type preprocessing and histogram gradient boosting.
5. **Decision layer:** threshold optimization, expected recovery, capacity-constrained queue, gains, calibration, and value frontiers.
6. **Risk layer:** segment loss ratios, fraud leakage, stress scenarios, and chain-ladder reserves.
7. **Governance layer:** data quality gate, model approval gate, schema fingerprint, model manifest, intended and prohibited use.
8. **Serving layer:** FastAPI, Streamlit, CLI, Docker, CI, smoke tests, and portable executive reporting.

## Strong technical questions

### Why average precision in addition to ROC-AUC?

Fraud is imbalanced. ROC-AUC can look acceptable even when precision in the actionable top-ranked population is poor. Average precision and lift show how concentrated fraud is where investigators actually work.

### Why optimize the threshold with costs?

A default 0.5 threshold has no business meaning. The threshold should reflect the cost of a missed fraud case, the cost of an unnecessary review, and the available capacity. ClaimForge exposes those assumptions instead of hiding them.

### Why rank by expected net value instead of probability?

A 70% probability on a $1,000 claim may be less valuable than a 35% probability on a $50,000 claim. Expected net value incorporates both likelihood and severity, then subtracts review cost.

### Why use a gradient-boosting model?

The data contains nonlinearities and interactions. Histogram gradient boosting is a strong CPU baseline with a small operational footprint. A production pilot should still benchmark it against logistic regression, rules, and additional challengers.

### How do you prevent leakage?

The current synthetic feature set uses information assumed available at triage. In a real implementation, every field would be tagged with its availability timestamp, and training would use only features known at the scoring moment. Temporal validation and immutable data snapshots are roadmap items.

### How do you handle biased labels?

Confirmed fraud labels are influenced by which claims were investigated. I would document the selection process, compare investigated and uninvestigated populations, use delayed-outcome windows, run sensitivity analysis, and consider randomized review on a small sample to estimate blind spots.

### How is explainability implemented?

The model bundle stores global permutation importance. Individual decisions receive operational reason codes based on observable claim characteristics. These reason codes explain why a claim deserves attention; they do not pretend to be exact causal explanations of the model.

### How would this scale?

The batch API already supports thousands of claims. For larger volumes I would separate feature computation and scoring, use columnar storage, add a model registry, deploy stateless scoring workers, place queue construction in a scheduled job or stream processor, and persist decisions and model versions for audit.

### How would you monitor it?

Monitor data-contract failures, feature and score PSI, review rate, capacity saturation, calibration, delayed precision and recall, amount capture, realized recovery, segment stability, and reason-code distribution. Operational outcomes matter more than a single offline metric.

### What would you change first with real data?

Replace random validation with out-of-time validation, define label maturity, benchmark current rules, calculate actual investigation cost and recovery, and review feature availability with claims experts.

## Product questions

### Who is the user?

The immediate users are special-investigations and claims operations leaders. Analysts and model-risk reviewers are secondary users. Executives receive the report, while investigators consume the ranked queue and reason codes.

### What is the product's core action?

Choose the next claim to investigate under a fixed capacity and make the value assumption visible.

### What is the moat?

For a real product, the moat would not be the classifier alone. It would come from workflow integration, feedback data, entity networks, calibrated recovery economics, monitoring, and accumulated carrier-specific operating knowledge.

## Honest limitations answer

> The current metrics are from synthetic data, so I do not present them as evidence that the model would detect fraud at a real insurer. They demonstrate that the pipeline, decision economics, API, dashboard, governance, and tests work end to end. The correct next step is a controlled proof of value on de-identified historical data with time-aware validation and a rules baseline.

## Resume bullets

- Built an end-to-end insurance claims intelligence platform spanning synthetic data generation, cost-sensitive gradient boosting, calibrated scoring, and capacity-constrained investigation optimization.
- Translated fraud probabilities into expected recovery and net-value queues; added lift, calibration, threshold, staffing, segment-risk, stress, and chain-ladder reserve analytics.
- Productionized the workflow with FastAPI, Streamlit, typed schemas, human-readable reason codes, optional API-key security, Docker Compose, multi-version CI, coverage gates, and end-to-end smoke tests.
- Created model manifests, schema fingerprints, data-quality controls, approval gates, and a self-contained executive HTML report for pilot handoff.

## Portfolio link message

> I built a production-shaped insurance fraud and claims-risk platform that focuses on investigator capacity and economic value rather than accuracy alone. The repository includes a runnable dashboard, API, tests, deployment stack, governance pack, and executive report. The case study is in `docs/CASE_STUDY.md`.
