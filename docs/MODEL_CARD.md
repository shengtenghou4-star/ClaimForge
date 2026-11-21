# Model Card

## Model

`claimforge-hgb-v1`

Public benchmark models are documented separately: [External Benchmark](EXTERNAL_BENCHMARK.md) and [Validation Suite](VALIDATION_SUITE.md) for motor claims, and [Provider Benchmark](PROVIDER_BENCHMARK.md) for provider-level ranking.

## Intended use

Demonstrate an end-to-end insurance claim fraud triage workflow using synthetic motor-claim data. The model ranks claims for manual investigation and supports portfolio analytics.

## Out-of-scope use

The model must not be used for real insurance eligibility, pricing, claim denial, law-enforcement referral, or adverse action. It was not trained on real claim outcomes.

## Inputs

Policy tenure, customer and vehicle age, premium, coverage and deductible, claim economics, reporting delay, prior claim count, body-shop distance, corroboration indicators, channel, region, vehicle type, coverage type, weather severity, injuries, and witnesses.

## Target

Synthetic binary fraud label generated from a noisy nonlinear process.

## Training procedure

- stratified random holdout;
- numeric imputation and scaling;
- categorical imputation and one-hot encoding;
- histogram gradient boosting classifier;
- class-balanced training;
- threshold selection using asymmetric decision costs;
- holdout metrics and permutation importance stored in the model bundle.

## Metrics

The generated `artifacts/metrics.json` contains ROC-AUC, average precision, Brier score, precision, recall, F1, confusion-matrix counts, threshold, holdout size, and holdout fraud rate.

## Known risks

- Synthetic signal may be easier and cleaner than production fraud.
- Random validation does not measure temporal robustness.
- Selective investigation causes label bias in real systems.
- Fraud patterns adapt to controls.
- A low false-negative cost assumption can overload investigators; a high one can miss leakage.
- Region and channel can proxy operational differences and require governance review.

## Monitoring

Use score PSI and feature PSI. Investigate `watch` status above 0.10 and require action above 0.25, subject to business context and sample size.
