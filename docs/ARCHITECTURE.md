# Architecture

## Objective

ClaimForge is built as a vertical slice of a claims decision platform. The goal is not to maximize framework count; it is to preserve a clean path from claim ingestion to a review decision and portfolio-level financial interpretation.

## Data flow

1. `claimforge.data.generator.generate_claims` creates a reproducible motor-claims portfolio.
2. `claimforge.features.engineer_features` checks required fields and derives ratios, flags, and nonlinear interactions.
3. `claimforge.modeling.train_model` splits the portfolio, trains the preprocessing/model pipeline, searches the cost-optimal threshold, evaluates the holdout set, and stores governance metadata.
4. `ModelBundle` owns the model and decision policy so scoring cannot silently lose its threshold.
5. `claimforge.service` exposes typed online inference.
6. `claimforge.investigation` converts scores into a capacity-constrained, expected-value queue.
7. `claimforge.risk` converts claim scores into segment economics and portfolio stress scenarios.
8. `claimforge.reserving` projects ultimate losses and indicated reserves from paid triangles.
9. `claimforge.monitoring` detects material distribution shifts.

## Key design decisions

### Model and threshold are one artifact

Persisting a classifier without its operating threshold creates deployment drift. ClaimForge serializes both together, along with metrics, model version, creation time, and feature importance.

### Feature parity

The same `engineer_features` function is used in training and inference. The API accepts base claim fields only; engineered fields are never trusted from the caller.

### Dense mixed-type pipeline

Numeric variables are median-imputed and standardized. Categorical and boolean variables are imputed and one-hot encoded. The combined dense matrix feeds a histogram gradient boosting classifier.

### Cost-sensitive decision policy

The validation threshold minimizes a transparent weighted error function. This separates probability estimation from operational policy and allows the business to change economics without inventing a new metric.

### Fail-safe serving

The API reports a degraded health state when no model artifact exists and returns HTTP 503 for scoring rather than loading a random fallback model.

## Production evolution

A production version should introduce:

- immutable data and feature snapshots;
- time-based train/validation/test splits;
- delayed-label handling;
- model registry and signed artifacts;
- online/offline feature parity tests;
- review-capacity optimization;
- drift alerts tied to retraining criteria;
- audit logs and reason-code governance;
- graph features for collusive fraud rings;
- privacy, security, and jurisdiction-specific controls.
