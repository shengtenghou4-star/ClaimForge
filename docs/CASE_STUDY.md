# ClaimForge Case Study

## Executive summary

ClaimForge is a pilot-ready claims decision intelligence platform for motor insurers. It converts raw claim records into calibrated fraud scores, an economically ranked investigation queue, segment loss diagnostics, reserve estimates, portfolio stress scenarios, and a governed API deployment.

The project was designed around one practical question:

> Given a limited investigation team, which claims should be reviewed first, and how much value should that decision create?

The answer is not the highest model accuracy. The answer is a reproducible decision system that combines probability, claim severity, investigation cost, expected recovery, team capacity, and governance constraints.

## Business problem

Claims fraud teams face four linked problems:

1. Fraud is rare, so raw accuracy is misleading.
2. Manual review capacity is limited.
3. A missed high-severity fraud can cost far more than an unnecessary review.
4. Model outputs must be explainable, auditable, and translated into operational actions.

A notebook that predicts a binary label does not solve those problems. ClaimForge packages the model inside a broader operating workflow.

## Product workflow

```mermaid
flowchart LR
    A[Claims intake] --> B[Data quality gate]
    B --> C[Feature engineering]
    C --> D[Cost-sensitive fraud model]
    D --> E[Probability and reason codes]
    E --> F[Capacity-constrained queue]
    F --> G[Expected recovery and net value]
    E --> H[Segment risk and stress testing]
    D --> I[Model manifest and approval gate]
    G --> J[Executive HTML report]
    H --> J
    I --> J
```

## Data design

The repository includes a reproducible synthetic motor-claims generator. It creates realistic relationships among:

- policy tenure and prior claims;
- vehicle type, geography, and premium;
- repair estimate, deductible, coverage limit, and claimed amount;
- reporting delay, police reports, witnesses, and body-shop distance;
- nonlinear fraud interactions with stochastic noise.

The generator exists to demonstrate engineering and decision-system design without distributing sensitive customer data. It does not establish production performance.

## Feature engineering

ClaimForge derives operationally interpretable features including:

- claim-to-limit ratio;
- claim-to-premium ratio;
- repair-estimate gap;
- deductible share;
- late and very-late reporting indicators;
- new-policy and repeat-claimant indicators;
- remote repair facility;
- high-value claim without police report;
- weak corroboration;
- a nonlinear suspicion interaction.

Schema checks fail early when required inputs are missing.

## Modeling choice

The initial champion is a histogram gradient-boosting classifier with numeric and categorical preprocessing. This choice balances nonlinear modeling power, CPU efficiency, reproducibility, and a relatively small dependency footprint.

The training workflow performs:

- stratified train/validation splitting;
- class weighting;
- probability scoring;
- business-cost threshold search;
- ROC-AUC, average precision, Brier score, precision, recall, F1, and confusion-matrix reporting;
- permutation feature importance;
- artifact persistence with model version and creation timestamp.

## Decision economics

ClaimForge treats each investigation as an investment decision.

```text
expected recovery = claim amount × fraud probability × recovery rate
expected net value = expected recovery − review cost
```

Claims are ranked by expected net value and filtered through a hard capacity constraint. The capacity frontier shows how total value and value per review change as the investigation team expands.

Ground-truth validation adds realized economics:

```text
realized net value
= captured fraudulent claim amount × recovery rate
− number of reviews × review cost
```

This makes the selected threshold and staffing recommendation auditable.

## Validation outputs

The delivery package includes:

- lift and cumulative gains by score decile;
- probability calibration by score band;
- threshold economics;
- capacity economics;
- segment loss-ratio diagnostics;
- stress scenarios;
- a model approval gate;
- a data quality gate;
- a schema fingerprint and model manifest.

## Product surfaces

### Streamlit command center

The interactive UI supports:

- portfolio monitoring;
- investigation queue tuning;
- segment risk analysis;
- stress testing;
- chain-ladder reserving;
- individual claim scoring;
- executive business-case modeling;
- lift, calibration, and threshold diagnostics;
- downloadable executive reporting.

### FastAPI service

The API supports:

- health and version checks;
- model-card retrieval;
- single claim scoring;
- batch scoring;
- portfolio analysis;
- optional API-key protection;
- request IDs and processing-time headers;
- human-readable reason codes.

### Executive report

A single self-contained HTML file summarizes the model, queue economics, portfolio concentrations, stress losses, governance gates, and recommended operating decision. It is designed for a hiring manager, claims leader, or pilot client who will not inspect source code first.

## Engineering quality

The repository includes:

- typed Python and Pydantic contracts;
- unit and integration tests;
- Ruff linting;
- code coverage enforcement;
- multi-version CI;
- end-to-end product smoke tests;
- CI-generated pilot artifacts;
- non-root Docker deployment;
- Docker Compose for API and dashboard;
- reproducible configuration and seeded data generation.

## Important limitations

- Synthetic labels do not prove real-world fraud performance.
- Production labels are delayed and affected by selective investigation.
- Recovery rates and review costs vary by carrier and claim type.
- A model can prioritize investigation; it should not automatically deny claims.
- Production deployment requires privacy, security, legal, actuarial, and claims-governance review.

## Next production milestones

1. Replace random validation with temporal and out-of-time validation.
2. Add investigator feedback and delayed-label handling.
3. Add champion/challenger registration and immutable data snapshots.
4. Add entity-link and graph features for organized fraud rings.
5. Add fairness review appropriate to the operating jurisdiction.
6. Integrate a claims platform through event-driven scoring.
7. Measure incremental value with a randomized or phased operational rollout.
