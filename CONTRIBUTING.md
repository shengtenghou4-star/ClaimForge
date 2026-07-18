# Contributing

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,dashboard]"
```

Run the quality gate before opening a pull request:

```bash
ruff check .
pytest --cov=claimforge --cov-report=term-missing
claimforge demo --rows 2500
python scripts/smoke_test.py
```

## Change principles

- Preserve reproducibility and seeded examples.
- Prefer operational metrics over generic model metrics.
- Keep human review in the decision loop.
- Add tests for new business logic and API contracts.
- Do not commit private claim data or credentials.
- Document new assumptions, especially economic assumptions.
- Keep the default demo runnable without paid services.

## Pull requests

A useful pull request explains:

1. the business or engineering problem;
2. the chosen design;
3. user-facing impact;
4. validation performed;
5. limitations and follow-up work.

## Adding a model

A challenger model should include:

- a stable preprocessing pipeline;
- time-aware or clearly documented validation;
- ROC-AUC, average precision, calibration, lift, and business-value metrics;
- a model manifest;
- a comparison with the current champion;
- serialization and API round-trip tests.

## Adding a data source

New sources must define:

- schema and types;
- field availability timing;
- privacy classification;
- missing-value behavior;
- duplicate handling;
- label definition and maturity;
- quality thresholds.

## Commit style

Use concise imperative commit messages, for example:

- `Add temporal validation split`
- `Expose portfolio economics endpoint`
- `Harden model manifest checks`
