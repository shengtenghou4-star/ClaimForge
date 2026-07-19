# ClaimForge Release Validation Checklist

This checklist is intentionally executable and maps product claims to repository evidence.

## Automated gates

- [ ] Ruff passes on the complete repository.
- [ ] Unit and integration tests pass on Python 3.11.
- [ ] Unit and integration tests pass on Python 3.12.
- [ ] Branch coverage remains above the configured floor.
- [ ] The complete demo package is generated from a clean checkout.
- [ ] Product smoke tests validate required artifacts and API readiness.
- [ ] The Docker image builds successfully as a non-root runtime.

## Decision-system evidence

- [ ] Random and out-of-time metrics are kept separate.
- [ ] Hybrid, ML-only, rules, random, and oracle strategies are visible.
- [ ] Expected value assumptions are configurable.
- [ ] Synthetic results are labeled as synthetic.
- [ ] Automatic claim denial remains explicitly prohibited.

## Investigation operations evidence

- [ ] Duplicate claim intake is idempotent.
- [ ] Invalid state transitions are rejected.
- [ ] Stale versions return a conflict instead of overwriting work.
- [ ] Notes and transitions create audit evidence.
- [ ] Case state survives process restart through persistent storage.
- [ ] Evidence snapshots are immutable and fingerprinted.
- [ ] Hidden synthetic labels are removed from preserved payloads.
- [ ] Feedback exports contain only conservative adjudicated labels.

## Manual release review

- [ ] Open the executive HTML report without Python.
- [ ] Run the Streamlit portfolio, backtest, case, and feedback pages.
- [ ] Exercise the OpenAPI workflow from scoring through case closure.
- [ ] Confirm Docker Compose shares the case database across services.
- [ ] Review the model card, security policy, limitations, and deployment guide.
