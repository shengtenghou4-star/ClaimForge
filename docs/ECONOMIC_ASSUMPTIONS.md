# Investigation Economics: Assumptions and Sensitivity

ClaimForge includes an economic decision framework, not a validated carrier business case.

## Decision rule

For each claim, the demonstration computes:

```text
expected recovery = claim amount × estimated fraud probability × assumed recovery rate
expected net value = expected recovery − assumed review cost
```

The queue then keeps positive-value claims above a minimum probability and ranks them under a fixed investigation capacity.

## Default demonstration assumptions

| Input | Default | Status |
|---|---:|---|
| Review cost per claim | $85 | Assumed demonstration parameter |
| Recovery rate | 55% | Assumed demonstration parameter |
| Queue capacity | 500 in the core policy; 200 in the headline scenario | User-controlled operating assumption |
| Claim amounts | Generated synthetic values | Not carrier payments |
| Fraud outcomes | Generated synthetic labels | Not adjudicated carrier outcomes |
| Severity, frequency, and leakage shocks | 12%, 8%, and 18% | Scenario assumptions |

The public browser calculator allows capacity, review cost, and recovery rate to change. Its dollar outputs are therefore **assumption-driven sensitivity analysis**. They answer “how would the decision change under these inputs?” rather than “how much money will an insurer save?”

## What is observed versus assumed

Observed within the synthetic experiment:

- which generated claims were labeled fraudulent;
- generated claim amounts;
- model and rule rankings;
- simulated review selections;
- arithmetic value under the selected assumptions.

Not observed from a real insurer:

- investigation labor and vendor costs;
- recoverable versus non-recoverable fraud amounts;
- collection timing and probability;
- legal expenses and false-referral consequences;
- claim-development and reserve adequacy;
- investigator behavior, capacity, and treatment effects;
- delayed or selectively observed fraud labels.

## Required pilot inputs

A defensible business case requires de-identified historical claims, mature adjudication outcomes, paid and incurred amounts, actual investigation costs, recoveries, timing, referral policy, staffing constraints, and a governed shadow-test design. Until then, ClaimForge demonstrates the mechanics of economic prioritization—not validated savings or ROI.
