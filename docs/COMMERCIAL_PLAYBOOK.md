# Commercial Playbook

ClaimForge is a production-oriented prototype that can support a tightly scoped carrier analytics pilot. Public evidence demonstrates workflow quality, historical ranking signal, and cross-task portability. It does **not** establish carrier ROI, modern fraud lift, or production approval.

## Ideal pilot sponsor

The strongest sponsor is a claims or special-investigations leader who has:

- de-identified historical claim records;
- referral, investigation, disposition, payment, and recovery timestamps;
- mature confirmed, cleared, suspected, and unresolved outcomes;
- more referrals than the team can review;
- uncertainty about the value of current rules;
- willingness to define success before reviewing challenger results.

Other stakeholders include claims operations, analytics, actuarial, privacy, security, legal, model risk, and internal audit.

## Defensible opening statement

> ClaimForge is an investigation-prioritization prototype. Public historical data shows reproducible ranking signal, but your data must determine whether it transfers. A pilot would compare your current rules, transparent baselines, and the challenger under the same staffing constraint while measuring actual costs, recoveries, delayed outcomes, and segment behavior.

Do not lead with synthetic dollar outputs or imply that the public 2.11× lift will reproduce at another insurer.

## Four-week shadow-pilot design

### Week 1 — Contract, chronology, and baseline

Deliverables:

- approved data dictionary and feature-availability timestamps;
- privacy and security handling plan;
- quality and label-maturity report;
- current-rule referral baseline;
- actual investigation-cost and recovery definitions;
- fixed capacity and pre-registered success metrics.

### Week 2 — Modeling and validation

Deliverables:

- chronological train/validation/test design where dates permit;
- random-ordering, current-rules, balanced-logistic, and nonlinear challengers;
- ROC-AUC, PR-AUC, calibration, fixed-capacity capture, amount capture, and uncertainty;
- segment and missingness diagnostics;
- reason-code review with claims experts;
- explicit record of every model selection decision.

### Week 3 — Shadow operations

Deliverables:

- frozen challenger scores produced without changing claim outcomes;
- capacity-constrained queue compared with current referrals;
- assignment and evidence workflow design;
- review of false positives, false negatives, and high-severity disagreements;
- monitoring plan for drift, saturation, delayed labels, and selective investigation.

### Week 4 — Decision and handoff

Deliverables:

- executive evidence report;
- reproducible code and environment;
- model and data manifests;
- API or batch-scoring prototype;
- privacy, security, model-risk, and human-review gaps;
- recommendation to stop, extend, redesign, or proceed to a governed live test.

## Success metrics

Agree on metrics before final model evaluation:

- fraud labels captured within fixed review capacity;
- fraudulent or recoverable amount captured;
- net recovery after loaded investigation cost;
- reduction in low-value referrals at constant capacity;
- investigator hours reallocated;
- probability calibration when economics use probabilities;
- performance stability across time and operational segments;
- unresolved-label and feedback-maturity rates;
- override and disagreement analysis;
- percentage of decisions with useful human-review reasons.

Raw accuracy is not a primary metric.

## Evidence hierarchy

| Evidence | Appropriate use | Inappropriate use |
|---|---|---|
| Synthetic operating run | Demonstrate product mechanics and sensitivity controls | Predict carrier savings |
| FraudOracle 1994–1996 | Demonstrate historical chronological ranking signal | Claim modern transfer |
| COIL 2000, 120 of 238 at top 800 | Demonstrate cross-task ranking quality | Claim fraud validation |
| Automated control lane | Demonstrate tested release controls | Claim third-party assurance |
| Carrier shadow pilot | Estimate local ranking, workflow, and economic value | Claim causal live impact without a governed rollout |
| Phased or randomized live test | Measure incremental operating impact | Skip legal, security, or model-risk approval |

## Discovery questions

1. How are claims referred today?
2. Which facts are available at the exact referral moment?
3. What fraction of referrals receive investigation?
4. What is the loaded cost of an investigation?
5. How are recovery, avoidance, and non-recovery recorded?
6. Which outcomes are confirmed, suspected, cleared, or unresolved?
7. How delayed are outcomes and payment development?
8. Are uninvestigated claims missing outcomes?
9. What is daily or weekly review capacity?
10. Which segments or decisions require enhanced review?
11. What result would justify a controlled live test?
12. Who owns privacy, security, legal, actuarial, claims, and model-risk approval?

## Minimum data request

- claim and policy identifiers, tokenized where possible;
- loss, report, referral, investigation, disposition, payment, and recovery dates;
- claim amount, estimate, paid/incurred amount, limit, deductible, and premium;
- policy tenure and prior claims;
- channel, product, geography, asset attributes, and corroboration fields;
- current referral rules and source;
- investigation status and outcome;
- confirmed fraud amount and recovery amount;
- investigator time or cost estimates;
- data lineage and field-availability definitions.

Sensitive identity fields should be removed or tokenized unless an approved entity-resolution use case requires them.

## Demo flow for a prospective sponsor

1. State the evidence boundary before showing metrics.
2. Show the full claim-to-case workflow.
3. Change capacity, review cost, and recovery assumptions.
4. Explain that public dollar outputs are sensitivity analysis.
5. Show historical fraud baselines: random, logistic, Extra Trees, and upper bound.
6. Show COIL 2000 only as cross-task context.
7. Show automated controls and explicitly distinguish them from external assurance.
8. End on the carrier data contract, success metrics, and shadow-pilot design.

## Objection handling

### “We already have rules.”

Good. Current rules should be a frozen baseline. The pilot tests whether a challenger improves fixed-capacity outcomes without hiding additional staffing or changed label windows.

### “The data is messy.”

A failed data gate is a legitimate result. It identifies what must be fixed before model risk and economic claims are introduced.

### “Fraud labels are biased.”

They usually are. Document selective investigation, define maturity windows, compare investigated and uninvestigated populations, and preserve a small randomized review sample where operationally and legally appropriate.

### “We cannot automate claim denials.”

ClaimForge is designed for prioritization and qualified human review. Automatic denial, cancellation, adverse pricing, or criminal accusation is outside intended use.

### “Why not buy a large vendor platform?”

A narrow pilot can test data readiness, local baselines, workflow design, and evidence standards before a large commitment. It can also improve vendor evaluation.

### “Your public data is old.”

Correct. The 1994–1996 result demonstrates method discipline, not modern transfer. That limitation is precisely why the first pilot stage is a local chronological benchmark against current rules.

## Completion criteria

A pilot is complete when another qualified analyst or reviewer can:

- reproduce the exact split and model run;
- inspect data and model manifests;
- verify feature availability and label maturity;
- compare current rules and challengers at fixed capacity;
- change economic assumptions without changing recorded facts;
- trace scores into cases and outcomes;
- understand security, privacy, fairness, and evidence limitations;
- identify the next governed decision.
