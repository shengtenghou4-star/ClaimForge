# Commercial Playbook

This document turns ClaimForge from a portfolio repository into a clearly scoped analytics pilot that can be discussed with insurers, third-party administrators, broker analytics teams, consulting firms, and claims-technology vendors.

## Ideal buyer

The strongest initial buyer is a claims or special-investigations leader who has:

- a historical claims table;
- some confirmed fraud or investigation outcomes;
- more incoming referrals than the team can review;
- uncertainty about the economic value of the current referral rules;
- no desire to fund a large platform replacement before proving value.

Other useful stakeholders include the chief claims officer, head of analytics, actuarial pricing or reserving teams, internal audit, and model risk management.

## Problem statement

A concise buyer-facing statement:

> Your team is spending scarce investigator hours on claims selected by static rules, inconsistent judgment, or a model whose economic impact is unclear. ClaimForge measures the value of each review, ranks the queue under your staffing constraint, and produces an auditable operating recommendation.

## Four-week proof-of-value pilot

### Week 1 — Data contract and baseline

Deliverables:

- de-identified data dictionary;
- automated quality report;
- baseline fraud referral and recovery economics;
- agreed success metrics;
- documented assumptions for review cost, recovery rate, and capacity.

### Week 2 — Modeling and validation

Deliverables:

- time-aware train/validation design where dates permit;
- baseline and nonlinear challenger models;
- lift, calibration, recall, precision, and amount-capture analysis;
- threshold economics;
- reason-code review with claims experts.

### Week 3 — Operating design

Deliverables:

- capacity frontier;
- prioritized investigation queue;
- segment analysis;
- stress scenarios;
- proposed human-in-the-loop workflow;
- model and data governance manifest.

### Week 4 — Handoff and decision

Deliverables:

- executive report;
- reproducible code package;
- API or batch-scoring prototype;
- dashboard walkthrough;
- deployment and monitoring plan;
- recommendation to stop, extend, or productionize.

## Success metrics

Choose metrics before model development:

- fraud recall within a fixed review capacity;
- fraudulent claim amount captured;
- net recovery after investigation cost;
- reduction in low-value referrals;
- investigator hours reallocated;
- score calibration;
- stability across time and portfolio segments;
- percentage of decisions with usable reason codes.

Avoid presenting raw accuracy as the primary success metric.

## Illustrative commercial packaging

The ranges below are positioning examples, not promises of market price.

| Offer | Scope | Illustrative price |
|---|---|---:|
| Diagnostic sprint | Data quality, baseline economics, one validation readout | $2,500–$5,000 |
| Proof-of-value pilot | Four-week workflow above, dashboard, report, reproducible package | $7,500–$20,000 |
| Production hardening | Security, integration, monitoring, registry, deployment, documentation | Custom |
| Ongoing analytics support | Monthly monitoring, retraining review, reporting, experiments | Retainer |

A first independent engagement should generally be narrow, fixed-scope, and tied to a decision. Do not sell an indefinite “AI transformation.”

## Discovery questions

1. How are claims referred today?
2. What percentage of referrals are investigated?
3. What is the approximate loaded cost of an investigation?
4. How is recovery recorded?
5. Which outcomes are confirmed, suspected, or unresolved?
6. How delayed are fraud labels?
7. Are rejected or uninvestigated claims missing outcomes?
8. What is the daily or weekly review capacity?
9. Which claim decisions require explanation or approval?
10. What result would justify a production pilot?

## Data request

Minimum useful fields:

- claim identifier and event dates;
- claim amount, estimate, payment, limit, deductible, premium;
- policy tenure and prior claims;
- channel, product, geography, vehicle or asset attributes;
- reporting and investigation timestamps;
- referral source;
- investigation outcome;
- confirmed fraud amount and recovery amount where available.

Sensitive identity fields should be removed or tokenized unless they are essential to an approved entity-resolution use case.

## Sales demo flow

1. Open the command center and show that the product runs without external services.
2. Explain the review-cost and missed-fraud tradeoff.
3. Change investigation capacity and show the value frontier.
4. Open the top queue and inspect reason codes.
5. Show lift, calibration, and threshold economics.
6. Download the executive report.
7. End with the pilot data request and success criteria.

## Objection handling

### “We already have rules.”

Good. Rules become the baseline. The pilot measures whether a ranked score creates incremental value at the same staffing level.

### “The data is messy.”

The first deliverable is a quality gate and data contract. A failed data gate is a useful result because it identifies what must be fixed before model risk is introduced.

### “Fraud labels are biased.”

They usually are. Selective investigation and delayed outcomes must be documented, and the pilot should include sensitivity analysis rather than treating labels as perfect truth.

### “We cannot automate claim denials.”

ClaimForge is designed for prioritization and human review. Automatic denial is explicitly outside the intended use.

### “Why not buy a large vendor platform?”

A short proof of value can test economics, data readiness, and workflow design before a large commitment. It can also help evaluate vendor claims using the carrier’s own success metrics.

## Handoff checklist

A sellable pilot is complete when another qualified analyst can:

- install the package;
- reproduce the training run;
- regenerate the report;
- call the API;
- inspect the model manifest;
- change economic assumptions;
- understand limitations;
- identify the next production work.
