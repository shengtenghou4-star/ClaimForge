# Interview Guide

Present ClaimForge as a coherent insurance decision system with bounded evidence—not as a list of libraries or a supposedly carrier-proven model.

## Thirty-second version

> I built ClaimForge, a production-oriented insurance claims decision prototype. It turns fraud rankings into a capacity-constrained investigation queue, persistent cases, append-only evidence controls, conservative feedback, API/UI delivery, and reproducible public benchmarks. On historical 1994–1996 motor claims, the final future-year test reached 0.757 ROC-AUC and 2.11× random top-decile yield. On the official COIL 2000 insurance-marketing task, the same ranking pipeline found 120 of 238 policy owners in the top 800 customers, one below the competition winner. I keep the boundaries explicit: COIL is not fraud, the dollar outputs are assumptions, and the automated security lane is not third-party assurance.

## Two-minute version

> Fraud teams cannot investigate every claim, so the core product decision is not a 0.5 classification threshold. ClaimForge combines estimated fraud probability, generated claim severity, explicit review cost, assumed recovery rate, and staffing capacity to build a prioritized queue. Selected claims become persistent cases with ownership, notes, guarded transitions, evidence snapshots, disposition, recovery, and conservative feedback labels.
>
> The synthetic portfolio demonstrates the operating architecture. External evidence is separated into two categories. FraudOracle provides historical chronological fraud tests from 1994 through 1996: the final holdout reached 0.757 AUC, and Extra Trees found 45 fraud labels in 408 reviews versus about 21 randomly and 30 for balanced logistic. I then found that its fraud labels arrive in month blocks that move between years, removed the calendar fields that leaked that timing, and the honest result rose to 0.783 AUC and 57 fraud labels. On a public Medicare-style provider dataset, the model reached 0.958 AUC on unseen providers; billing size alone gets 0.944, so I report the comparison inside size bands, 0.808 against 0.652. COIL 2000 is a separate policy-ownership task, not fraud; at the challenge's original 800-customer capacity, my logistic pipeline found 120 policy owners versus 118 for the organizer's linear baseline and 121 for the winner.
>
> I also added calibration, drift, bootstrap intervals, seed stability, simulated missingness, subgroup diagnostics, Docker, CI, and self-authored automated security controls. I do not claim modern carrier transfer, validated ROI, fairness approval, or external assurance. The next decisive step would be a governed shadow pilot on modern de-identified claims.

## Architecture walkthrough

1. **Data:** seeded synthetic claims plus separately published historical benchmarks.
2. **Contracts:** required fields, financial consistency, identifiers, and feature-availability boundaries.
3. **Features:** ratios, reporting delays, corroboration, tenure, prior history, and nonlinear interactions.
4. **Models:** rules, balanced logistic, tree ensembles, and gradient boosting.
5. **Decision layer:** fixed capacity, explicit review cost/recovery assumptions, queue ranking, and reason codes.
6. **Operations:** assignment, due dates, notes, versioned transitions, evidence, disposition, and feedback.
7. **Evaluation:** chronological holdouts, random/logistic/tree/oracle context, calibration, drift, seeds, missingness, and subgroups.
8. **Governance:** intended/prohibited use, checksums, append-only constraints, public-claim matrix, and automated release controls.
9. **Delivery:** FastAPI, Streamlit, CLI, Docker, CI, reports, public demo, and code-generated video.

## Strong technical questions

### Why report average precision and lift in addition to ROC-AUC?

Fraud is rare. ROC-AUC measures pairwise ranking across thresholds, while PR-AUC reflects precision-recall behavior under imbalance. Fixed-capacity lift answers the operational question: how concentrated are positive labels in the exact slice investigators can review?

### What does 2.11× lift mean in context?

The final holdout contains 213 fraud labels among 4,083 claims. Random ordering would find about 21 in 408 reviews; balanced logistic found 30; Extra Trees found 45. A perfect ordering would find all 213 and produce 10× lift. So 2.11× is useful but far from the ceiling and is not presented as an algorithmic breakthrough.

### Why is a random split misleading on FraudOracle?

Fraud labels arrive in multi-month blocks whose position changes every year. A model that knows when a claim happened learns which months carry labels. On five random 70/30 splits, giving the model one year-month field raises ROC-AUC from 0.826 to 0.876. On a true future year the same timing information points the queue at the wrong months, so the calendar fields were removed.

### What does the provider model add beyond billing size?

Ranking providers by total reimbursement alone reaches ROC-AUC 0.944. Comparing only providers in the same reimbursement decile, the model ranks the fraud-labelled provider higher 80.8% of the time against 65.2% for the size rule. Of the 162 providers it queues, 37 would be missed by the size rule and 19 of those are fraud-labelled.

### Why is the data age important?

FraudOracle covers 1994–1996. A chronological split prevents random leakage and tests short historical transfer, but it cannot establish performance against current digital claims, current fraud tactics, another insurer, or another jurisdiction.

### Why include COIL 2000?

It is a real insurance task with an official holdout and an original competition, allowing direct pipeline comparison. ClaimForge found 120 policy owners at the same 800-customer capacity; the winner found 121. That is strong cross-task ranking evidence. It is not fraud evidence because the target is caravan-policy ownership.

### Why distinguish ranking and calibration?

Queue ordering can be useful even if absolute probabilities are poor. On COIL, balanced logistic ranked better, while Extra Trees had better Brier score and calibration error. A probability-sensitive economic policy might therefore require calibration or a different champion than a pure ranking queue.

### Why use expected net value?

Probability alone ignores severity and investigation cost. The framework makes the decision assumptions explicit:

```text
expected net value = claim amount × fraud probability × assumed recovery rate − assumed review cost
```

The formula is useful for sensitivity analysis, but without carrier costs and recoveries it does not prove ROI.

### How is leakage controlled?

Identifiers and split fields are excluded. Public fraud tests train only on prior years. In a carrier pilot, every feature also needs an availability timestamp so only information known at the scoring moment is used.

### How are biased labels handled?

Only strongly adjudicated outcomes enter feedback, which avoids obvious mislabeling. It does not remove selective-investigation bias. A pilot should define maturity windows, compare investigated and uninvestigated populations, preserve a randomized review sample, and monitor policy-induced label shifts.

### What do the evidence controls guarantee?

The portable architecture uses append-only SQLite triggers, conflict rejection, SHA-256 checks, and checksum-gated model loading. These controls cover demonstrated paths; they do not provide signed provenance or protection against every privileged infrastructure threat.

### Is the security workflow an independent audit?

No. It is self-authored automation that executes separately from ordinary CI and can block release. It includes Bandit, dependency scanning, and adversarial runtime tests. It is not a third-party audit, penetration test, or assurance opinion.

### How would this scale?

Move feature computation and scoring into stateless services, use durable transactional storage, registry-backed artifacts, authenticated identity, off-host audit retention, scheduled or streaming queues, and carrier-approved monitoring and incident response.

## Product questions

### Who is the user?

Special-investigations and claims-operations leaders configure capacity and consume portfolio results. Investigators use the case queue. Analysts and model-risk reviewers inspect validation, lineage, and controls. Executives receive bounded business scenarios rather than unsupported savings claims.

### What is the core action?

Choose the next claim for qualified human review under a fixed capacity, while showing why it was selected and which assumptions support the ranking.

### What is the moat in a real deployment?

Not the classifier alone. The defensible advantage would come from workflow integration, mature feedback data, entity networks, calibrated carrier-specific economics, monitoring, and accumulated operating knowledge.

## Honest limitations answer

> ClaimForge demonstrates an unusually complete operating architecture and meaningful historical benchmark evidence, but it has not been tested on modern carrier data. The fraud dataset is from 1994–1996, COIL is a policy-ownership task, scenario dollars depend on assumptions, and the security controls are self-authored automation. A governed modern-data shadow pilot is required before making production, fairness, security-assurance, or ROI claims.

## Portfolio link message

> ClaimForge is an end-to-end insurance decision prototype focused on investigator capacity, case execution, evidence controls, and honest public validation. The final historical fraud holdout reached 0.783 AUC and 2.68× top-decile lift after removing a calendar leak, a provider-level benchmark reached 0.958 AUC on unseen providers, and the official COIL benchmark reached 120 of 238 policy owners at the original top-800 cut. The repository includes a live demo, API, Docker, tests, evidence matrix, and explicit limitations.
