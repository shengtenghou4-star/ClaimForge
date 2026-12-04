# ClaimForge Evidence Claims Matrix

This document states what each artifact establishes and where the evidence stops. It is the wording contract for the README, public site, recruiter material, and interview answers.

| Evidence source | Defensible conclusion | Not established |
|---|---|---|
| Reproducible synthetic portfolio and operating workflow | ClaimForge implements an end-to-end path from intake and scoring through queueing, case operations, evidence controls, feedback, reporting, API, UI, Docker, and CI. | Current carrier fraud performance, real recoveries, or live operational effectiveness. |
| FraudOracle motor claims, 1994–1996 | The fixed models contain historical chronological fraud-ranking signal; Extra Trees reached ROC-AUC 0.739 and 0.757 on two future-year tests, with 2.26× and 2.11× top-decile lift. Gradient boosting without the six calendar-position fields, chosen on 1994–1995 and scored on 1996 once, reached ROC-AUC 0.783 and 2.68× lift. | Modern fraud transfer, cross-carrier validity, causal value, fairness approval, or state-of-the-art fraud detection. |
| Medicare-style provider claims, one benefit year | Gradient boosting on 70 label-free provider features (no patient sex or race), fixed on development providers and scored on 1,623 unseen providers, reached ROC-AUC 0.958 and 7.38× top-decile lift (112 of 152 fraud-labelled providers in 162 reviews); within-band ROC-AUC 0.808 against 0.652 for ranking by total reimbursement. The holdout has been scored twice, the second time after a policy change. | Performance on a future period, the meaning of the undocumented labels, claim-level detection, real recoveries, or carrier performance. |
| FraudOracle label coverage by year and month | Fraud labels cluster in multi-month blocks that move between years; calendar-position fields act as a proxy for those blocks, and removing them accounts for the 1996 gain. | Why the labels cluster, how many unlabeled frauds sit in label-quiet months, or that any model would rank better on fully labeled data. |
| UCI COIL 2000 official holdout | The same imbalanced-ranking and capacity-evaluation discipline transfers to a second real insurance business task. At the challenge's 800-customer capacity, balanced logistic found 120 of 238 policy owners. | Fraud detection. COIL 2000 is not a fraud dataset; its target is caravan-policy ownership. |
| Synthetic investigation economics | The system can rank by expected recovery less review cost and expose sensitivity to capacity, cost, and recovery assumptions. | Validated ROI, savings, recoveries, or reserve adequacy at an insurer. |
| Automated security control lane | Self-authored automated controls separately execute static scanning, dependency scanning, adversarial runtime tests, and release-blocking checks. | A third-party audit, independent assurance opinion, penetration test, SOC report, or enterprise security certification. |
| Evidence and model integrity controls | Append-only SQLite triggers, conflicting-write rejection, SHA-256 checks, and checksum-gated model loading are implemented and tested. | Globally immutable or cryptographically signed provenance, durable multi-node storage, or resistance to every privileged infrastructure threat. |

## Benchmark context

The final 1996 fraud holdout contains 213 fraud labels among 4,083 claims, a 5.22% prevalence. At a top-10% review capacity:

| Ordering | ROC-AUC | PR-AUC | Fraud found | Capture | Lift |
|---|---:|---:|---:|---:|---:|
| Random expectation | 0.500 | 0.052 | about 21 | 10.0% | 1.00× |
| Balanced logistic | 0.739 | 0.096 | 30 | 14.1% | 1.41× |
| Extra Trees | 0.757 | 0.117 | 45 | 21.1% | 2.11× |
| Gradient boosting, no calendar fields | 0.783 | 0.157 | 57 | 26.8% | 2.68× |
| Perfect ordering upper bound | 1.000 | 1.000 | 213 | 100% | 10.00× |

Both tree results are useful operational ranking evidence, but the distance from the theoretical upper bound is substantial. The project does not present 2.11× or 2.68× lift as an algorithmic breakthrough. The step from 45 to 57 comes from no longer spending queue slots on months that carry almost no labels; inside months that do carry labels the models rank about equally.

## COIL 2000 official comparison

The original challenge scored the number of actual caravan-policy owners in a submitted list of 800 customers from the official 4,000-row test set. The official report lists random selection at 42, k-nearest neighbors at 94, naive Bayes at 102, neural networks at 105, a linear benchmark at 118, and the winning entry at 121. ClaimForge's fixed balanced-logistic pipeline finds **120 of 238** policy owners at the same 800-customer capacity.

That is a strong directly comparable pipeline benchmark—one owner below the 2000 competition winner—but it remains a marketing propensity task, not fraud validation. Source: the official CoIL Challenge 2000 tasks-and-results report and UCI dataset DOI `10.24432/C5630S`.

## Language rules

Use these phrases:

- “historical public-data fraud-ranking evidence”;
- “chosen on 1994–1995 and scored on 1996 once” for the gradient-boosting result;
- “label-quiet months” for months with almost no fraud labels, without asserting a cause;
- “cross-task insurance benchmark” for COIL 2000;
- “assumption-driven sensitivity analysis” for dollar outputs;
- “self-authored automated security controls” for the separate control workflow;
- “append-only constraints and integrity verification” for stored evidence;
- “production-oriented prototype” for the overall system.

Do not imply modern carrier validation, third-party assurance, absolute immutability, validated savings, fairness certification, or production certification.
