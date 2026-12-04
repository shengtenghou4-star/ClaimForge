# Seven-Minute Demo Script

The demo should prove that ClaimForge is an operating decision system with honest evidence boundaries—not a notebook and not a supposedly carrier-proven product.

## 0:00–0:45 — Frame the operating problem

Say:

> A fraud team has more incoming claims than it can investigate. The useful question is not whether a model predicts fraud in isolation. The useful question is which claims should receive qualified human review first, under a hard staffing limit, and which assumptions drive that choice.

Open the command center.

## 0:45–1:30 — Separate the evidence layers

Show the public evidence summary:

- synthetic data demonstrates the full workflow;
- historical FraudOracle data tests fraud ranking across 1994–1996;
- COIL 2000 tests policy-ownership ranking, not fraud;
- none of these sources proves current carrier performance.

Say:

> I deliberately separate operating demonstration, historical fraud evidence, and cross-task pipeline evidence so one result is not asked to prove something it cannot.

## 1:30–2:30 — Show the Investigation Queue

Change:

- review capacity;
- review cost;
- assumed recovery rate.

Explain:

```text
expected net value
= claim amount × estimated fraud probability × assumed recovery rate
− assumed investigation cost
```

Say:

> These are generated claim amounts and explicit assumptions. The screen is a sensitivity-analysis tool, not a validated insurer savings forecast.

Open several reason codes. Explain that they support human review and do not claim causal explanation or automatic denial.

## 2:30–3:20 — Show case operations

Create or open a case and show:

- assignment, priority, due date, and status;
- notes and guarded transitions;
- evidence snapshot and model version;
- before/after audit events;
- disposition and recovery fields;
- conservative feedback eligibility.

Say:

> The model recommendation becomes a traceable work item. Ambiguous closure is not silently converted into training truth.

## 3:20–4:20 — Show historical fraud evidence

Open the evidence page.

Show:

- 1994→1995 ROC-AUC 0.739 and top-10% lift 2.26×;
- 1994–1995→1996 ROC-AUC 0.757 and lift 2.11×;
- the label-block chart, then gradient boosting without calendar fields: ROC-AUC 0.783 and 57 fraud labels in 408 reviews;
- on the provider benchmark, ROC-AUC 0.958 and 112 of 152 in the top 10%, next to 0.944 for ranking by reimbursement alone;
- random expectation of about 21 fraud labels in 408 reviews;
- balanced logistic at 30;
- Extra Trees at 45;
- perfect-ordering upper bound of 213.

Say:

> The model is materially better than random and the transparent baseline, but far from the theoretical ceiling. The data is three decades old, so I call this historical ranking evidence—not modern validation or state of the art.

## 4:20–5:00 — Show COIL 2000 context

Show the official 800-customer comparison:

- official linear benchmark: 118 policy owners;
- ClaimForge balanced logistic: 120 of 238;
- competition winner: 121.

Say:

> This is the strongest directly comparable external result, but the target is caravan-policy ownership. It validates the ranking pipeline on another insurance task, not fraud detection.

## 5:00–5:45 — Show diagnostics

Show:

- bootstrap intervals;
- PR-AUC and calibration;
- five-seed standard deviation 0.0021;
- 20% simulated missingness AUC 0.710;
- drift and subgroup diagnostics.

Say:

> Robustness is specific to the tested perturbations. Random cell masking is not a substitute for real operational missingness, and subgroup diagnostics are not fairness approval.

## 5:45–6:30 — Show automated controls and engineering

Open:

- the FastAPI `/docs` surface;
- `docs/EVIDENCE_CLAIMS.md`;
- `artifacts/security_controls/control_report.md`;
- the CI workflows;
- model checksum and evidence controls.

Say:

> The security lane is self-authored automation that executes separately from ordinary CI and can block release. It is not a third-party audit or assurance opinion. Evidence uses append-only constraints and SHA-256 verification inside the demonstrated architecture; it is not globally tamper-proof storage.

## 6:30–7:00 — Close honestly

Say:

> ClaimForge demonstrates a complete insurance decision workflow, meaningful historical ranking evidence, directly comparable cross-task performance, and disciplined engineering. It does not prove current carrier lift, ROI, fairness, or enterprise security. The next decisive step is a governed shadow pilot on modern de-identified claims with actual costs, recoveries, mature outcomes, and current rules as the baseline.

End on the evidence page or the live demo, depending on the audience.
