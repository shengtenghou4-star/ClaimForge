# Public Evidence and Validation Suite

ClaimForge separates four questions that are often blurred together:

1. Can fixed models rank future fraud labels in one historical motor-claims dataset?
2. Is that ranking stable across available years, seeds, simulated missingness, and observed segments?
3. How much better is it than transparent internal baselines and random ordering?
4. Does the evaluation pipeline transfer to a different real insurance task?

The evidence comes from two public datasets and reproducible GitHub Actions. It is benchmark evidence—not a carrier pilot, production approval, fairness finding, validated savings, or a state-of-the-art claim.

## 1. Historical motor-claims fraud ranking

### Data and provenance

- Public release: FraudOracle / `carclaims`
- Rows: **15,420**
- Fraud labels: **923**
- Data years: **1994–1996**
- DOI: `10.6084/m9.figshare.24994233.v1`
- Declared license: **CC BY 4.0**
- SHA-256: `8b6aa59764ef4f8b058598d3e8f325ef3623f52f4b1cd4ef946baebb5ccfa9a6`

`PolicyNumber` is removed. `Year` defines the holdouts and is never a model feature. Model specifications and capacity cuts are fixed before each test-label evaluation; no resampling or test-set hyperparameter tuning is used.

The gradient-boosting specification was chosen on 1994–1995 chronological folds and frozen before the 1996 holdout was scored. For that model 1995 is a development year; only 1996 is an untouched holdout.

The dataset is roughly three decades old. Chronological evaluation on it tests historical temporal generalization over a short 1994–1996 window. It cannot demonstrate transfer to current fraud tactics, digital claims workflows, another insurer, or another jurisdiction.

### Expanding-window results

| Train | Test | Model | ROC-AUC | 95% bootstrap CI | PR-AUC | Top-10% capture | Lift vs random |
|---|---:|---|---:|---:|---:|---:|---:|
| 1994 | 1995 | Extra Trees | 0.739 | 0.715–0.761 | 0.112 | 22.6% | 2.26× |
| 1994–1995 | 1996 | Extra Trees | 0.757 | 0.729–0.784 | 0.117 | 21.1% | 2.11× |
| 1994 | 1995 (development year) | Gradient boosting, no calendar fields | 0.819 | 0.801–0.836 | 0.204 | 31.9% | 3.19× |
| 1994–1995 | 1996 | Gradient boosting, no calendar fields | 0.783 | 0.763–0.807 | 0.157 | 26.8% | 2.68× |

The Extra Trees 1996 row means **45 fraud labels among the 408 highest-ranked claims**, versus about 21 under random ordering. The gradient-boosting 1996 row means **57**.

### Baseline context on the 1996 holdout

The 1996 test set contains 213 fraud labels among 4,083 claims, a 5.22% prevalence.

| Ordering | ROC-AUC | PR-AUC | Fraud found in 408 reviews | Capture | Lift |
|---|---:|---:|---:|---:|---:|
| Random expectation | 0.500 | 0.052 | about 21 | 10.0% | 1.00× |
| Balanced logistic | 0.739 | 0.096 | 30 | 14.1% | 1.41× |
| Extra Trees | 0.757 | 0.117 | 45 | 21.1% | 2.11× |
| Gradient boosting, no calendar fields | 0.783 | 0.157 | 57 | 26.8% | 2.68× |
| Perfect-ordering upper bound | 1.000 | 1.000 | 213 | 100% | 10.00× |

This table gives the 2.11× and 2.68× lifts a proper scale. Both are materially better than random and the transparent logistic baseline, but far from the theoretical ceiling. ClaimForge therefore presents them as useful historical ranking evidence, **not a state-of-the-art claim** or an algorithmic breakthrough.

A paired bootstrap on the 1996 holdout (1,000 resamples, both models scored on the same rows) puts the gradient-boosting gain over Extra Trees at **+0.026 ROC-AUC**, 95% interval +0.011 to +0.041, and **+12 fraud labels** in 408 reviews, interval +1 to +20. About 2% of resamples showed no gain in fraud labels found.

### Label coverage and calendar fields

Fraud labels per claims, by accident month:

| Month | 1994 | 1995 | 1996 |
|---|---:|---:|---:|
| Jan | 48 / 608 | 39 / 479 | 0 / 324 |
| Feb | 36 / 528 | 45 / 446 | 1 / 292 |
| Mar | 56 / 584 | 45 / 486 | 1 / 290 |
| Apr | 47 / 533 | 10 / 409 | 23 / 338 |
| May | 52 / 569 | 1 / 400 | 41 / 398 |
| Jun | 47 / 543 | 1 / 400 | 32 / 378 |
| Jul | 32 / 495 | 0 / 397 | 28 / 365 |
| Aug | 56 / 470 | 1 / 342 | 27 / 315 |
| Sep | 9 / 441 | 39 / 422 | 28 / 377 |
| Oct | 1 / 447 | 50 / 493 | 19 / 365 |
| Nov | 8 / 453 | 26 / 441 | 12 / 307 |
| Dec | 17 / 471 | 44 / 480 | 1 / 334 |

Labels arrive in multi-month blocks that move from year to year. Monthly label rates are negatively correlated between consecutive years: −0.57 for 1994 against 1995 and −0.78 for 1995 against 1996. That rules out a season. The public file does not say why; batch recording of investigation outcomes would produce this shape.

The suite calls a month *label-quiet* when its fraud-label rate is below one quarter of that year's overall rate. That flags October 1994, May–August 1995, and January–March plus December 1996.

Six fields describe calendar position: `Month`, `WeekOfMonth`, `DayOfWeek`, `DayOfWeekClaimed`, `MonthClaimed`, and `WeekOfMonthClaimed`. Inside the training years they predict the label well, because they identify the blocks. In the next year the blocks sit elsewhere, so the same fields point the queue at the wrong months.

Attribution on the 1996 holdout, where the label-quiet months hold 3 fraud labels in 1,240 claims:

| Model | ROC-AUC | Fraud found in 408 | Top-408 slots in label-quiet months | ROC-AUC inside label-active months |
|---|---:|---:|---:|---:|
| Extra Trees, calendar fields kept | 0.757 | 45 | 189 | 0.786 |
| Gradient boosting, calendar fields kept | 0.758 | 48 | 191 | 0.795 |
| Gradient boosting, no calendar fields | 0.783 | 57 | 136 | 0.791 |

A model that cannot see the calendar would be expected to place about 124 of 408 slots in those months. Inside label-active months the three models rank about equally. The improvement comes from removing a spurious time dependence, not from additional fraud signal. The last column is descriptive: the quiet months were identified from holdout labels, so it is not an untouched test result.

Two consequences:

- About 30% of the 1996 holdout is effectively unlabeled. Every feature-only model is scored against those rows as if each claim were confirmed legitimate, which caps achievable ROC-AUC and lift on this file.
- Random-split scores on this dataset are inflated whenever the model can tell when a claim happened. The same gradient-boosting learner on five random 70/30 splits:

| Fields given to the model | ROC-AUC (range over splits) | Top-10% lift |
|---|---:|---:|
| No `Year`, no calendar fields | 0.826 (0.821–0.832) | 3.50× |
| `Year` and the six calendar fields kept | 0.839 (0.833–0.849) | 3.88× |
| The first row's fields plus one year-month label | 0.876 (0.872–0.881) | 4.44× |
| For comparison: forward test, 1994–1995 → 1996 | 0.783 | 2.68× |

The first row has no label-block leak, but its training and test rows come from the same years, so it is a same-distribution figure and not a forward-looking test. The third row adds a single field naming the claim's year-month, and that alone raises ROC-AUC by 0.05. In these experiments ROC-AUC reached 0.85 only when the model could tell which year-month a claim belonged to. The random-split rows are a methodology diagnostic, not ClaimForge results.

Published studies often use different random splits, resampling, feature treatment, or datasets. Their headline scores are not treated as directly comparable to this chronological holdout.

### Review budgets and the signal ceiling

Gradient boosting without calendar fields on the 1996 holdout, at different review budgets:

| Review budget | Claims reviewed | Fraud found | Share of all fraud labels | Lift vs random |
|---:|---:|---:|---:|---:|
| 1% | 41 | 10 | 4.7% | 4.68× |
| 2% | 82 | 17 | 8.0% | 3.97× |
| 5% | 204 | 32 | 15.0% | 3.01× |
| 7% | 286 | 46 | 21.6% | 3.08× |
| 10% | 408 | 57 | 26.8% | 2.68× |
| 20% | 817 | 96 | 45.1% | 2.25× |
| 30% | 1,225 | 133 | 62.4% | 2.08× |
| 40% | 1,633 | 184 | 86.4% | 2.16× |
| 50% | 2,042 | 207 | 97.2% | 1.94× |

Yield is at least three times random up to a 7% budget and falls below that at 10%. The higher-scored half of the holdout holds 207 of the 213 fraud labels; the lower-scored half holds 6. In the 1995 development year the split was 291 and 10.

The second table asks how much more the fields could give. *Same-year* figures come from five-fold cross-validation inside one year, repeated three times: the model sees that year's own labels and faces no drift, so the figures bound what a forward-looking model could reach from these fields. The *high-risk segment* is claims where the policy holder is at fault and the base policy is not liability-only. It holds 44–46% of claims and 92% of fraud labels in every year. The last two columns rank only inside that segment, in months that carry labels, where 14–17% of claims are labeled fraud.

| Year | Top-10% lift, same-year ceiling | Top-10% lift, forward | ROC-AUC inside segment, same-year | ROC-AUC inside segment, forward |
|---|---:|---:|---:|---:|
| 1994 | 3.75× | — | 0.655 | — |
| 1995 | 3.15× | 3.19× | 0.576 | 0.583 |
| 1996 | 3.07× | 2.68× | 0.553 | 0.516 |

Three conclusions:

- Nearly all of the ranking skill is recognition of the high-risk segment. Inside it the remaining fields separate fraud from non-fraud weakly in 1994 and barely at all in 1996, even when the model is given the same year's labels.
- A 3× top-decile lift on 1996 is not supported. The same-year ceiling is 3.07× and the forward result is 2.68×, which is 87% of that ceiling.
- What the fields do support is a narrow high-yield queue (three to four times random within a 2–7% budget) and a low-risk half that can be set aside with about 3% of fraud labels in it.

Same-year figures are a ceiling diagnostic. They use the holdout year's labels and are not forward-looking results.

### Random-seed stability

Five fixed Extra Trees runs used seeds `11, 23, 42, 71, 101`:

- mean ROC-AUC: **0.7566**;
- standard deviation: **0.0021**;
- range: **0.7548–0.7604**;
- top-10% lift range: **2.11×–2.35×**.

The ranking result is not dependent on one lucky seed under the tested model specification. The gradient-boosting specification has no random component, so repeated seeds return identical scores.

### Simulated missing-data stress

A fixed trained model was evaluated after randomly masking feature cells in the 1996 holdout. The imputation pipeline was unchanged.

| Missing cells | ROC-AUC | Top-10% lift |
|---:|---:|---:|
| 0% | 0.757 | 2.11× |
| 5% | 0.750 | 2.35× |
| 10% | 0.741 | 2.16× |
| 20% | 0.710 | 2.07× |

The gradient-boosting model passes missing cells to the learner instead of imputing them:

| Missing cells | ROC-AUC | Top-10% lift |
|---:|---:|---:|
| 0% | 0.783 | 2.68× |
| 5% | 0.781 | 2.68× |
| 10% | 0.774 | 2.54× |
| 20% | 0.747 | 2.07× |

The non-monotonic queue values reflect finite-sample ranking changes. The useful conclusion is limited: the top-decile queue stayed above 2× random yield under this random-cell masking experiment. Real operational missingness may be structured, informative, and more damaging.

### Calibration and drift

On the 1996 holdout, Extra Trees produced:

- Brier score: **0.061**;
- ten-bin expected calibration error: **0.064**;
- score population stability index versus training: **0.095**.

The gradient-boosting model produced Brier **0.046**, calibration error **0.017**, and score stability index **0.006**.

Ranking and probability quality are reported separately because a model can order claims reasonably while assigning unreliable absolute probabilities.

### Subgroup diagnostics

The suite reports descriptive results for `Sex`, `AccidentArea`, `AgentType`, `Fault`, and `BasePolicy` at one global top-10% queue cut. The historical `Liability` segment, for example, is poorly ranked.

The gradient-boosting queue is more concentrated: at the same cut it selects 31.9% of `All Perils` claims, 2.9% of `Collision` claims, and no `Liability` claims.

These tables are diagnostics, not fairness or legal certification. The groups are incomplete, samples differ, the dataset is old, and several variables may encode historical structural effects.

## 2. UCI COIL 2000 cross-task benchmark

### What it tests

COIL 2000 is a real insurance business dataset with an official holdout:

- Task: rank customers likely to own a caravan insurance policy;
- Training rows: **5,822**;
- Official test rows: **4,000**;
- Features: **85**;
- Positive test labels: **238**;
- DOI: `10.24432/C5630S`;
- License: **CC BY 4.0**;
- Archive SHA-256: `f5b5b1be439e0d8a058628d5a06e2851300dfa5be5fae968403907fb2e770720`.

Its target is **policy ownership—not fraud**. COIL 2000 tests cross-task portability of imbalanced ranking and fixed-capacity evaluation. It does not independently validate fraud detection.

### Model diagnostics

| Model role | Model | ROC-AUC | 95% bootstrap CI | PR-AUC | Top-10% capture | Top-10% lift |
|---|---|---:|---:|---:|---:|---:|
| Ranking leader among the two fixed models | Balanced logistic | 0.718 | 0.688–0.752 | 0.147 | 28.6% | 2.86× |
| Calibration leader among the two fixed models | Extra Trees | 0.700 | 0.667–0.733 | 0.148 | 25.6% | 2.56× |

Extra Trees has better probability quality: Brier **0.075** and ten-bin calibration error **0.067**, versus 0.194 and 0.324 for balanced logistic. This reinforces that queue ordering and probability-sensitive economics may require different model choices or a separately calibrated policy.

The phrase “leader” is descriptive. Both model specifications were fixed, but comparing them on the public holdout is not equivalent to confirming a selected champion on a new untouched dataset.

### Direct comparison with the original challenge

The CoIL Challenge scored how many actual policy owners appeared in a submitted list of **800 customers** from the same official 4,000-customer test set. The organizer report gives:

| 800-customer selection | Policy owners found |
|---|---:|
| Random selection reported by organizers | 42 |
| k-nearest-neighbor benchmark | 94 |
| naive Bayes benchmark | 102 |
| neural-network benchmark | 105 |
| official linear benchmark | 118 |
| **ClaimForge balanced logistic** | **120 of 238** |
| Official competition winner | 121 |

ClaimForge is one policy owner below the competition winner and two above the official linear benchmark at the original scoring capacity. This is the strongest directly comparable external context in the repository. It supports the quality of the general ranking pipeline; it remains unrelated to fraud performance.

Official sources:

- UCI Insurance Company Benchmark, DOI `10.24432/C5630S`;
- P. van der Putten, M. de Ruiter, and M. van Someren, *CoIL Challenge 2000 Tasks and Results: Predicting and Explaining Caravan Policy Ownership*.

## 3. Economics boundary

The public fraud dataset has no trustworthy investigation cost, recovery amount, or payment field suitable for a business-value claim. COIL is a marketing task. Consequently, neither public benchmark supports dollar savings.

ClaimForge's dollar outputs come from generated claim amounts and outcomes plus explicit parameters such as an $85 review cost and 55% recovery rate. They are **assumption-driven sensitivity analysis**, documented in [Economic Assumptions](ECONOMIC_ASSUMPTIONS.md).

## 4. Security and evidence boundary

Release controls execute in a workflow separate from ordinary CI, but they are self-authored automated checks. They are not external assurance. Evidence storage uses append-only database triggers, conflict rejection, and SHA-256 verification within the demonstrated architecture; it is not globally tamper-proof or cryptographically signed provenance.

See [Evidence Claims Matrix](EVIDENCE_CLAIMS.md) and [Automated Security Control Lane](INDEPENDENT_AUDIT_AGENT.md).

## Reproduce

```bash
python scripts/run_validation_suite.py \
  --output-dir artifacts/validation_suite \
  --bootstrap-repetitions 200
python scripts/validate_public_claims.py
```

To run the motor-claims benchmark from a local copy without network access, pass the file. It is accepted only if its SHA-256 matches the digest above:

```bash
python scripts/run_external_benchmark.py \
  --dataset-path path/to/fraud_oracle.csv \
  --output-dir artifacts/external_benchmark
```

The `Expanded Validation Suite` workflow preserves:

- `validation_results.json`;
- `validation_report.md`;
- motor holdout predictions;
- COIL holdout predictions;
- the exact Python environment.

A compact locked result summary is stored in `docs/evidence/validation_suite_summary.json`. Its `local_additions` entry lists the blocks that were computed locally and have not yet been regenerated by the workflow.

## What remains unproven

- current performance on a modern carrier portfolio;
- transfer across insurers, products, jurisdictions, and investigation policies;
- superiority to published methods under a common modern benchmark protocol;
- unbiased labels under selective investigation;
- production privacy, security, fairness, legal, and actuarial approval;
- real recoveries, reserves, ROI, or dollar savings.

Those claims require approved carrier data and a governed shadow or live pilot. Public evidence materially strengthens reproducibility and benchmark context without erasing that boundary.
