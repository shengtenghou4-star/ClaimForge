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

The dataset is roughly three decades old. Chronological evaluation on it tests historical temporal generalization over a short 1994–1996 window. It cannot demonstrate transfer to current fraud tactics, digital claims workflows, another insurer, or another jurisdiction.

### Expanding-window results

| Train | Test | Model | ROC-AUC | 95% bootstrap CI | PR-AUC | Top-10% capture | Lift vs random |
|---|---:|---|---:|---:|---:|---:|---:|
| 1994 | 1995 | Extra Trees | 0.739 | 0.715–0.761 | 0.112 | 22.6% | 2.26× |
| 1994–1995 | 1996 | Extra Trees | 0.757 | 0.729–0.784 | 0.117 | 21.1% | 2.11× |

The final row means **45 fraud labels among the 408 highest-ranked claims**, versus about 21 under random ordering.

### Baseline context on the 1996 holdout

The 1996 test set contains 213 fraud labels among 4,083 claims, a 5.22% prevalence.

| Ordering | ROC-AUC | PR-AUC | Fraud found in 408 reviews | Capture | Lift |
|---|---:|---:|---:|---:|---:|
| Random expectation | 0.500 | 0.052 | about 21 | 10.0% | 1.00× |
| Balanced logistic | 0.739 | 0.096 | 30 | 14.1% | 1.41× |
| Extra Trees | 0.757 | 0.117 | 45 | 21.1% | 2.11× |
| Perfect-ordering upper bound | 1.000 | 1.000 | 213 | 100% | 10.00× |

This table gives the 2.11× lift a proper scale. It is materially better than random and the transparent logistic baseline, but far from the theoretical ceiling. ClaimForge therefore presents it as useful historical ranking evidence, **not a state-of-the-art claim** or an algorithmic breakthrough.

Published studies often use different random splits, resampling, feature treatment, or datasets. Their headline scores are not treated as directly comparable to this chronological holdout.

### Random-seed stability

Five fixed Extra Trees runs used seeds `11, 23, 42, 71, 101`:

- mean ROC-AUC: **0.7566**;
- standard deviation: **0.0021**;
- range: **0.7548–0.7604**;
- top-10% lift range: **2.11×–2.35×**.

The ranking result is not dependent on one lucky seed under the tested model specification.

### Simulated missing-data stress

A fixed trained model was evaluated after randomly masking feature cells in the 1996 holdout. The imputation pipeline was unchanged.

| Missing cells | ROC-AUC | Top-10% lift |
|---:|---:|---:|
| 0% | 0.757 | 2.11× |
| 5% | 0.750 | 2.35× |
| 10% | 0.741 | 2.16× |
| 20% | 0.710 | 2.07× |

The non-monotonic queue values reflect finite-sample ranking changes. The useful conclusion is limited: the top-decile queue stayed above 2× random yield under this random-cell masking experiment. Real operational missingness may be structured, informative, and more damaging.

### Calibration and drift

On the 1996 holdout, Extra Trees produced:

- Brier score: **0.061**;
- ten-bin expected calibration error: **0.064**;
- score population stability index versus training: **0.095**.

Ranking and probability quality are reported separately because a model can order claims reasonably while assigning unreliable absolute probabilities.

### Subgroup diagnostics

The suite reports descriptive results for `Sex`, `AccidentArea`, `AgentType`, `Fault`, and `BasePolicy` at one global top-10% queue cut. The historical `Liability` segment, for example, is poorly ranked.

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

The `Expanded Validation Suite` workflow preserves:

- `validation_results.json`;
- `validation_report.md`;
- motor holdout predictions;
- COIL holdout predictions;
- the exact Python environment.

A compact locked result summary is stored in `docs/evidence/validation_suite_summary.json`.

## What remains unproven

- current performance on a modern carrier portfolio;
- transfer across insurers, products, jurisdictions, and investigation policies;
- superiority to published methods under a common modern benchmark protocol;
- unbiased labels under selective investigation;
- production privacy, security, fairness, legal, and actuarial approval;
- real recoveries, reserves, ROI, or dollar savings.

Those claims require approved carrier data and a governed shadow or live pilot. Public evidence materially strengthens reproducibility and benchmark context without erasing that boundary.
