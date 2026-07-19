# Expanded External Validation Suite

ClaimForge now separates three questions that are often blurred together:

1. **Can the model rank future motor-claim fraud labels?**
2. **Is that ranking stable when time, random seed, missing data, and portfolio segments change?**
3. **Does the underlying ranking discipline transfer to a separately published insurance business problem?**

The answer is supported by two independently published public datasets and one reproducible GitHub Actions workflow. This remains benchmark evidence—not a carrier pilot, production certification, fairness approval, or dollar-savings proof.

## 1. Historical motor-claims fraud

### Data and provenance

- Public release: FraudOracle / `carclaims`
- Rows: **15,420**
- Fraud labels: **923**
- Years: **1994–1996**
- DOI: `10.6084/m9.figshare.24994233.v1`
- License: **CC BY 4.0**
- SHA-256: `8b6aa59764ef4f8b058598d3e8f325ef3623f52f4b1cd4ef946baebb5ccfa9a6`

`PolicyNumber` is removed. `Year` defines the holdout and is never used as a model feature. Models are fixed before test-label evaluation; no resampling or test-set tuning is used.

### Expanding-window results

| Train | Test | Model | ROC-AUC | 95% bootstrap CI | PR-AUC | Top-10% capture | Lift vs random |
|---|---:|---|---:|---:|---:|---:|---:|
| 1994 | 1995 | Extra Trees | 0.739 | 0.715–0.761 | 0.112 | 22.6% | 2.26× |
| 1994–1995 | 1996 | Extra Trees | 0.757 | 0.729–0.784 | 0.117 | 21.1% | 2.11× |

The second row corresponds to **45 fraud labels found among the 408 highest-ranked claims**, compared with roughly 21 expected under random ordering.

### Random-seed stability

Five fixed Extra Trees runs used seeds `11, 23, 42, 71, 101`:

- mean ROC-AUC: **0.7566**;
- standard deviation: **0.0021**;
- range: **0.7548–0.7604**;
- top-10% lift range: **2.11×–2.35×**.

The main ranking result is therefore not dependent on one lucky random seed.

### Missing-data stress

A fixed trained model was evaluated after randomly masking feature cells in the 1996 holdout. The imputation pipeline was unchanged.

| Missing cells | ROC-AUC | Top-10% lift |
|---:|---:|---:|
| 0% | 0.757 | 2.11× |
| 5% | 0.750 | 2.35× |
| 10% | 0.741 | 2.16× |
| 20% | 0.710 | 2.07× |

The exact non-monotonic queue values reflect finite-sample ranking changes; the useful conclusion is that the top-decile queue remained above **2× random yield** even with 20% simulated missing cells. This is not a substitute for testing real operational missingness patterns.

### Calibration and drift

On the 1996 holdout, Extra Trees produced:

- Brier score: **0.061**;
- ten-bin expected calibration error: **0.064**;
- score population stability index versus training: **0.095**.

ClaimForge reports these alongside AUC because a model can rank well while assigning poor absolute probabilities.

### Subgroup diagnostics

The suite reports descriptive results for `Sex`, `AccidentArea`, `AgentType`, `Fault`, and `BasePolicy`, using one global top-10% queue cut. These tables expose materially different selection rates and within-group performance—for example, the historical `Liability` segment is poorly ranked—rather than hiding them behind one portfolio average.

These outputs are **diagnostics, not proof of fairness or legal compliance**. The dataset is old, the available groups are incomplete, sample sizes differ, and several variables may encode historical structural effects.

## 2. UCI COIL 2000 insurance benchmark

### Why add a second domain?

FraudOracle can test fraud ranking, but one dataset can still hide dataset-specific shortcuts. COIL 2000 supplies a separately published, real-world insurance business problem with an official held-out test set.

- Task: rank customers likely to own a caravan insurance policy;
- Training rows: **5,822**;
- Official test rows: **4,000**;
- Features: **85**;
- DOI: `10.24432/C5630S`;
- License: **CC BY 4.0**;
- Archive SHA-256: `f5b5b1be439e0d8a058628d5a06e2851300dfa5be5fae968403907fb2e770720`.

COIL 2000 does **not** independently validate fraud detection. It tests whether the same imbalanced-ranking and capacity-evaluation discipline transfers to another insurance decision.

### Results

| Model role | Model | ROC-AUC | 95% bootstrap CI | PR-AUC | Top-10% capture | Lift vs random |
|---|---|---:|---:|---:|---:|---:|
| Ranking champion | Balanced Logistic | 0.718 | 0.688–0.752 | 0.147 | 28.6% | 2.86× |
| Calibration champion | Extra Trees | 0.700 | 0.667–0.733 | 0.148 | 25.6% | 2.56× |

The two models illustrate why ClaimForge does not collapse governance into one metric:

- balanced logistic ranks the official holdout better;
- Extra Trees has substantially better probability quality, with Brier **0.075** and ten-bin calibration error **0.067**, versus 0.194 and 0.324 for the ranking champion.

A real operating policy should choose a champion according to its use: queue ordering, probability-sensitive economics, or a calibrated ensemble—not simply whichever model has the largest headline AUC.

## Reproduce

```bash
python scripts/run_validation_suite.py \
  --output-dir artifacts/validation_suite \
  --bootstrap-repetitions 200
```

The dedicated `Expanded Validation Suite` workflow validates the two data sources, test design, model gates, honesty boundaries, and output shape. It preserves:

- `validation_results.json`;
- `validation_report.md`;
- motor holdout predictions;
- COIL holdout predictions;
- the exact Python environment.

A compact immutable result summary is stored in `docs/evidence/validation_suite_summary.json`.

## What remains unproven

- current performance on a modern carrier portfolio;
- transfer across insurers, products, jurisdictions, and investigation policies;
- unbiased labels under selective investigation;
- production privacy, security, fairness, legal, and actuarial approval;
- recoveries or dollar savings.

Those claims require approved carrier data and a governed shadow or live pilot. Public validation materially strengthens the project, but it does not erase that boundary.
