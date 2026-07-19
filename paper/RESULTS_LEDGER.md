# ClaimForge paper results ledger

This ledger separates machine-verified results from provisional interpretations. It is not manuscript prose. Values may enter the paper only when their generating workflow and evidence status are recorded here.

## Current central finding

The strongest apparent FraudOracle performance depends heavily on the timing-uncertain `Fault` field. Under the conservative intake-only boundary, discrimination is moderate. The same approximate discrimination level reproduces on a separately structured fraud-target demonstration dataset, while fixed-budget ranking remains operationally useful.

The emerging contribution is therefore **timing-aware, budget-constrained evaluation under shift**, not a claim of state-of-the-art fraud classification.

## Evidence hierarchy

1. **Primary historical confirmation:** FraudOracle, train 1994–1995, test 1996, strict intake-only features, model selected using 1994→1995 average precision.
2. **Prespecified-after-audit external fraud-target replication:** Minitab demonstration data, train/selection in 2023, test in 2024, strict intake-only features.
3. **Exploratory timing and uncertainty analysis:** suspect-field ablations, half-year rolling windows, paired bootstrap comparisons, prospective calibration, and subgroup intervals.
4. **Secondary cross-task evidence:** COIL 2000 policy-ownership ranking.
5. **Synthetic cross-dataset evidence:** Vehicle Claims repair/auditing benchmark.
6. **Economic evidence:** illustrative or semi-synthetic sensitivity analysis only.

## Verified FraudOracle confirmation results

Source: successful `ClaimForge Paper Experiments` workflow artifact generated from the paper branch before post-holdout extensions.

### Design

- Selection: train 1994, evaluate 1995.
- Selected model: XGBoost by average precision.
- Confirmation: refit on 1994–1995, evaluate 1996.
- Primary feature set: 27 strict intake-oriented features.
- Confirmation rows: 4,083.
- Confirmation positives: 213 (5.22%).

### Primary XGBoost result

| Metric | Result |
|---|---:|
| ROC-AUC | 0.6402 |
| 95% bootstrap CI | 0.6069–0.6719 |
| Average precision | 0.1020 |
| 95% bootstrap CI | 0.0769–0.1349 |
| Top-1% lift | 4.675× |
| Top-5% lift | 1.597× |
| Top-10% lift | 1.550× |
| Top-20% lift | 1.314× |
| Top-10% frauds found | 33 of 213 |

### Model-selection uncertainty

The 1995 average-precision differences were small: XGBoost 0.0795, logistic regression 0.0784, random forest 0.0779, LightGBM 0.0758, and Extra Trees 0.0753. The paper must not imply a decisive algorithmic victory. Paired confirmation intervals are generated separately.

### Strict-feature robustness

- Five XGBoost seeds: ROC-AUC 0.6288–0.6402; Top-10% lift 1.269–1.550.
- At 20% MCAR missingness across repeated masks, ROC-AUC was approximately 0.595–0.624 and Top-10% lift 1.081–1.691.
- Numeric feature shifts up to one training standard deviation did not materially change ROC-AUC, although average precision declined at the largest shift.
- Raw class-weighted probabilities were poorly calibrated; calibration is treated as a separate temporal problem.

## Feature-timing sensitivity

### XGBoost confirmation ablation

| Feature boundary | Features | ROC-AUC | Average precision | Top-10% lift |
|---|---:|---:|---:|---:|
| Strict intake-only | 27 | 0.6402 | 0.1020 | 1.550× |
| Add `Fault`, retain post-intake exclusions | 28 | 0.7701 | 0.1445 | 2.161× |
| All non-identifier features | 30 | 0.7671 | 0.1423 | 1.691× |

Adding `Fault` raises ROC-AUC by approximately 0.130. Adding `RepNumber` and `NumberOfSuppliments` on top does not improve the result. This isolates `Fault` as the dominant timing-sensitive field rather than a generic benefit from using more columns.

Across 1994–1996, fraud prevalence is approximately 7.9% when `Fault = Policy Holder` and 0.9% when `Fault = Third Party`. Public descriptions identify the responsible party but do not establish whether the field is available and stable at initial investigation referral. It remains excluded from the primary analysis.

## Verified external fraud-target replication

Source: successful `Prespecified Minitab Fraud Replication` workflow. The protocol was committed after metadata audit but before predictive fitting.

### Evidence boundary

- Provider: Minitab Data Set Library.
- 12,002 rows and 29 columns.
- The provider presents the file as a demonstration dataset.
- Original carrier, sampling process, and generation process are undocumented.
- This is an external fraud-target replication, not real-carrier validation.

### Strict intake-only external test

- Selected model: LightGBM using the 2023 selection window.
- Test period: calendar year 2024.
- Test rows: 5,897.
- Test positives: 1,474 (25.00%).

| Metric | Result |
|---|---:|
| ROC-AUC | 0.6452 |
| Average precision | 0.4200 |
| Top-1% lift | 4.001× |
| Top-5% lift | 2.672× |
| Top-10% lift | 1.865× |
| Top-20% lift | 1.483× |
| Top-10% positives found | 275 of 1,474 |

Five LightGBM seeds produced ROC-AUC 0.6422–0.6465, average precision 0.4154–0.4220, and Top-10% lift 1.858–1.946.

### External timing sensitivity

Adding reported claim amounts, liability assessment, form defects, or processing duration did not improve the strict intake result. Removing demographic and socioeconomic variables reduced ROC-AUC to 0.5186, which requires careful interpretation and subgroup analysis rather than a recommendation to use protected or proxy features.

### External calibration

Out-of-time sigmoid calibration preserved ranking while improving:

- Brier score: 0.2014 → 0.1708;
- equal-width ECE: 0.1431 → 0.0410;
- equal-mass ECE: 0.1429 → 0.0311.

Isotonic calibration achieved lower apparent ECE but slightly degraded ranking, consistent with stepwise ties and transfer instability.

## Budget-sensitive versus amount-aware decisions

The evidence supports a trade-off, not universal dominance.

- Probability ranking maximizes the number of likely fraud cases found at a fixed capacity.
- Amount-aware expected-value ranking often captures more claim value while finding fewer fraud cases.
- In FraudOracle the amount distribution is simulated.
- In the Minitab replication `total_claim` is supplied by the demonstration dataset but the dataset provenance is undocumented.
- No result may be called realized savings, ROI, or carrier economic value.

The likely final terminology is **budget-constrained** or **budget-sensitive** rather than an unqualified `cost-sensitive` claim.

## Manuscript contribution candidates

1. A reproducible demonstration that feature-availability assumptions can dominate reported fraud-model performance.
2. Conservative intake-only discrimination of roughly 0.64 ROC-AUC reproduced across two differently structured fraud-target datasets, with useful but capacity-dependent lift.
3. Evidence that temporal probability calibration is a separate requirement from ranking quality; sigmoid recalibration can materially improve probability reliability without changing queue order.
4. Explicit separation of three objectives that are often conflated: discrimination, fraud-count yield, and amount-weighted economic value.
5. A complete auditable evaluation protocol covering temporal splits, fixed budgets, uncertainty, missingness, drift, calibration, subgroup diagnostics, and evidence boundaries.

## Claims currently prohibited

- state-of-the-art fraud detection;
- modern carrier generalization;
- real financial savings or ROI;
- fairness or legal compliance;
- `Fault` as a valid intake feature without additional provenance;
- COIL 2000 as external fraud validation;
- Minitab as real-carrier validation;
- superiority of XGBoost over every baseline without paired uncertainty support.

## Provisional title direction

The current evidence better supports:

> **Timing-Aware and Budget-Constrained Fraud Investigation Triage under Temporal Shift, Missing Data, and External Dataset Shift**

The original `cost-sensitive` title remains available only if the final manuscript states clearly that monetary analyses are illustrative and separates value capture from fraud-count yield.
