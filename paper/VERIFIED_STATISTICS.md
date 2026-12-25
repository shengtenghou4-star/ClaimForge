# Verified statistical results

This file records results produced by successful GitHub Actions runs on the frozen paper environment. It supplements `RESULTS_LEDGER.md` and contains no claims of production-carrier performance.

## Paired feature-timing inference

Comparison: XGBoost with `Fault` versus strict intake-only XGBoost on the same 4,083 claims from 1996. Intervals use 2,000 stratified paired bootstrap samples.

| Metric | Broad minus strict | 95% CI | Empirical two-sided p |
|---|---:|---:|---:|
| ROC-AUC | +0.1299 | +0.1159 to +0.1442 | 0.0010 |
| Average precision | +0.0425 | +0.0270 to +0.0574 | 0.0010 |
| Top-10% lift | +0.6108× | +0.3277× to +1.0336× | 0.0020 |

This is the strongest statistical result in the paper: the timing-uncertain field changes apparent performance far more than changing among the competitive tree-based algorithms.

## Strict-model permutation null

The strict XGBoost ranking was compared with 5,000 label permutations.

| Metric | Observed | Null mean | Null 95% interval | One-sided empirical p |
|---|---:|---:|---:|---:|
| ROC-AUC | 0.6402 | 0.4997 | 0.4592–0.5384 | 0.00020 |
| Average precision | 0.1020 | 0.0539 | 0.0471–0.0633 | 0.00020 |
| Top-10% lift | 1.5504× | 1.0033× | 0.6578×–1.4095× | 0.0090 |

The conservative model therefore contains statistically detectable signal, including at the operational queue cut, despite its moderate effect size.

## Paired confirmation-model comparisons

XGBoost was prespecified by the 1995 selection period. On 1996, its differences from the nonlinear tree ensembles were not statistically resolved.

| Comparison | ROC-AUC difference (95% CI) | AP difference (95% CI) | Top-10% lift difference (95% CI) |
|---|---:|---:|---:|
| XGBoost – LightGBM | +0.0003 (−0.0138, +0.0144) | +0.0053 (−0.0077, +0.0176) | −0.047× (−0.423, +0.282) |
| XGBoost – Extra Trees | +0.0011 (−0.0185, +0.0200) | +0.0162 (−0.0017, +0.0336) | −0.141× (−0.611, +0.282) |
| XGBoost – Random Forest | −0.0015 (−0.0196, +0.0161) | +0.0115 (−0.0072, +0.0282) | −0.235× (−0.658, +0.094) |
| XGBoost – Logistic Regression | +0.0215 (+0.0064, +0.0371) | +0.0235 (+0.0055, +0.0395) | +0.282× (−0.094, +0.658) |

The manuscript must frame model choice as secondary to evaluation design. XGBoost exceeds logistic regression on discrimination and average precision, but no evidence supports a broad claim that it dominates the tree ensembles or produces higher top-decile yield.

## Rolling half-year temporal stability

These analyses are post-confirmation diagnostics rather than a new untouched test. Each window trains on all earlier rows and tests on the next half-year.

### XGBoost

| Test period | ROC-AUC | Average precision | Top-10% lift |
|---|---:|---:|---:|
| 1995 H1 | 0.6647 | 0.0901 | 1.328× |
| 1995 H2 | 0.5276 | 0.0690 | 0.908× |
| 1996 H1 | 0.5947 | 0.0830 | 1.110× |
| 1996 H2 | 0.6957 | 0.1679 | 2.278× |

Mean ROC-AUC is 0.6207 and mean top-decile lift is 1.406×, but the ranges show that pooled annual performance hides a period with below-random queue yield.

### Model-level rolling summary

| Model | Mean ROC-AUC | Minimum ROC-AUC | Mean Top-10% lift | Minimum Top-10% lift |
|---|---:|---:|---:|---:|
| Random Forest | 0.6430 | 0.5848 | 1.463× | 1.048× |
| Extra Trees | 0.6322 | 0.5824 | 1.359× | 0.908× |
| LightGBM | 0.6208 | 0.5169 | 1.430× | 0.838× |
| XGBoost | 0.6207 | 0.5276 | 1.406× | 0.908× |
| Logistic Regression | 0.6090 | 0.5394 | 1.254× | 0.698× |

Random forest is the most stable candidate across these four windows, although this finding is exploratory. It supports reporting worst-window performance and not only pooled or mean performance.

## Prospective calibration

A base XGBoost model was trained on 1994, its calibrator was fitted on 1995, and both were evaluated on 1996. This track does not reuse 1996 labels for calibration.

| Calibration | ROC-AUC | Average precision | Brier | Log loss |
|---|---:|---:|---:|---:|
| None | 0.6565 | 0.1018 | 0.1394 | 0.4189 |
| Platt | 0.6565 | 0.1018 | 0.0489 | 0.1996 |
| Isotonic | 0.6507 | 0.0954 | 0.0487 | 0.2016 |

Platt scaling preserves ranking exactly and materially improves probability accuracy. Isotonic regression has a similar Brier score but degrades ranking due to stepwise ties. The main probability-calibration recommendation is therefore temporal Platt scaling, not isotonic calibration.

## Fault association by year

| Year | Fraud rate when Policy Holder is at fault | Fraud rate when Third Party is at fault | Smoothed odds ratio |
|---|---:|---:|---:|
| 1994 | 8.70% | 1.04% | 8.81 |
| 1995 | 7.63% | 0.92% | 8.62 |
| 1996 | 6.99% | 0.62% | 11.34 |

The association is large and temporally persistent. Its predictive strength does not establish legitimate intake-time availability. The field remains excluded from the primary feature set because the public documentation does not identify when responsibility is assessed or finalized.
