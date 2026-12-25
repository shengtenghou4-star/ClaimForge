# Reproducibility and Evidence Checklist

## Data provenance

- [x] FraudOracle file pinned by SHA-256 and expected dimensions.
- [x] COIL 2000 archive pinned by SHA-256 and official UCI identifier.
- [x] Minitab demonstration CSV pinned by SHA-256 and date coverage.
- [x] Vehicle Claims source pinned to an immutable repository commit and Git blob.
- [x] Third-party raw data are not redistributed where licensing or provenance is unclear.

## Prediction-time validity

- [x] Primary feature set excludes identifiers, split variables, operational assignment, supplements, and timing-uncertain responsibility attribution.
- [x] Broader feature sets are reported as sensitivity or invalid upper bounds.
- [x] `Fault` is not called leakage as a matter of fact; its time of availability is documented as unresolved.
- [x] Feature-timing effects are estimated with paired bootstrap intervals on the same claims.

## Temporal protocol

- [x] FraudOracle model selection uses 1994 training and 1995 selection.
- [x] Primary evaluation refits on 1994-1995 and tests on 1996.
- [x] The primary model is not selected by 1996 performance.
- [x] Post-holdout analyses are labeled exploratory.
- [x] Rolling half-year results report worst-window as well as mean performance.

## Metrics and uncertainty

- [x] ROC-AUC and average precision reported together.
- [x] Precision, capture, and lift reported at 1%, 5%, 10%, and 20% capacity.
- [x] Brier, log loss, ECE, slope, and intercept used for probability reliability.
- [x] Primary intervals use stratified bootstrap.
- [x] Candidate differences use paired bootstrap.
- [x] Strict model tested against 5,000 label permutations.

## Robustness

- [x] Five training seeds.
- [x] MCAR, block, and targeted missingness with repeated masks.
- [x] Numeric and categorical noise.
- [x] Numeric feature shift and class-prevalence shift.
- [x] Prospective Platt and isotonic calibration.
- [x] Descriptive subgroup diagnostics with small-cell warnings.
- [x] Synthetic benchmark sentinel audit.

## Economic evidence

- [x] Fraud-count yield and amount-aware value are treated as different objectives.
- [x] FraudOracle amounts are explicitly simulated.
- [x] Minitab amounts inherit the demonstration dataset's provenance limitation.
- [x] No realized savings, ROI, or carrier recovery claim is made.

## Computational environment

- [x] Python and direct dependencies are pinned for paper workflows.
- [x] Full installed environment and platform metadata are captured in CI artifacts.
- [x] Deterministic seeds and thread-count limits are set.
- [x] Dataset hashes and output existence are checked by CI.
- [x] Main and supplementary PDFs were compiled, rendered, visually inspected, and preflighted.

## Reporting boundaries

- [x] No state-of-the-art claim.
- [x] No modern-carrier generalization claim.
- [x] No fairness certification.
- [x] No positive transfer claim from the artifact-dependent synthetic benchmark.
- [x] Selective labeling is stated as an unresolved limitation.
