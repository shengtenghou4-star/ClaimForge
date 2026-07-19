# External Insurance Benchmark

ClaimForge's synthetic portfolio proves the full operating architecture but cannot establish performance on separately published insurance claims. This benchmark adds a deliberately narrower external check using the public historical FraudOracle / `carclaims` motor-insurance fraud dataset.

## Source

- Figshare article: `24994233`
- DOI: `10.6084/m9.figshare.24994233.v1`
- Public title: `fraud_oracle.csv`
- Declared license: CC BY 4.0
- Public release size: 15,420 claims, 33 columns, 923 fraud labels
- Common description: Angoss KnowledgeSEEKER automobile-insurance claims from 1994–1996

The workflow retrieves article metadata from the public Figshare API, follows the published file URL, records the downloaded SHA-256 checksum, and rejects unexpected row, column, or label counts. The repository does not redistribute the source data or represent the public release as current carrier data.

## Evaluation contract

1. Train on 1994–1995 and hold out 1996 as a strict future-year test.
2. Remove `PolicyNumber` as an identifier.
3. Use `Year` only for splitting, never as a model feature.
4. Compare a class-balanced logistic baseline and a fixed nonlinear Extra Trees challenger.
5. Do not resample, tune on the test set, or select a threshold after viewing test outcomes.
6. Report ROC-AUC, PR-AUC, Brier score, bootstrap uncertainty, and fraud capture/lift under fixed 5%, 10%, and 20% review capacity.
7. Fail the workflow if provenance changes, the future-year split is invalid, a model cannot beat random queue ordering, or the best ROC-AUC is below 0.60.

## Why the scope is intentionally narrow

This file has no reliable claim-payment, investigation-cost, or recovery field suitable for ClaimForge's dollar-value framework. The external benchmark therefore measures ranking and constrained review capture, not dollars saved. Economic validation remains reserved for an approved carrier pilot.

The data is also historical and its public provenance is secondary to the original Angoss source. Passing this test shows that ClaimForge's evaluation discipline transfers beyond its generator; it does not prove modern carrier lift, fairness, cross-carrier generalization, or production approval.

## Reproduce

```bash
python scripts/run_external_benchmark.py \
  --output-dir artifacts/external_benchmark \
  --bootstrap-repetitions 300 \
  --minimum-auc 0.60
```

Outputs:

- `benchmark_results.json` — machine-readable provenance, split, metrics, uncertainty, and limitations
- `benchmark_report.md` — human-readable evidence report
- `holdout_predictions.csv` — 1996 labels and scores for independent inspection
