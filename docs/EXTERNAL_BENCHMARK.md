# External Insurance Benchmark

ClaimForge's synthetic portfolio proves the full operating architecture but cannot establish performance on separately published insurance claims. This benchmark adds a deliberately narrower external check using the public historical FraudOracle / `carclaims` motor-insurance fraud dataset.

## Measured result

The first locked run produced:

| Model | ROC-AUC | 95% bootstrap CI | PR-AUC | Brier | Top 10% precision | Top 10% fraud capture | Lift vs random |
|---|---:|---:|---:|---:|---:|---:|---:|
| Balanced logistic | 0.739 | 0.717–0.762 | 0.096 | 0.182 | 7.4% | 14.1% | 1.41× |
| **Extra Trees** | **0.757** | **0.732–0.783** | **0.117** | **0.061** | **11.0%** | **21.1%** | **2.11×** |

On the 4,083-claim 1996 holdout, fraud prevalence was 5.22%. Reviewing the highest-scored 10% found 45 of 213 fraud labels. Randomly reviewing the same number of claims would be expected to find about 21, so the fixed Extra Trees queue produced approximately twice the random review yield.

At a tighter 5% review capacity, Extra Trees found 29 fraud labels, captured 13.6% of all holdout fraud, and achieved 2.73× lift over random ordering.

### Later addition: gradient boosting without calendar fields

| Model | ROC-AUC | 95% bootstrap CI | PR-AUC | Brier | Top 10% precision | Top 10% fraud capture | Lift vs random |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gradient boosting, no calendar fields | 0.783 | 0.764–0.806 | 0.157 | 0.046 | 14.0% | 26.8% | 2.68× |

This model drops the six calendar-position fields and uses histogram gradient boosting with native categorical handling. Its specification was chosen on 1994–1995 chronological folds and frozen before 1996 was scored. It found 57 of 213 fraud labels in the top 408 claims and 32 in the top 204. The entry was computed locally from the checksum-verified file; the two rows above were reproduced exactly in the same run. [Validation Suite](VALIDATION_SUITE.md) explains why the calendar fields were removed.

These figures are ranking evidence, not a dollar-savings claim.

## Source and locked provenance

- Figshare article: `24994233`
- DOI: `10.6084/m9.figshare.24994233.v1`
- Public title: `fraud_oracle.csv`
- Declared license: CC BY 4.0
- Public release size: 15,420 claims, 33 columns, 923 fraud labels
- Common description: Angoss KnowledgeSEEKER automobile-insurance claims from 1994–1996
- Declared MD5: `b8e601d515792e8fa1b8780b932ce433`
- Downloaded SHA-256: `8b6aa59764ef4f8b058598d3e8f325ef3623f52f4b1cd4ef946baebb5ccfa9a6`

The workflow retrieves article metadata from the public Figshare API, follows the published file URL, and rejects unexpected row, column, label, or checksum values. The repository does not redistribute the source data or represent the public release as current carrier data.

The benchmark is consistent with the automobile-insurance literature's description of the public `carclaims` dataset. A 2024 systematic review also notes that public automobile-fraud datasets are scarce and that many studies rely on a small number of recurring public sources. A 2026 Journal of Risk and Insurance paper identifies `carclaims.csv` as its open-source dataset D2.

## Evaluation contract

1. Train on 1994–1995: 11,337 claims.
2. Hold out 1996: 4,083 claims and 213 fraud labels.
3. Remove `PolicyNumber` as an identifier.
4. Use `Year` only for splitting, never as a model feature.
5. Compare a class-balanced logistic baseline and a fixed nonlinear Extra Trees challenger.
6. Do not resample, tune on the test set, or select a threshold after viewing test outcomes.
7. Report ROC-AUC, PR-AUC, Brier score, 300-repetition bootstrap uncertainty, and fraud capture/lift under fixed 5%, 10%, and 20% review capacity.
8. Fail the workflow if provenance changes, the future-year split is invalid, queue performance falls to random, or the locked result can no longer be reproduced within its review gates.

## What this proves

This establishes that ClaimForge can ingest a separately published insurance dataset, preserve its provenance, use a real future-year holdout, distinguish a nonlinear challenger from a transparent baseline, quantify uncertainty, and evaluate a constrained investigation queue under severe class imbalance.

It also provides a useful negative result: conventional 0.5 classification thresholds are not the operating objective. Extra Trees had the strongest ranking and calibration but low recall at a 0.5 cutoff. The operationally relevant evidence is the ranked queue under a fixed review budget.

## What it does not prove

This file has no reliable claim-payment, investigation-cost, or recovery field suitable for ClaimForge's dollar-value framework. The external benchmark therefore measures ranking and constrained review capture, not dollars saved. Economic validation remains reserved for an approved carrier pilot.

The data is historical, and its public provenance is secondary to the original Angoss source. Passing this test does not establish modern carrier lift, fairness, cross-carrier generalization, resistance to concept drift, or production approval.

## Reproduce

```bash
python scripts/run_external_benchmark.py \
  --output-dir artifacts/external_benchmark \
  --bootstrap-repetitions 300 \
  --minimum-auc 0.60
```

Outputs:

- `benchmark_results.json` — machine-readable provenance, split, metrics, uncertainty, and limitations
- `benchmark_report.md` — generated human-readable evidence report
- `holdout_predictions.csv` — 1996 labels and scores for independent inspection

The locked machine-readable result is stored at `docs/evidence/external_benchmark_results.json`.

## References

- Mohamed Ibrahim, *fraud_oracle.csv*, Figshare, CC BY 4.0, DOI `10.6084/m9.figshare.24994233.v1`.
- Schrijver, Sarmah, and El-hajj, *Automobile insurance fraud detection using data mining: A systematic literature review*, Intelligent Systems with Applications 21 (2024), DOI `10.1016/j.iswa.2024.200340`.
- Yankol-Schalck, *Auto insurance fraud detection: Machine learning and deep learning applications*, Journal of Risk and Insurance 93 (2026), DOI `10.1111/jori.70046`.
