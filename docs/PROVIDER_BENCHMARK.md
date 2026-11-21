# Provider Fraud Ranking Benchmark

This benchmark asks a provider-level question: given one year of a provider's claims, how well can ClaimForge rank which providers deserve review first? It uses a public Medicare-style claims dataset with one fraud label per provider.

## Data

| Item | Value |
|---|---:|
| Providers | 5,410 |
| Providers labelled `PotentialFraud = Yes` | 506 (9.35%) |
| Inpatient claims | 40,474 |
| Outpatient claims | 517,737 |
| Beneficiaries | 138,556 |
| Claim start dates | 2008-11-27 to 2009-12-31 |

Source: [Healthcare Provider Fraud Detection Analysis](https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis) on Kaggle. Only the four `Train*` files are used; the `Test*` files carry no labels. The repository does not redistribute the data. The copies used here came from two independent public GitHub mirrors, which were byte-identical, and every run checks these SHA-256 digests (carriage returns removed):

| File | SHA-256 |
|---|---|
| `Train-1542865627584.csv` | `82fe8dd3f551a1cce64a38581ab77dff3ee8924aa10f57c6c13d309c6b68675e` |
| `Train_Beneficiarydata-1542865627584.csv` | `0831d47bca91183c2a61f2001a64c62de8e2ccfe8e1303047fa1eb6cec7c4a3c` |
| `Train_Inpatientdata-1542865627584.csv` | `f8661492eb11bfd464952521b9422fcd3d6da38a7680e4eab7344fd0d0eb2838` |
| `Train_Outpatientdata-1542865627584.csv` | `51b39ca75fce65a5da5f9ac8f51cc53f5ad6ef26089e3fa76b9878c1ed36ec28` |

The label process is not documented in the published files. Results describe how well the model reproduces these labels, not how much real fraud it would find.

## Method

- **Unit:** one row per provider. Claims and beneficiary records are aggregated into 70 label-free features: 15 *size* fields that grow with billing volume (claims, total reimbursement, patients, physicians), and *rate*, *patient-mix* and *shared-network* fields that describe how a provider bills (inpatient share, claims per patient, reimbursement distribution, claim length, diagnoses and procedures per claim, duplicate-looking claims, patients' chronic conditions, how many other providers share its patients and attending physicians).
- **Patient sex and race are not used.** Ranking providers for investigation on the demographics of the patients they serve is not defensible, whatever it does to accuracy.
- **Split:** stratified 70/30 split of providers with seed 42 — 3,787 development providers (354 labelled fraud) and 1,623 holdout providers (152 labelled fraud). The holdout is a set of unseen providers, not a future period; the claims cover a single benefit year.
- **Model:** histogram gradient boosting (depth 3, learning rate 0.05, 200 rounds, minimum leaf 20, L2 1.0), no resampling and no class weights.
- **Selection:** the specification was fixed on development-provider cross-validation (5 folds × 3 repeats: ROC-AUC 0.949, top-10% lift 7.05×). See *Version history* for how often the holdout has been scored.
- **Comparisons scored on the same holdout:** ranking by total reimbursement alone (no model), the same boosting model on the 15 size fields only, and logistic regression on all fields.

## Results on 1,623 holdout providers

| Ordering | ROC-AUC | PR-AUC | Within-band ROC-AUC | Fraud found in top 10% (162 reviews) | Lift vs random |
|---|---:|---:|---:|---:|---:|
| Random expectation | 0.500 | 0.094 | 0.500 | about 15 | 1.00× |
| Rank by total reimbursement (no model) | 0.944 | 0.706 | 0.652 | 101 | 6.66× |
| Boosting, size fields only | 0.942 | 0.738 | 0.693 | 105 | 6.92× |
| Logistic regression, all fields | 0.951 | 0.711 | 0.753 | 103 | 6.79× |
| **Boosting, all fields** | **0.958** | **0.784** | **0.808** | **112** | **7.38×** |
| Perfect-ordering upper bound | 1.000 | 1.000 | 1.000 | 152 | 10.02× |

Bootstrap over holdout providers (2,000 resamples): ROC-AUC 95% interval **0.939–0.972**; top-10% lift **6.74×–8.12×**.

Review budget for the boosting model:

| Budget | Providers reviewed | Fraud-labelled found | Share of all fraud labels | Lift vs random |
|---:|---:|---:|---:|---:|
| 1% | 16 | 16 | 10.5% | 10.68× |
| 2% | 32 | 31 | 20.4% | 10.34× |
| 5% | 81 | 69 | 45.4% | 9.10× |
| 10% | 162 | 112 | 73.7% | 7.38× |
| 20% | 325 | 138 | 90.8% | 4.53× |
| 30% | 487 | 144 | 94.7% | 3.16× |
| 50% | 812 | 150 | 98.7% | 1.97× |

## Size explains most of the headline

Fraud-labelled providers bill far more than others. Total reimbursement alone reaches ROC-AUC **0.944** and **6.66×** top-decile lift without any model, so the headline AUC mostly measures size.

*Within-band ROC-AUC* removes that effect. Providers are cut into ten equal-count bands by total reimbursement, and only fraud/non-fraud pairs inside the same band are compared. Among providers that bill about the same amount, the boosting model ranks the fraud-labelled provider higher **80.8%** of the time; ordering by reimbursement does so 65.2% of the time, and the size-only model 69.3%.

The paired bootstrap puts the boosting model's gain over the reimbursement rule at:

- **+0.005 to +0.022** overall ROC-AUC;
- **+2 to +19** fraud-labelled providers in the top 10%;
- **+0.088 to +0.205** within-band ROC-AUC.

The within-band gain is the part of the result that comes from how a provider bills rather than how much.

## Why each provider is in the queue

Both orderings review 162 providers. **37** of the model's 162 would not be reviewed when ranking by total reimbursement, and **19** of those are fraud-labelled. The 37 providers that rule would review instead include **8** fraud-labelled.

Each queued provider gets up to three reasons. For every feature, the provider's value is replaced by the median of development providers not labelled fraud in the same reimbursement band, and the fall in the model's score is recorded; the largest falls (at least 0.01) are the reasons. 160 of the 162 providers have at least one.

Most common first reason across the queue:

| First reason | Providers |
|---|---:|
| Longest claim | 35 |
| Inpatient claims | 31 |
| Average inpatient reimbursement | 20 |
| Claims filed | 18 |
| Total reimbursed | 17 |
| Largest single reimbursement | 15 |
| Claims per patient | 14 |

The five highest-scored providers that the reimbursement rule would have missed:

| Provider | Score | Fraud-labelled | Reasons (this provider vs a typical non-fraud provider of the same size) |
|---|---:|---|---|
| PRV55897 | 0.84 | yes | average inpatient reimbursement $15,889 vs $9,766; claims per patient 2.68 vs 1.17; most claims for one patient 17 vs 4 |
| PRV52302 | 0.69 | no | longest claim 22 days vs 21 days; average inpatient reimbursement $11,545 vs $9,892; largest single reimbursement $57,000 vs $29,000 |
| PRV55732 | 0.68 | no | longest claim 22 days vs 21 days; average inpatient reimbursement $12,833 vs $9,892; largest single reimbursement $54,000 vs $29,000 |
| PRV51584 | 0.66 | yes | longest claim 36 days vs 21 days; average inpatient reimbursement $12,231 vs $9,892; largest single reimbursement $57,000 vs $29,000 |
| PRV53245 | 0.65 | yes | longest claim 36 days vs 21 days; claims per patient 1.38 vs 1.13; average inpatient reimbursement $11,000 vs $9,892 |

"Longest claim" moves scores sharply at 21 days because the data does. Among development providers, 96 of the 3,308 whose longest claim is 21 days or less are labelled fraud (2.9%), against 258 of the 479 with a longer claim (53.9%). Within the top tenth of development providers by total reimbursement the split is 35.3% against 69.2%. The files do not say why; the pattern is reported, not explained.

## What did not help

Three further feature families were tested on development providers only (5 folds × 3 repeats; the holdout was not scored). The bar, written before the first run: mean within-band ROC-AUC must rise by at least 0.02, overall ROC-AUC must not fall, and top-10% fraud found must not fall by more than 2%.

| Added to the 70-feature model | ROC-AUC | Within-band ROC-AUC | Fraud found in top 10% (379 reviews, mean) |
|---|---:|---:|---:|
| Nothing (current model) | 0.949 | 0.802 | 249.7 |
| Diagnosis, diagnosis-group and procedure code mix | 0.948 | 0.800 | 249.0 |
| Billing anomalies: cost against the same diagnosis, claims after the patient's death, overlapping stays, outpatient claims during another provider's stay, same-day repeats | 0.949 | 0.800 | 251.0 |
| Physician and patient network, including the share of linked providers already known as fraud (training-fold labels only) | 0.949 | 0.801 | 247.0 |
| All three | 0.947 | 0.796 | 251.3 |

None cleared the bar. The labels in this file are explained mainly by how much a provider bills and how inpatient-heavy it is; more detail did not add ranking power. Locked output: [`docs/evidence/provider_feature_tests.json`](evidence/provider_feature_tests.json).

## Limitations

- The label process is not documented, and the claims cannot be traced to a named carrier or program year.
- The holdout is unseen providers from the same year, not a future period. The motor-claims benchmark uses future-year tests, so the two sets of figures are not comparable.
- The holdout has been scored twice (see below). The second scoring followed a policy change decided before it was run, but it is no longer a single untouched look.
- Shared-network features count other providers that share patients and physicians across the whole file. They read no labels, but they are computed over the full provider population, as they would be in a live portfolio.
- Labels exist only per provider. The model ranks providers, not individual claims.
- A single 70/30 split leaves 152 fraud-labelled holdout providers; the intervals above reflect that.
- Review reasons describe the model, not causes of fraud. A reason is where a provider differs from its peers, not proof of wrongdoing.
- These results do not establish real-world fraud detection, savings, or performance at an insurer.

## Version history

| Version | Change | Holdout ROC-AUC | Within-band ROC-AUC | Top-10% found |
|---|---|---:|---:|---:|
| 1.0 | 72 features, including the share of claims for female patients and for race code 1 | 0.957 | 0.807 | 114 |
| 1.1 | Those two patient-demographic features removed | 0.958 | 0.808 | 112 |

Version 1.1 was decided for policy reasons and recorded before it was scored, to be adopted whatever the result. The holdout was therefore scored a second time.

## Reproduce

```bash
python scripts/run_provider_benchmark.py \
  --data-dir path/to/train_files \
  --output-dir artifacts/provider_benchmark
python scripts/run_provider_feature_tests.py \
  --data-dir path/to/train_files \
  --output artifacts/provider_feature_tests.json
```

The benchmark script refuses files whose digests differ from the table above and fails if the boosting model falls below ROC-AUC 0.94, top-10% lift 7.0×, or within-band ROC-AUC 0.75, or stops beating the reimbursement rule. Locked results: [`docs/evidence/provider_benchmark_results.json`](evidence/provider_benchmark_results.json). The `Provider Benchmark` workflow re-runs the benchmark from a public mirror and compares the output with the locked file.
