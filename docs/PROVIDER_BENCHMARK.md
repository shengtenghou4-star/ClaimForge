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

- **Unit:** one row per provider. Claims and beneficiary records are aggregated into 72 label-free features: 15 *size* fields that grow with billing volume (claims, total reimbursement, patients, physicians), and *rate*, *patient-mix* and *shared-network* fields that describe how a provider bills (inpatient share, claims per patient, reimbursement distribution, diagnoses and procedures per claim, duplicate-looking claims, patient chronic conditions, how many other providers share its patients and attending physicians).
- **Split:** stratified 70/30 split of providers with seed 42 — 3,787 development providers (354 labelled fraud) and 1,623 holdout providers (152 labelled fraud). The holdout is a set of unseen providers, not a future period; the claims cover a single benefit year.
- **Model:** histogram gradient boosting (depth 3, learning rate 0.05, 200 rounds, minimum leaf 20, L2 1.0), no resampling and no class weights.
- **Selection:** the specification was fixed on development-provider cross-validation (5 folds × 3 repeats: ROC-AUC 0.949, top-10% lift 7.00×). Variants within ±0.001 AUC were treated as ties and the plain default kept. The holdout was scored once, after the specification was frozen.
- **Comparisons scored on the same holdout:** ranking by total reimbursement alone (no model), the same boosting model on the 15 size fields only, and logistic regression on all fields.

## Results on 1,623 holdout providers

| Ordering | ROC-AUC | PR-AUC | Within-band ROC-AUC | Fraud found in top 10% (162 reviews) | Lift vs random |
|---|---:|---:|---:|---:|---:|
| Random expectation | 0.500 | 0.094 | 0.500 | about 15 | 1.00× |
| Rank by total reimbursement (no model) | 0.944 | 0.706 | 0.652 | 101 | 6.66× |
| Boosting, size fields only | 0.942 | 0.738 | 0.693 | 105 | 6.92× |
| Logistic regression, all fields | 0.951 | 0.710 | 0.752 | 104 | 6.85× |
| **Boosting, all fields** | **0.957** | **0.783** | **0.807** | **114** | **7.51×** |
| Perfect-ordering upper bound | 1.000 | 1.000 | 1.000 | 152 | 10.02× |

Bootstrap over holdout providers (2,000 resamples): ROC-AUC 95% interval **0.939–0.972**; top-10% lift **6.66×–8.14×**.

Review budget for the boosting model:

| Budget | Providers reviewed | Fraud-labelled found | Share of all fraud labels | Lift vs random |
|---:|---:|---:|---:|---:|
| 1% | 16 | 16 | 10.5% | 10.68× |
| 2% | 32 | 31 | 20.4% | 10.34× |
| 5% | 81 | 68 | 44.7% | 8.96× |
| 10% | 162 | 114 | 75.0% | 7.51× |
| 20% | 325 | 139 | 91.4% | 4.57× |
| 30% | 487 | 145 | 95.4% | 3.18× |
| 50% | 812 | 150 | 98.7% | 1.97× |

## Size explains most of the headline

Fraud-labelled providers bill far more than others. Total reimbursement alone reaches ROC-AUC **0.944** and **6.66×** top-decile lift without any model, so the headline AUC mostly measures size.

*Within-band ROC-AUC* removes that effect. Providers are cut into ten equal-count bands by total reimbursement, and only fraud/non-fraud pairs inside the same band are compared. Among providers that bill about the same amount, the boosting model ranks the fraud-labelled provider higher **80.7%** of the time; ordering by reimbursement does so 65.2% of the time, and the size-only model 69.3%.

The paired bootstrap puts the boosting model's gain over the reimbursement rule at:

- **+0.005 to +0.022** overall ROC-AUC;
- **+2 to +19** fraud-labelled providers in the top 10%;
- **+0.089 to +0.206** within-band ROC-AUC.

The within-band gain is the part of the result that comes from how a provider bills rather than how much.

## Limitations

- The label process is not documented, and the claims cannot be traced to a named carrier or program year.
- The holdout is unseen providers from the same year, not a future period. The motor-claims benchmark uses future-year tests, so the two sets of figures are not comparable.
- Shared-network features count other providers that share patients and physicians across the whole file. They read no labels, but they are computed over the full provider population, as they would be in a live portfolio.
- Labels exist only per provider. The model ranks providers, not individual claims.
- A single 70/30 split leaves 152 fraud-labelled holdout providers; the intervals above reflect that.
- These results do not establish real-world fraud detection, savings, or performance at an insurer.

## Reproduce

```bash
python scripts/run_provider_benchmark.py \
  --data-dir path/to/train_files \
  --output-dir artifacts/provider_benchmark
```

The script refuses files whose digests differ from the table above and fails if the boosting model falls below ROC-AUC 0.94, top-10% lift 7.0×, or within-band ROC-AUC 0.75, or stops beating the reimbursement rule. Locked results: [`docs/evidence/provider_benchmark_results.json`](evidence/provider_benchmark_results.json). The `Provider Benchmark` workflow re-runs the benchmark from a public mirror and compares the output with the locked file.
