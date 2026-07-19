# ClaimForge independent-author paper

## Final title

**When Fraud Models Look Better Than They Are: Feature Timing, Benchmark Artifacts, and Budget-Constrained Investigation Triage**

The project is now an evaluation-methodology paper rather than a product-performance report. Its central result is that prediction-time feature assumptions and benchmark-generation artifacts can change apparent fraud-ranking performance far more than switching among competitive tabular models.

## Completed evidence

- FraudOracle: train on 1994, select on 1995, refit on 1994-1995, and evaluate on 1996 with a conservative 27-feature intake boundary.
- Primary XGBoost result: ROC-AUC 0.6402, average precision 0.1020, and 1.550x top-decile lift.
- Paired timing sensitivity: restoring the undocumented-time `Fault` field raises ROC-AUC by 0.1299 and top-decile lift by 0.6108x.
- Rolling half-year analysis, prospective calibration, five-seed stability, repeated missingness, noise, feature-shift, prevalence-shift, and subgroup diagnostics.
- Prespecified-after-audit Minitab fraud-target replication: ROC-AUC 0.6452 and 1.8647x top-decile lift on the 2024 test period.
- Frozen Vehicle Claims replication followed by a disclosed post-hoc audit: the apparent roughly 3x lift collapses to random after generator sentinels are removed.
- COIL 2000 cross-task capacity ranking and semi-synthetic economic sensitivity, both reported with explicit limits.

## Manuscript assets

- `paper/manuscript/main.tex` - modular 10-page IEEE-style paper.
- `paper/manuscript/supplement.tex` - 16-page supplementary report.
- `paper/manuscript/sections/` - complete manuscript sections.
- `paper/manuscript/tables/` - verified supplementary tables.
- `paper/references.bib` - checked bibliography and dataset references.
- `scripts/build_manuscript_assets.py` - regenerates all publication figures from workflow artifacts.
- `paper/CHINESE_SUMMARY.md` - detailed Chinese summary.
- `paper/RESULTS_LEDGER.md` and `paper/VERIFIED_STATISTICS.md` - machine-verified result ledger.
- `paper/REPRODUCIBILITY_CHECKLIST.md` - final evidence checklist.
- `paper/SUBMISSION_NOTES.md` - venue positioning and claim boundaries.

## Reproduce experiments

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r paper/requirements-paper.txt
pip install -e ".[dev]"
python scripts/run_paper_experiments.py --output-dir artifacts/paper
```

The follow-up, Minitab, and Vehicle Claims workflows are separate so their protocol histories remain visible. Each workflow verifies source identity, captures the installed environment, writes row-level predictions and tables, and uploads a derived artifact package.

## Evidence boundaries

The paper does not claim state-of-the-art fraud detection, current real-carrier generalization, realized savings or ROI, fairness certification, or definitive proof that `Fault` is post-referral leakage. Minitab is demonstration data, COIL is not a fraud task, and the Vehicle Claims cleaned result is a post-hoc diagnostic rather than a new confirmation estimate.

See `paper/AUDIT.md`, `paper/RESULTS_LEDGER.md`, `paper/VERIFIED_STATISTICS.md`, and `paper/manuscript/README.md` for the complete audit trail.
