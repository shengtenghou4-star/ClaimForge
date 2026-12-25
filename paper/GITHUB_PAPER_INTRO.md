# Research Paper

ClaimForge now includes a reproducible independent-author study of fraud-investigation triage under temporal shift and fixed review budgets.

**Paper:** *When Fraud Models Look Better Than They Are: Feature Timing, Benchmark Artifacts, and Budget-Constrained Investigation Triage*

The study finds that a conservative intake-only model retains moderate and statistically detectable ranking value, but one timing-uncertain field raises ROC-AUC by about 0.13 - far more than switching among competitive tree models. A separate synthetic benchmark initially shows roughly 3x top-decile lift, then collapses to random performance after generator-specific sentinel rows are audited. The paper therefore focuses on when fraud-model evidence deserves to be believed: prediction-time feature governance, temporal selection and evaluation, fixed-budget metrics, prospective calibration, robustness tests, and benchmark-artifact auditing.

The repository contains experiment protocols, immutable data manifests, environment captures, row-level predictions, full tables, manuscript sources, supplement, and explicit evidence boundaries. Monetary analyses are illustrative; the work does not claim real-carrier validation, realized savings, state-of-the-art performance, or fairness certification.
