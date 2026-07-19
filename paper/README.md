# ClaimForge independent-author paper

## Working title

**Robust and Cost-Sensitive Fraud Investigation Triage under Temporal Shift, Domain Shift, and Missing Data**

The title remains provisional. If the completed evidence supports only fixed-budget ranking plus semi-synthetic economics, the final title will use **budget-sensitive** rather than imply observed carrier costs or savings.

## Research questions

1. How well does fraud-investigation ranking survive temporal shift?
2. How does the evaluation discipline transfer to a separate insurance dataset and task?
3. Under fixed investigation capacity, how much does model ranking improve fraud yield, and when does amount-aware ranking add value under explicit simulated cost assumptions?

## Confirmatory protocol

The primary experiment does not select a champion on the final holdout.

- **Model-selection window:** train on 1994 and compare fixed baselines on 1995 using average precision.
- **Confirmation window:** refit the selected model on 1994–1995 and evaluate once on 1996.
- **Primary feature set:** strict intake-oriented features; identifiers, operational assignment, supplements, and uncertain fault attribution are excluded.
- **Secondary analyses:** all baseline models on the confirmation set, broader feature sets, repeated stress tests, subgroup diagnostics, and COIL 2000 cross-task ranking.
- **Economics:** semi-synthetic sensitivity analysis only. No realized carrier savings, ROI, or recovery claim is permitted.

The protocol is currently marked `development`. It will be changed to `frozen` before the confirmatory results are used in the manuscript. Changes after freezing must be recorded and the affected analysis labeled exploratory.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r paper/requirements-paper.txt
pip install -e ".[dev]"
python scripts/run_paper_experiments.py --output-dir artifacts/paper
```

The same command is executed by `.github/workflows/paper-experiments.yml`. The workflow captures the complete installed environment and uploads the result package.

## Outputs

`artifacts/paper/` contains:

- `results.json` and `run_manifest.json`;
- exact environment and platform metadata;
- confirmation-set predictions;
- model-selection and confirmation tables;
- fixed-capacity budget curves;
- feature-set ablations;
- seed stability and repeated missingness, noise, feature-shift, and class-shift tests;
- subgroup diagnostics with small-count suppression flags;
- COIL 2000 cross-task results;
- semi-synthetic cost/recovery sensitivity tables;
- publication-oriented PDF and PNG figures.

## Evidence boundaries

- FraudOracle is a historical 1994–1996 public benchmark and cannot establish modern carrier performance.
- Feature availability at initial investigation referral is only partially documented by the public release. The strict feature set is therefore deliberately conservative, and broader sets are sensitivity analyses.
- COIL 2000 predicts caravan-policy ownership. It tests imbalanced ranking on a second insurance task, not fraud transfer.
- Public fraud labels are subject to historical investigation and selective-label processes that cannot be removed from this dataset.
- Dollar outputs are generated from simulated claim amounts and explicit review-cost/recovery assumptions.
- Subgroup results are descriptive diagnostics, not fairness or legal compliance findings.

See `paper/AUDIT.md`, `paper/configs/core.yaml`, and `paper/data_manifest.json` for the full audit, protocol, and immutable data checks.
