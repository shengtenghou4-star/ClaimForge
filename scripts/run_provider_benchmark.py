"""Run the provider-level fraud ranking benchmark from a local copy of the public files.

Usage:
    python scripts/run_provider_benchmark.py --data-dir path/to/files \
        --output-dir artifacts/provider_benchmark

The four Train*.csv files are accepted only if their SHA-256 (carriage returns removed)
matches the digests pinned in ``claimforge.provider_benchmark``.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from claimforge.provider_benchmark import CHAMPION, SIZE_RULE, run_benchmark

MINIMUM_AUC = 0.94
MINIMUM_TOP_TEN_LIFT = 7.0
MINIMUM_WITHIN_BAND_AUC = 0.75


def top_ten(model: dict[str, Any]) -> dict[str, Any]:
    return next(row for row in model["capacity_curve"] if row["fraction"] == 0.10)


def validate_gates(results: dict[str, Any]) -> None:
    models = results["holdout"]["models"]
    champion, rule = models[CHAMPION], models[SIZE_RULE]
    checks = {
        "champion ROC-AUC": champion["roc_auc"] >= MINIMUM_AUC,
        "champion top-10% lift": top_ten(champion)["lift_vs_random"] >= MINIMUM_TOP_TEN_LIFT,
        "champion within-band ROC-AUC": (
            champion["within_size_band_roc_auc"] >= MINIMUM_WITHIN_BAND_AUC
        ),
        "champion beats size rule on ROC-AUC": champion["roc_auc"] > rule["roc_auc"],
        "champion beats size rule within bands": (
            champion["within_size_band_roc_auc"] > rule["within_size_band_roc_auc"]
        ),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"Provider benchmark gates failed: {failed}")


def render_report(results: dict[str, Any]) -> str:
    data = results["dataset"]
    method = results["method"]
    models = results["holdout"]["models"]
    lines = [
        "# Provider fraud ranking benchmark",
        "",
        f"- Providers: {data['providers']:,}; fraud-labelled: {data['fraud_providers']:,}",
        f"- Claims: {data['claims']:,} from {data['claim_start_range'][0]} to "
        f"{data['claim_start_range'][1]}",
        f"- Holdout: {method['holdout_providers']:,} unseen providers, "
        f"{method['holdout_fraud_providers']} fraud-labelled; not a future period",
        "",
        "| Ordering | ROC-AUC | PR-AUC | Within-band ROC-AUC | Top-10% found | Top-10% lift |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, model in models.items():
        row = top_ten(model)
        lines.append(
            f"| {name} | {model['roc_auc']:.3f} | {model['average_precision']:.3f} | "
            f"{model['within_size_band_roc_auc']:.3f} | {row['positives_found']} of "
            f"{row['capacity']} | {row['lift_vs_random']:.2f}× |"
        )
    reasons = results["holdout"]["review_reasons"]
    lines += [
        "",
        f"Of the model's {reasons['queue']} top-ranked providers, {reasons['added_beyond_size_rule']} "
        "would not be reviewed when ranking by total reimbursement; "
        f"{reasons['added_fraud_labelled']} of them are fraud-labelled. The "
        f"{reasons['dropped_from_size_rule']} providers that rule would review instead include "
        f"{reasons['dropped_fraud_labelled']} fraud-labelled.",
        "",
        "Most common first reason in the queue: "
        + ", ".join(f"{label} ({count})" for label, count in reasons["first_reason_counts"].items()),
    ]
    for example in reasons["examples_added_beyond_size_rule"]:
        status = "fraud-labelled" if example["fraud_labelled"] else "not labelled"
        detail = "; ".join(
            f"{item['label']} {item['value_text']} vs {item['typical_text']} typical"
            for item in example["reasons"]
        )
        lines.append(f"- {example['provider']} (score {example['score']:.2f}, {status}): {detail}")
    lines += [
        "",
        "Within-band ROC-AUC compares only providers in the same total-reimbursement decile.",
        "The label process is not documented by the publisher; results describe ranking "
        "against these labels, not real-world fraud detection.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/provider_benchmark"))
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    arguments = parser.parse_args()
    results = run_benchmark(arguments.data_dir, arguments.bootstrap_repetitions)
    results["generated_at"] = datetime.now(UTC).isoformat()
    results["environment"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }
    validate_gates(results)
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    (arguments.output_dir / "provider_benchmark_results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = render_report(results)
    (arguments.output_dir / "provider_benchmark_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
