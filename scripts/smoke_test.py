from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from claimforge.service import create_app, get_bundle, get_case_store, get_evidence_store

REQUIRED_ARTIFACTS = {
    "model.joblib",
    "scored_claims.csv",
    "investigation_queue.csv",
    "stress_test.csv",
    "segment_report.csv",
    "reserve_summary.csv",
    "lift_table.csv",
    "calibration_table.csv",
    "capacity_frontier.csv",
    "backtest_summary.csv",
    "backtest_holdout.csv",
    "backtest_metrics.json",
    "backtest_report.html",
    "executive_report.html",
    "model_manifest.json",
    "metrics.json",
}


def main() -> None:
    artifact_dir = Path("artifacts")
    missing = sorted(
        name for name in REQUIRED_ARTIFACTS if not (artifact_dir / name).exists()
    )
    if missing:
        raise SystemExit(f"Missing delivery artifacts: {', '.join(missing)}")

    metrics = json.loads((artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads(
        (artifact_dir / "model_manifest.json").read_text(encoding="utf-8")
    )
    backtest_metrics = json.loads(
        (artifact_dir / "backtest_metrics.json").read_text(encoding="utf-8")
    )
    backtest = pd.read_csv(artifact_dir / "backtest_summary.csv")

    if float(metrics["model_metrics"]["roc_auc"]) < 0.55:
        raise SystemExit("Model quality smoke gate failed")
    if float(backtest_metrics["holdout_metrics"]["roc_auc"]) < 0.55:
        raise SystemExit("Out-of-time discrimination smoke gate failed")
    if manifest["data_quality"]["status"] != "passed":
        raise SystemExit("Data quality smoke gate failed")

    hybrid = backtest.loc[
        backtest["strategy"].eq("ClaimForge hybrid"), "realized_net_value"
    ].item()
    random = backtest.loc[
        backtest["strategy"].eq("random average"), "realized_net_value"
    ].item()
    if hybrid <= random:
        raise SystemExit("Operational value smoke gate failed")

    for report_name in ["executive_report.html", "backtest_report.html"]:
        if (artifact_dir / report_name).stat().st_size < 5_000:
            raise SystemExit(f"Generated report is unexpectedly small: {report_name}")

    os.environ["CLAIMFORGE_ALLOW_UNAUTHENTICATED"] = "true"
    get_bundle.cache_clear()
    get_case_store.cache_clear()
    get_evidence_store.cache_clear()
    client = TestClient(create_app())
    health = client.get("/health")
    if health.status_code != 200 or health.json().get("status") != "ok":
        raise SystemExit(f"API health smoke gate failed: {health.text}")

    print(
        json.dumps(
            {
                "status": "passed",
                "artifacts": len(REQUIRED_ARTIFACTS),
                "roc_auc": metrics["model_metrics"]["roc_auc"],
                "out_of_time_roc_auc": backtest_metrics["holdout_metrics"]["roc_auc"],
                "hybrid_incremental_value_vs_random": round(float(hybrid - random), 2),
                "model_version": manifest["model_version"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
