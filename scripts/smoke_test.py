from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from claimforge.service import create_app, get_bundle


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
    "executive_report.html",
    "model_manifest.json",
    "metrics.json",
}


def main() -> None:
    artifact_dir = Path("artifacts")
    missing = sorted(name for name in REQUIRED_ARTIFACTS if not (artifact_dir / name).exists())
    if missing:
        raise SystemExit(f"Missing delivery artifacts: {', '.join(missing)}")

    metrics = json.loads((artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((artifact_dir / "model_manifest.json").read_text(encoding="utf-8"))
    if float(metrics["model_metrics"]["roc_auc"]) < 0.55:
        raise SystemExit("Model quality smoke gate failed")
    if manifest["data_quality"]["status"] != "passed":
        raise SystemExit("Data quality smoke gate failed")

    get_bundle.cache_clear()
    client = TestClient(create_app())
    health = client.get("/health")
    if health.status_code != 200 or not health.json().get("model_ready"):
        raise SystemExit(f"API health smoke gate failed: {health.text}")

    print(
        json.dumps(
            {
                "status": "passed",
                "artifacts": len(REQUIRED_ARTIFACTS),
                "roc_auc": metrics["model_metrics"]["roc_auc"],
                "model_version": manifest["model_version"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
