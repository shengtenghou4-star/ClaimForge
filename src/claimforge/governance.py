from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ApprovalCriteria:
    minimum_roc_auc: float = 0.65
    minimum_recall: float = 0.40
    minimum_precision: float = 0.08
    maximum_brier_score: float = 0.15


@dataclass(frozen=True)
class DataQualityThresholds:
    maximum_null_rate: float = 0.02
    maximum_duplicate_claim_rate: float = 0.001
    maximum_invalid_financial_rate: float = 0.001


def evaluate_model_gate(
    metrics: dict[str, float | int], criteria: ApprovalCriteria | None = None
) -> dict[str, Any]:
    """Evaluate a transparent deployment approval gate from model metrics."""

    criteria = criteria or ApprovalCriteria()
    checks = {
        "roc_auc": float(metrics.get("roc_auc", 0.0)) >= criteria.minimum_roc_auc,
        "recall": float(metrics.get("recall", 0.0)) >= criteria.minimum_recall,
        "precision": float(metrics.get("precision", 0.0)) >= criteria.minimum_precision,
        "brier_score": float(metrics.get("brier_score", 1.0)) <= criteria.maximum_brier_score,
    }
    return {
        "status": "approved" if all(checks.values()) else "rejected",
        "checks": checks,
        "criteria": asdict(criteria),
        "evaluated_at": datetime.now(UTC).isoformat(),
    }


def evaluate_data_quality(
    frame: pd.DataFrame, thresholds: DataQualityThresholds | None = None
) -> dict[str, Any]:
    """Run portable data-contract checks suitable for CI or a batch intake gate."""

    thresholds = thresholds or DataQualityThresholds()
    rows = max(len(frame), 1)
    null_rate = float(frame.isna().sum().sum() / max(rows * max(len(frame.columns), 1), 1))
    duplicate_rate = (
        float(frame["claim_id"].duplicated().mean()) if "claim_id" in frame else 0.0
    )
    invalid_financial = pd.Series(False, index=frame.index)
    if {"claim_amount", "coverage_limit", "deductible", "annual_premium"}.issubset(frame):
        invalid_financial = (
            frame["claim_amount"].le(0)
            | frame["coverage_limit"].le(0)
            | frame["annual_premium"].le(0)
            | frame["deductible"].lt(0)
            | frame["deductible"].gt(frame["coverage_limit"])
        )
    invalid_financial_rate = float(invalid_financial.mean()) if len(frame) else 0.0
    finite_numeric = True
    numeric = frame.select_dtypes(include=[np.number])
    if not numeric.empty:
        finite_numeric = bool(np.isfinite(numeric.to_numpy()).all())

    checks = {
        "null_rate": null_rate <= thresholds.maximum_null_rate,
        "duplicate_claim_rate": duplicate_rate <= thresholds.maximum_duplicate_claim_rate,
        "invalid_financial_rate": (
            invalid_financial_rate <= thresholds.maximum_invalid_financial_rate
        ),
        "finite_numeric_values": finite_numeric,
        "non_empty": len(frame) > 0,
    }
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "observed": {
            "null_rate": round(null_rate, 8),
            "duplicate_claim_rate": round(duplicate_rate, 8),
            "invalid_financial_rate": round(invalid_financial_rate, 8),
        },
        "thresholds": asdict(thresholds),
        "checks": checks,
        "evaluated_at": datetime.now(UTC).isoformat(),
    }


def schema_fingerprint(frame: pd.DataFrame) -> str:
    schema = [(str(column), str(dtype)) for column, dtype in frame.dtypes.items()]
    payload = json.dumps(schema, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_model_manifest(bundle: Any, frame: pd.DataFrame) -> dict[str, Any]:
    """Create an immutable-style manifest for model and data lineage."""

    metrics = getattr(bundle, "metrics", {})
    return {
        "project": "ClaimForge",
        "model_version": getattr(bundle, "model_version", "unknown"),
        "model_created_at": getattr(bundle, "created_at", "unknown"),
        "manifest_created_at": datetime.now(UTC).isoformat(),
        "decision_threshold": float(getattr(bundle, "threshold", 0.5)),
        "training_rows": int(len(frame)),
        "schema_fingerprint": schema_fingerprint(frame),
        "feature_count": int(len(frame.columns)),
        "metrics": metrics,
        "approval_gate": evaluate_model_gate(metrics),
        "data_quality": evaluate_data_quality(frame),
        "intended_use": "Prioritize motor claims for human fraud investigation.",
        "prohibited_use": "Automatic denial of claims or production use without validation.",
    }


def write_json_artifact(payload: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return destination
