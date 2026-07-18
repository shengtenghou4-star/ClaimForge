from __future__ import annotations

from claimforge.governance import (
    build_model_manifest,
    evaluate_data_quality,
    evaluate_model_gate,
    schema_fingerprint,
)


def test_governance_gate_and_manifest(claims_frame, model_bundle):
    gate = evaluate_model_gate(model_bundle.metrics)
    assert gate["status"] in {"approved", "rejected"}
    assert set(gate["checks"]) == {"roc_auc", "recall", "precision", "brier_score"}

    quality = evaluate_data_quality(claims_frame)
    assert quality["status"] == "passed"
    assert all(quality["checks"].values())

    manifest = build_model_manifest(model_bundle, claims_frame)
    assert manifest["model_version"] == model_bundle.model_version
    assert len(manifest["schema_fingerprint"]) == 64
    assert schema_fingerprint(claims_frame) == schema_fingerprint(claims_frame.copy())


def test_data_quality_fails_invalid_financial_rows(claims_frame):
    broken = claims_frame.head(100).copy()
    broken.loc[0, "claim_id"] = broken.loc[1, "claim_id"]
    broken.loc[2, "claim_amount"] = -10
    result = evaluate_data_quality(broken)
    assert result["status"] == "failed"
    assert result["checks"]["duplicate_claim_rate"] is False
    assert result["checks"]["invalid_financial_rate"] is False
