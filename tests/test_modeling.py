from __future__ import annotations

import numpy as np
import pytest

from claimforge.modeling import ModelArtifactIntegrityError, load_bundle, save_bundle


def test_model_bundle_scores_and_has_governance_metadata(model_bundle, claims_frame):
    probabilities = model_bundle.predict_proba(claims_frame.head(25))
    assert probabilities.shape == (25,)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert 0.05 <= model_bundle.threshold <= 0.95
    assert model_bundle.metrics["roc_auc"] >= 0.55
    assert model_bundle.top_features


def test_bundle_round_trip(tmp_path, model_bundle, claims_frame):
    path = save_bundle(model_bundle, tmp_path / "model.joblib")
    assert (tmp_path / "model.joblib.sha256").exists()
    restored = load_bundle(path)
    expected = model_bundle.predict_proba(claims_frame.head(10))
    actual = restored.predict_proba(claims_frame.head(10))
    np.testing.assert_allclose(actual, expected)


def test_bundle_load_rejects_tampered_artifact(tmp_path, model_bundle):
    path = save_bundle(model_bundle, tmp_path / "model.joblib")
    with path.open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ModelArtifactIntegrityError, match="checksum verification failed"):
        load_bundle(path)


def test_bundle_load_rejects_missing_checksum(tmp_path, model_bundle):
    path = save_bundle(model_bundle, tmp_path / "model.joblib")
    (tmp_path / "model.joblib.sha256").unlink()
    with pytest.raises(ModelArtifactIntegrityError, match="checksum is missing"):
        load_bundle(path)
