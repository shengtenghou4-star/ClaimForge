from __future__ import annotations

import numpy as np

from claimforge.modeling import load_bundle, save_bundle


def test_model_bundle_scores_and_has_governance_metadata(model_bundle, claims_frame):
    probabilities = model_bundle.predict_proba(claims_frame.head(25))
    assert probabilities.shape == (25,)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert 0.05 <= model_bundle.threshold <= 0.95
    assert model_bundle.metrics["roc_auc"] >= 0.55
    assert model_bundle.top_features


def test_bundle_round_trip(tmp_path, model_bundle, claims_frame):
    path = save_bundle(model_bundle, tmp_path / "model.joblib")
    restored = load_bundle(path)
    expected = model_bundle.predict_proba(claims_frame.head(10))
    actual = restored.predict_proba(claims_frame.head(10))
    np.testing.assert_allclose(actual, expected)
