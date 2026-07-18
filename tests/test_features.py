from __future__ import annotations

import numpy as np
import pytest

from claimforge.features import engineer_features


def test_feature_engineering_is_finite(claims_frame):
    features = engineer_features(claims_frame)
    numeric = features.select_dtypes(include=["number"])
    assert np.isfinite(numeric.to_numpy()).all()
    assert features.claim_to_limit.ge(0).all()
    assert "suspicion_interaction" in features.columns


def test_feature_engineering_requires_schema(claims_frame):
    with pytest.raises(ValueError, match="Missing required columns"):
        engineer_features(claims_frame.drop(columns=["claim_amount"]))
