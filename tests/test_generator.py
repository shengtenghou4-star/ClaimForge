from __future__ import annotations

import pandas as pd
import pytest

from claimforge.data import generate_claims


def test_generator_is_reproducible():
    left = generate_claims(500, seed=7)
    right = generate_claims(500, seed=7)
    pd.testing.assert_frame_equal(left, right)


def test_generator_has_realistic_schema_and_signal():
    frame = generate_claims(2_000, seed=10)
    assert len(frame) == 2_000
    assert frame.claim_id.is_unique
    assert frame.fraud_label.mean() > 0.005
    assert frame.fraud_label.mean() < 0.20
    assert (frame.claim_amount > 0).all()
    assert (frame.coverage_limit > 0).all()
    assert set(frame.fraud_label.unique()) == {0, 1}


def test_generator_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        generate_claims(99)
    with pytest.raises(ValueError):
        generate_claims(200, fraud_base_rate=0.9)
