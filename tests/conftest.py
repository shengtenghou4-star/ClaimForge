from __future__ import annotations

import pytest

from claimforge.config import TrainingConfig
from claimforge.data import generate_claims
from claimforge.modeling import train_model


@pytest.fixture(scope="session")
def claims_frame():
    return generate_claims(1_500, seed=123)


@pytest.fixture(scope="session")
def model_bundle(claims_frame):
    config = TrainingConfig(max_iter=80, max_leaf_nodes=15)
    return train_model(claims_frame, config=config, seed=123)
