from __future__ import annotations

import numpy as np

from claimforge.backtesting import (
    BacktestPolicy,
    rules_baseline_score,
    run_temporal_backtest,
    temporal_train_holdout,
)
from claimforge.config import TrainingConfig
from claimforge.data import generate_claims


def test_generator_supports_strict_temporal_holdout():
    frame = generate_claims(2_000, seed=91)
    train, holdout, cutoff = temporal_train_holdout(frame)
    assert "claim_date" in frame
    assert len(train) + len(holdout) == len(frame)
    assert train.claim_date.max() < holdout.claim_date.min()
    assert cutoff == holdout.claim_date.min()
    assert train.fraud_label.nunique() == 2
    assert holdout.fraud_label.nunique() == 2


def test_rules_score_is_bounded_and_nonconstant():
    frame = generate_claims(1_000, seed=33)
    scores = rules_baseline_score(frame)
    assert scores.shape == (len(frame),)
    assert np.all((scores > 0) & (scores < 1))
    assert np.unique(scores).size > 2


def test_temporal_backtest_compares_operating_strategies():
    frame = generate_claims(3_000, seed=42)
    result = run_temporal_backtest(
        frame,
        training_config=TrainingConfig(max_iter=80, max_leaf_nodes=15),
        policy=BacktestPolicy(capacity=120, random_trials=20),
        seed=42,
    )
    strategies = set(result.strategy_summary.strategy)
    assert {
        "ClaimForge hybrid",
        "ML-only challenger",
        "rules baseline",
        "random average",
        "oracle upper bound",
    } == strategies
    assert result.train_rows + result.holdout_rows == len(frame)
    assert 0 <= result.holdout_metrics["roc_auc"] <= 1
    assert result.holdout_metrics["hybrid_model_weight"] == 0.25
    hybrid = result.strategy_summary.loc[
        result.strategy_summary.strategy.eq("ClaimForge hybrid"), "realized_net_value"
    ].item()
    random = result.strategy_summary.loc[
        result.strategy_summary.strategy.eq("random average"), "realized_net_value"
    ].item()
    oracle = result.strategy_summary.loc[
        result.strategy_summary.strategy.eq("oracle upper bound"), "realized_net_value"
    ].item()
    assert hybrid > random
    assert oracle >= hybrid
