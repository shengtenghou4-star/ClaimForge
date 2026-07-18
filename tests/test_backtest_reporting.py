from __future__ import annotations

from claimforge.backtest_reporting import build_backtest_report, write_backtest_report
from claimforge.backtesting import BacktestPolicy, run_temporal_backtest
from claimforge.config import TrainingConfig
from claimforge.data import generate_claims


def test_backtest_report_is_portable_and_complete(tmp_path):
    frame = generate_claims(2_000, seed=42)
    result = run_temporal_backtest(
        frame,
        training_config=TrainingConfig(max_iter=60, max_leaf_nodes=15),
        policy=BacktestPolicy(capacity=80, random_trials=10),
        seed=42,
    )
    html = build_backtest_report(result)
    assert html.startswith("<!doctype html>")
    assert "Out-of-Time Value Backtest" in html
    assert "ClaimForge hybrid" in html
    assert "rules baseline" in html
    assert "oracle upper bound" in html
    assert "Realized net value by strategy" in html

    destination = write_backtest_report(result, tmp_path / "backtest.html")
    assert destination.exists()
    assert destination.stat().st_size > 5_000
