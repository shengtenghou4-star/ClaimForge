from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StressScenario:
    name: str
    severity_inflation: float = 0.0
    claim_frequency_shock: float = 0.0
    fraud_leakage_shock: float = 0.0


DEFAULT_SCENARIOS = (
    StressScenario("base"),
    StressScenario("repair inflation", severity_inflation=0.12),
    StressScenario("frequency shock", claim_frequency_shock=0.08),
    StressScenario("fraud leakage", fraud_leakage_shock=0.18),
    StressScenario(
        "combined downside",
        severity_inflation=0.12,
        claim_frequency_shock=0.08,
        fraud_leakage_shock=0.18,
    ),
)


def risk_band(probability: float) -> str:
    if probability < 0.10:
        return "low"
    if probability < 0.30:
        return "medium"
    if probability < 0.60:
        return "high"
    return "critical"


def stress_test_portfolio(
    frame: pd.DataFrame,
    fraud_probabilities: np.ndarray | pd.Series,
    scenarios: tuple[StressScenario, ...] = DEFAULT_SCENARIOS,
) -> pd.DataFrame:
    required = {"claim_amount", "annual_premium"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    probabilities = np.asarray(fraud_probabilities, dtype=float)
    if len(probabilities) != len(frame):
        raise ValueError("fraud_probabilities length must match frame")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("fraud probabilities must be between zero and one")

    claim_amount = frame["claim_amount"].to_numpy(dtype=float)
    premium = frame["annual_premium"].to_numpy(dtype=float)
    expected_fraud_leakage = claim_amount * probabilities * 0.42
    base_loss = float(np.sum(claim_amount + expected_fraud_leakage))
    earned_premium = float(np.sum(premium))

    rows: list[dict[str, float | str]] = []
    for scenario in scenarios:
        stressed_claims = (
            base_loss * (1 + scenario.severity_inflation) * (1 + scenario.claim_frequency_shock)
        )
        stressed_claims += float(np.sum(expected_fraud_leakage)) * scenario.fraud_leakage_shock
        rows.append(
            {
                **asdict(scenario),
                "expected_loss": round(stressed_claims, 2),
                "loss_ratio": round(stressed_claims / max(earned_premium, 1.0), 4),
                "incremental_loss": round(stressed_claims - base_loss, 2),
            }
        )
    return pd.DataFrame(rows)


def segment_performance(
    frame: pd.DataFrame,
    fraud_probabilities: np.ndarray | pd.Series,
    segment: str = "region",
) -> pd.DataFrame:
    if segment not in frame.columns:
        raise ValueError(f"Unknown segment column: {segment}")
    work = frame.copy()
    work["fraud_probability"] = np.asarray(fraud_probabilities, dtype=float)
    work["expected_fraud_leakage"] = work["claim_amount"] * work["fraud_probability"] * 0.42
    report = (
        work.groupby(segment, dropna=False)
        .agg(
            claims=("claim_amount", "size"),
            total_claim_amount=("claim_amount", "sum"),
            earned_premium=("annual_premium", "sum"),
            mean_fraud_probability=("fraud_probability", "mean"),
            expected_fraud_leakage=("expected_fraud_leakage", "sum"),
        )
        .reset_index()
    )
    report["gross_loss_ratio"] = report["total_claim_amount"] / report["earned_premium"].clip(
        lower=1
    )
    report["risk_adjusted_loss_ratio"] = (
        report["total_claim_amount"] + report["expected_fraud_leakage"]
    ) / report["earned_premium"].clip(lower=1)
    return report.sort_values("risk_adjusted_loss_ratio", ascending=False).reset_index(drop=True)
