from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

IDENTIFIER_COLUMNS = ["claim_id", "policy_id"]
TARGET_COLUMN = "fraud_label"

BASE_FEATURES = [
    "policy_tenure_months",
    "customer_age",
    "vehicle_age",
    "annual_premium",
    "coverage_limit",
    "deductible",
    "prior_claims",
    "days_to_report",
    "repair_estimate",
    "claim_amount",
    "body_shop_distance_km",
    "police_report",
    "weekend_claim",
    "region",
    "channel",
    "vehicle_type",
    "coverage_type",
    "weather_severity",
    "injury_count",
    "witness_count",
]

ENGINEERED_FEATURES = [
    "claim_to_limit",
    "claim_to_premium",
    "estimate_gap_ratio",
    "deductible_share",
    "late_report",
    "very_late_report",
    "new_policy",
    "repeat_claimant",
    "remote_body_shop",
    "high_value_no_police",
    "weak_corrobation",
    "suspicion_interaction",
]

CATEGORICAL_FEATURES = [
    "region",
    "channel",
    "vehicle_type",
    "coverage_type",
    "police_report",
    "weekend_claim",
    "late_report",
    "very_late_report",
    "new_policy",
    "repeat_claimant",
    "remote_body_shop",
    "high_value_no_police",
    "weak_corrobation",
]

NUMERIC_FEATURES = [
    col for col in BASE_FEATURES + ENGINEERED_FEATURES if col not in CATEGORICAL_FEATURES
]


def require_columns(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    require_columns(frame, BASE_FEATURES)
    df = frame.copy()
    eps = 1e-6
    df["claim_to_limit"] = df["claim_amount"] / np.maximum(df["coverage_limit"], eps)
    df["claim_to_premium"] = df["claim_amount"] / np.maximum(df["annual_premium"], eps)
    df["estimate_gap_ratio"] = (df["claim_amount"] - df["repair_estimate"]) / np.maximum(
        df["repair_estimate"], eps
    )
    df["deductible_share"] = df["deductible"] / np.maximum(df["claim_amount"], eps)
    df["late_report"] = df["days_to_report"].ge(7)
    df["very_late_report"] = df["days_to_report"].ge(14)
    df["new_policy"] = df["policy_tenure_months"].le(6)
    df["repeat_claimant"] = df["prior_claims"].ge(2)
    df["remote_body_shop"] = df["body_shop_distance_km"].ge(30)
    df["high_value_no_police"] = df["claim_to_limit"].ge(0.5) & ~df["police_report"].astype(bool)
    df["weak_corrobation"] = df["witness_count"].eq(0) & ~df["police_report"].astype(bool)
    df["suspicion_interaction"] = (
        df["estimate_gap_ratio"].clip(lower=0)
        * np.log1p(df["days_to_report"])
        * np.log1p(df["body_shop_distance_km"])
    )
    return df[BASE_FEATURES + ENGINEERED_FEATURES]
