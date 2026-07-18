from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class InvestigationPolicy:
    capacity: int = 500
    review_cost: float = 85.0
    recovery_rate: float = 0.55
    minimum_probability: float = 0.05


def _reason_codes(row: pd.Series) -> str:
    reasons: list[str] = []
    if row.get("days_to_report", 0) >= 14:
        reasons.append("late_report")
    if row.get("body_shop_distance_km", 0) >= 30:
        reasons.append("remote_body_shop")
    if not bool(row.get("police_report", True)):
        reasons.append("no_police_report")
    if row.get("prior_claims", 0) >= 2:
        reasons.append("repeat_claimant")
    repair_estimate = max(float(row.get("repair_estimate", 0)), 1.0)
    if float(row.get("claim_amount", 0)) > repair_estimate * 1.2:
        reasons.append("estimate_gap")
    tenure = float(row.get("policy_tenure_months", 999))
    if tenure <= 6:
        reasons.append("new_policy")
    return ",".join(reasons) if reasons else "model_interaction"


def build_investigation_queue(
    frame: pd.DataFrame,
    fraud_probabilities: np.ndarray | pd.Series,
    *,
    policy: InvestigationPolicy | None = None,
) -> pd.DataFrame:
    """Rank claims by expected net investigation value under a capacity constraint."""
    policy = policy or InvestigationPolicy()
    if policy.capacity < 1:
        raise ValueError("capacity must be positive")
    if policy.review_cost < 0 or not 0 <= policy.recovery_rate <= 1:
        raise ValueError("invalid investigation economics")

    probabilities = np.asarray(fraud_probabilities, dtype=float)
    if len(probabilities) != len(frame):
        raise ValueError("fraud_probabilities length must match frame")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("fraud probabilities must be between zero and one")
    if "claim_amount" not in frame:
        raise ValueError("frame must include claim_amount")

    queue = frame.copy()
    if "claim_id" not in queue:
        queue["claim_id"] = [f"ROW-{index:07d}" for index in range(len(queue))]
    queue["fraud_probability"] = probabilities
    queue["expected_recovery"] = (
        queue["claim_amount"].astype(float) * queue["fraud_probability"] * policy.recovery_rate
    )
    queue["review_cost"] = policy.review_cost
    queue["expected_net_value"] = queue["expected_recovery"] - queue["review_cost"]
    queue["reason_codes"] = queue.apply(_reason_codes, axis=1)
    queue = queue.loc[
        (queue["fraud_probability"] >= policy.minimum_probability)
        & (queue["expected_net_value"] > 0)
    ].copy()
    queue = queue.sort_values(
        ["expected_net_value", "fraud_probability", "claim_amount"],
        ascending=False,
    ).head(policy.capacity)
    queue.insert(0, "priority_rank", np.arange(1, len(queue) + 1))
    return queue.reset_index(drop=True)


def queue_summary(
    full_frame: pd.DataFrame,
    fraud_probabilities: np.ndarray | pd.Series,
    queue: pd.DataFrame,
    *,
    recovery_rate: float = 0.55,
) -> dict[str, float | int]:
    probabilities = np.asarray(fraud_probabilities, dtype=float)
    total_expected_recovery = float(
        np.sum(full_frame["claim_amount"].to_numpy(dtype=float) * probabilities * recovery_rate)
    )
    selected_recovery = float(queue.get("expected_recovery", pd.Series(dtype=float)).sum())
    review_cost = float(queue.get("review_cost", pd.Series(dtype=float)).sum())
    return {
        "selected_claims": int(len(queue)),
        "expected_recovery": round(selected_recovery, 2),
        "review_cost": round(review_cost, 2),
        "expected_net_value": round(selected_recovery - review_cost, 2),
        "expected_recovery_capture": round(
            selected_recovery / max(total_expected_recovery, 1.0), 4
        ),
    }
