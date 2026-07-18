from __future__ import annotations

from typing import Any

import pandas as pd


_REASON_LIBRARY = {
    "late_report": "Claim was reported materially later than the portfolio norm.",
    "remote_body_shop": "Selected repair facility is unusually far from the claimant.",
    "no_police_report": "No police report was recorded for the incident.",
    "repeat_claimant": "Policyholder has multiple prior claims.",
    "estimate_gap": "Claimed amount materially exceeds the repair estimate.",
    "new_policy": "Loss occurred soon after policy inception.",
    "high_limit_usage": "Claim consumes a large share of the coverage limit.",
    "weak_corroboration": "The claim has limited independent corroboration.",
}


def explain_claim(claim: pd.Series | dict[str, Any]) -> list[dict[str, str | float]]:
    row = pd.Series(claim)
    reasons: list[dict[str, str | float]] = []

    def add(code: str, evidence: str, severity: float) -> None:
        reasons.append(
            {
                "code": code,
                "description": _REASON_LIBRARY[code],
                "evidence": evidence,
                "severity": round(float(severity), 3),
            }
        )

    days = float(row.get("days_to_report", 0))
    if days >= 7:
        add("late_report", f"{days:.0f} days to report", min(days / 30, 1.0))
    distance = float(row.get("body_shop_distance_km", 0))
    if distance >= 30:
        add("remote_body_shop", f"{distance:.1f} km from claimant", min(distance / 100, 1.0))
    if not bool(row.get("police_report", True)):
        add("no_police_report", "police_report=false", 0.65)
    prior = float(row.get("prior_claims", 0))
    if prior >= 2:
        add("repeat_claimant", f"{prior:.0f} prior claims", min(prior / 6, 1.0))
    estimate = max(float(row.get("repair_estimate", 0)), 1.0)
    amount = float(row.get("claim_amount", 0))
    gap = amount / estimate - 1
    if gap >= 0.20:
        add("estimate_gap", f"claim is {gap:.0%} above estimate", min(gap, 1.0))
    tenure = float(row.get("policy_tenure_months", 999))
    if tenure <= 6:
        add("new_policy", f"{tenure:.0f} months since inception", 1 - tenure / 12)
    limit = max(float(row.get("coverage_limit", 0)), 1.0)
    utilization = amount / limit
    if utilization >= 0.50:
        add("high_limit_usage", f"{utilization:.0%} of coverage limit", utilization)
    witnesses = float(row.get("witness_count", 1))
    if witnesses == 0 and not bool(row.get("police_report", True)):
        add("weak_corroboration", "no witness and no police report", 0.85)

    return sorted(reasons, key=lambda item: float(item["severity"]), reverse=True)


def reason_code_string(claim: pd.Series | dict[str, Any]) -> str:
    reasons = explain_claim(claim)
    return ",".join(str(reason["code"]) for reason in reasons) or "model_interaction"
