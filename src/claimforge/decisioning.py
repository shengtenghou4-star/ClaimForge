from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .investigation import InvestigationPolicy, build_investigation_queue, queue_summary


@dataclass(frozen=True)
class DecisionPolicy:
    """Economic assumptions used to translate model scores into operating value."""

    review_cost: float = 85.0
    recovery_rate: float = 0.55
    minimum_probability: float = 0.05

    def validate(self) -> None:
        if self.review_cost < 0:
            raise ValueError("review_cost cannot be negative")
        if not 0 <= self.recovery_rate <= 1:
            raise ValueError("recovery_rate must be between zero and one")
        if not 0 <= self.minimum_probability <= 1:
            raise ValueError("minimum_probability must be between zero and one")


def _probabilities(values: np.ndarray | pd.Series | list[float], expected: int) -> np.ndarray:
    probabilities = np.asarray(values, dtype=float)
    if probabilities.ndim != 1 or len(probabilities) != expected:
        raise ValueError("probabilities must be a one-dimensional array matching the input rows")
    if np.any(~np.isfinite(probabilities)) or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("probabilities must be finite values between zero and one")
    return probabilities


def classification_diagnostics(
    y_true: np.ndarray | pd.Series | list[int],
    probabilities: np.ndarray | pd.Series | list[float],
    *,
    threshold: float,
    claim_amounts: np.ndarray | pd.Series | list[float] | None = None,
    policy: DecisionPolicy | None = None,
) -> dict[str, float | int]:
    """Return both statistical and realized economic validation metrics."""

    labels = np.asarray(y_true, dtype=int)
    if labels.ndim != 1 or len(labels) == 0 or not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("y_true must be a non-empty binary vector")
    probabilities_array = _probabilities(probabilities, len(labels))
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between zero and one")
    policy = policy or DecisionPolicy()
    policy.validate()

    decisions = probabilities_array >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, decisions.astype(int), labels=[0, 1]).ravel()
    positives = max(int(labels.sum()), 1)
    negatives = max(int((labels == 0).sum()), 1)
    selected = max(int(decisions.sum()), 1)

    result: dict[str, float | int] = {
        "rows": int(len(labels)),
        "threshold": round(float(threshold), 6),
        "review_count": int(decisions.sum()),
        "review_rate": round(float(decisions.mean()), 6),
        "true_positive": int(tp),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_negative": int(tn),
        "precision": round(float(tp / selected), 6),
        "recall": round(float(tp / positives), 6),
        "specificity": round(float(tn / negatives), 6),
        "fraud_capture_rate": round(float(tp / positives), 6),
    }

    if claim_amounts is not None:
        amounts = np.asarray(claim_amounts, dtype=float)
        if amounts.ndim != 1 or len(amounts) != len(labels):
            raise ValueError("claim_amounts must match y_true")
        if np.any(~np.isfinite(amounts)) or np.any(amounts < 0):
            raise ValueError("claim_amounts must be finite and non-negative")
        fraud_amount = float(amounts[labels == 1].sum())
        captured_amount = float(amounts[(labels == 1) & decisions].sum())
        recovered = captured_amount * policy.recovery_rate
        review_spend = float(decisions.sum()) * policy.review_cost
        result.update(
            {
                "fraud_amount": round(fraud_amount, 2),
                "captured_fraud_amount": round(captured_amount, 2),
                "amount_capture_rate": round(captured_amount / max(fraud_amount, 1.0), 6),
                "realized_recovery": round(recovered, 2),
                "review_spend": round(review_spend, 2),
                "realized_net_value": round(recovered - review_spend, 2),
            }
        )
    return result


def lift_table(
    y_true: np.ndarray | pd.Series | list[int],
    probabilities: np.ndarray | pd.Series | list[float],
    *,
    claim_amounts: np.ndarray | pd.Series | list[float] | None = None,
    bins: int = 10,
) -> pd.DataFrame:
    """Create an ordered gains/lift table for fraud operations and model review."""

    labels = np.asarray(y_true, dtype=int)
    probabilities_array = _probabilities(probabilities, len(labels))
    if bins < 2 or bins > len(labels):
        raise ValueError("bins must be between 2 and the number of rows")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("y_true must be binary")

    work = pd.DataFrame({"fraud_label": labels, "probability": probabilities_array})
    if claim_amounts is not None:
        amounts = np.asarray(claim_amounts, dtype=float)
        if len(amounts) != len(work):
            raise ValueError("claim_amounts must match y_true")
        work["claim_amount"] = amounts
    else:
        work["claim_amount"] = 1.0

    work = work.sort_values("probability", ascending=False).reset_index(drop=True)
    work["decile"] = np.minimum((np.arange(len(work)) * bins // len(work)) + 1, bins)
    total_frauds = max(float(work["fraud_label"].sum()), 1.0)
    portfolio_rate = float(work["fraud_label"].mean())
    total_fraud_amount = max(
        float(work.loc[work["fraud_label"].eq(1), "claim_amount"].sum()), 1.0
    )

    grouped = (
        work.groupby("decile", sort=True)
        .agg(
            claims=("fraud_label", "size"),
            frauds=("fraud_label", "sum"),
            average_score=("probability", "mean"),
            minimum_score=("probability", "min"),
            claim_amount=("claim_amount", "sum"),
        )
        .reset_index()
    )
    fraud_amount_by_bucket = (
        work.loc[work["fraud_label"].eq(1)]
        .groupby("decile")["claim_amount"]
        .sum()
        .reindex(grouped["decile"], fill_value=0.0)
        .to_numpy()
    )
    grouped["fraud_amount"] = fraud_amount_by_bucket
    grouped["fraud_rate"] = grouped["frauds"] / grouped["claims"].clip(lower=1)
    grouped["lift"] = grouped["fraud_rate"] / max(portfolio_rate, 1e-9)
    grouped["cumulative_claim_share"] = grouped["claims"].cumsum() / len(work)
    grouped["cumulative_fraud_capture"] = grouped["frauds"].cumsum() / total_frauds
    grouped["cumulative_amount_capture"] = grouped["fraud_amount"].cumsum() / total_fraud_amount
    return grouped.round(
        {
            "average_score": 6,
            "minimum_score": 6,
            "claim_amount": 2,
            "fraud_amount": 2,
            "fraud_rate": 6,
            "lift": 4,
            "cumulative_claim_share": 6,
            "cumulative_fraud_capture": 6,
            "cumulative_amount_capture": 6,
        }
    )


def calibration_table(
    y_true: np.ndarray | pd.Series | list[int],
    probabilities: np.ndarray | pd.Series | list[float],
    *,
    bins: int = 10,
) -> pd.DataFrame:
    """Compare predicted probability with observed fraud rate by score band."""

    labels = np.asarray(y_true, dtype=int)
    probabilities_array = _probabilities(probabilities, len(labels))
    if bins < 2:
        raise ValueError("bins must be at least 2")
    edges = np.linspace(0.0, 1.0, bins + 1)
    work = pd.DataFrame({"fraud_label": labels, "probability": probabilities_array})
    work["score_band"] = pd.cut(
        work["probability"], edges, include_lowest=True, duplicates="drop"
    )
    table = (
        work.groupby("score_band", observed=True)
        .agg(
            claims=("fraud_label", "size"),
            mean_predicted_probability=("probability", "mean"),
            observed_fraud_rate=("fraud_label", "mean"),
        )
        .reset_index()
    )
    table["calibration_gap"] = (
        table["mean_predicted_probability"] - table["observed_fraud_rate"]
    )
    table["score_band"] = table["score_band"].astype(str)
    return table.round(6)


def capacity_frontier(
    frame: pd.DataFrame,
    probabilities: np.ndarray | pd.Series | list[float],
    *,
    capacities: Iterable[int] | None = None,
    policy: DecisionPolicy | None = None,
) -> pd.DataFrame:
    """Evaluate expected operational value across investigation-team capacities."""

    probabilities_array = _probabilities(probabilities, len(frame))
    policy = policy or DecisionPolicy()
    policy.validate()
    capacities = capacities or (25, 50, 100, 250, 500, 750, 1000, 1500)
    rows: list[dict[str, float | int]] = []
    for capacity in sorted(set(int(value) for value in capacities)):
        if capacity < 1:
            raise ValueError("capacities must contain positive integers")
        queue = build_investigation_queue(
            frame,
            probabilities_array,
            policy=InvestigationPolicy(
                capacity=capacity,
                review_cost=policy.review_cost,
                recovery_rate=policy.recovery_rate,
                minimum_probability=policy.minimum_probability,
            ),
        )
        summary = queue_summary(
            frame,
            probabilities_array,
            queue,
            recovery_rate=policy.recovery_rate,
        )
        rows.append(
            {
                "capacity": capacity,
                **summary,
                "net_value_per_review": round(
                    float(summary["expected_net_value"]) / max(int(summary["selected_claims"]), 1),
                    2,
                ),
            }
        )
    return pd.DataFrame(rows)


def threshold_frontier(
    y_true: np.ndarray | pd.Series | list[int],
    probabilities: np.ndarray | pd.Series | list[float],
    claim_amounts: np.ndarray | pd.Series | list[float],
    *,
    thresholds: Iterable[float] | None = None,
    policy: DecisionPolicy | None = None,
) -> pd.DataFrame:
    """Evaluate recall, review load, and realized net value across thresholds."""

    policy = policy or DecisionPolicy()
    policy.validate()
    thresholds = thresholds or np.linspace(0.05, 0.90, 18)
    rows = []
    for threshold in thresholds:
        rows.append(
            classification_diagnostics(
                y_true,
                probabilities,
                threshold=float(threshold),
                claim_amounts=claim_amounts,
                policy=policy,
            )
        )
    return pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)


def policy_manifest(policy: DecisionPolicy) -> dict[str, float]:
    policy.validate()
    return {key: float(value) for key, value in asdict(policy).items()}
