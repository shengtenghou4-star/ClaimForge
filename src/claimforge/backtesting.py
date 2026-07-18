from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import TrainingConfig
from .modeling import ModelBundle, train_model

HYBRID_MODEL_WEIGHT = 0.25


@dataclass(frozen=True)
class BacktestPolicy:
    capacity: int = 200
    review_cost: float = 85.0
    recovery_rate: float = 0.55
    holdout_fraction: float = 0.25
    random_trials: int = 100

    def validate(self) -> None:
        if self.capacity < 1:
            raise ValueError("capacity must be positive")
        if self.review_cost < 0:
            raise ValueError("review_cost cannot be negative")
        if not 0 <= self.recovery_rate <= 1:
            raise ValueError("recovery_rate must be between zero and one")
        if not 0.1 <= self.holdout_fraction <= 0.5:
            raise ValueError("holdout_fraction must be between 0.1 and 0.5")
        if self.random_trials < 1:
            raise ValueError("random_trials must be positive")


@dataclass
class TemporalBacktestResult:
    strategy_summary: pd.DataFrame
    scored_holdout: pd.DataFrame
    model_bundle: ModelBundle
    cutoff_date: str
    train_rows: int
    holdout_rows: int
    holdout_metrics: dict[str, float | int]
    policy: dict[str, float | int]


def temporal_train_holdout(
    frame: pd.DataFrame,
    *,
    date_column: str = "claim_date",
    holdout_fraction: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Create an out-of-time holdout without putting one date in both partitions."""

    if date_column not in frame:
        raise ValueError(f"frame must include '{date_column}'")
    if not 0.1 <= holdout_fraction <= 0.5:
        raise ValueError("holdout_fraction must be between 0.1 and 0.5")
    dates = pd.to_datetime(frame[date_column], errors="coerce", utc=True)
    if dates.isna().any():
        raise ValueError(f"'{date_column}' contains invalid dates")
    if dates.nunique() < 4:
        raise ValueError("temporal validation requires at least four distinct dates")

    ordered_dates = dates.sort_values().drop_duplicates().reset_index(drop=True)
    cutoff_position = min(
        max(int(len(ordered_dates) * (1 - holdout_fraction)), 1),
        len(ordered_dates) - 1,
    )
    cutoff = ordered_dates.iloc[cutoff_position]
    train = frame.loc[dates.lt(cutoff)].copy()
    holdout = frame.loc[dates.ge(cutoff)].copy()
    if len(train) < 100 or len(holdout) < 50:
        raise ValueError("temporal split produced insufficient train or holdout rows")
    if "fraud_label" in frame:
        if train["fraud_label"].nunique() < 2 or holdout["fraud_label"].nunique() < 2:
            raise ValueError("both temporal partitions must contain both fraud classes")
    return train.reset_index(drop=True), holdout.reset_index(drop=True), cutoff.date().isoformat()


def rules_baseline_score(frame: pd.DataFrame) -> np.ndarray:
    """Score a transparent five-rule legacy referral policy."""

    required = {
        "days_to_report",
        "body_shop_distance_km",
        "claim_amount",
        "repair_estimate",
        "prior_claims",
        "police_report",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    estimate = frame["repair_estimate"].astype(float).clip(lower=1.0)
    rule_count = (
        frame["days_to_report"].ge(14).astype(float)
        + frame["body_shop_distance_km"].ge(35).astype(float)
        + frame["claim_amount"].astype(float).gt(estimate * 1.25).astype(float)
        + frame["prior_claims"].ge(2).astype(float)
        + (~frame["police_report"].astype(bool)).astype(float)
    )
    return (1.0 / (1.0 + np.exp(-(rule_count.to_numpy(dtype=float) - 2.3)))).clip(
        0.001, 0.999
    )


def _top_value_indices(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    policy: BacktestPolicy,
) -> np.ndarray:
    expected_net = (
        frame["claim_amount"].to_numpy(dtype=float)
        * probabilities
        * policy.recovery_rate
        - policy.review_cost
    )
    eligible = np.flatnonzero(expected_net > 0)
    if len(eligible) == 0:
        return np.array([], dtype=int)
    ranking = eligible[np.argsort(expected_net[eligible])[::-1]]
    return ranking[: min(policy.capacity, len(ranking))]


def _realized_metrics(
    frame: pd.DataFrame,
    selected: np.ndarray,
    *,
    strategy: str,
    policy: BacktestPolicy,
) -> dict[str, float | int | str]:
    labels = frame["fraud_label"].to_numpy(dtype=int)
    amounts = frame["claim_amount"].to_numpy(dtype=float)
    selected = np.asarray(selected, dtype=int)
    selected_labels = labels[selected] if len(selected) else np.array([], dtype=int)
    selected_amounts = amounts[selected] if len(selected) else np.array([], dtype=float)
    selected_fraud_amount = float(selected_amounts[selected_labels == 1].sum())
    total_fraud_amount = float(amounts[labels == 1].sum())
    recovered = selected_fraud_amount * policy.recovery_rate
    review_spend = len(selected) * policy.review_cost
    return {
        "strategy": strategy,
        "selected_claims": int(len(selected)),
        "confirmed_frauds": int(selected_labels.sum()) if len(selected_labels) else 0,
        "precision": round(float(selected_labels.mean()), 6) if len(selected_labels) else 0.0,
        "fraud_case_capture": round(float(selected_labels.sum() / max(labels.sum(), 1)), 6),
        "fraud_amount_capture": round(
            selected_fraud_amount / max(total_fraud_amount, 1.0), 6
        ),
        "captured_fraud_amount": round(selected_fraud_amount, 2),
        "realized_recovery": round(recovered, 2),
        "review_spend": round(review_spend, 2),
        "realized_net_value": round(recovered - review_spend, 2),
        "net_value_per_review": round(
            (recovered - review_spend) / max(len(selected), 1), 2
        ),
    }


def _random_baseline(
    frame: pd.DataFrame,
    *,
    policy: BacktestPolicy,
    seed: int,
) -> dict[str, float | int | str]:
    rng = np.random.default_rng(seed)
    capacity = min(policy.capacity, len(frame))
    rows = []
    for _ in range(policy.random_trials):
        selected = rng.choice(len(frame), size=capacity, replace=False)
        rows.append(_realized_metrics(frame, selected, strategy="random", policy=policy))
    numeric_columns = [column for column in rows[0] if column != "strategy"]
    result: dict[str, float | int | str] = {"strategy": "random average"}
    for column in numeric_columns:
        values = np.asarray([float(row[column]) for row in rows])
        result[column] = round(float(values.mean()), 6)
    result["selected_claims"] = capacity
    result["confirmed_frauds"] = int(round(float(result["confirmed_frauds"])))
    return result


def run_temporal_backtest(
    frame: pd.DataFrame,
    *,
    training_config: TrainingConfig | None = None,
    policy: BacktestPolicy | None = None,
    seed: int = 42,
) -> TemporalBacktestResult:
    """Compare a rules-plus-ML policy with rules, ML-only, random, and oracle baselines."""

    policy = policy or BacktestPolicy()
    policy.validate()
    train, holdout, cutoff = temporal_train_holdout(
        frame, holdout_fraction=policy.holdout_fraction
    )
    bundle = train_model(train, config=training_config, seed=seed)
    model_scores = bundle.predict_proba(holdout)
    rule_scores = rules_baseline_score(holdout)
    hybrid_scores = (
        HYBRID_MODEL_WEIGHT * model_scores
        + (1 - HYBRID_MODEL_WEIGHT) * rule_scores
    )

    hybrid_selected = _top_value_indices(holdout, hybrid_scores, policy)
    model_selected = _top_value_indices(holdout, model_scores, policy)
    rules_selected = _top_value_indices(holdout, rule_scores, policy)
    fraud_amount = (
        holdout["claim_amount"].to_numpy(dtype=float)
        * holdout["fraud_label"].to_numpy(dtype=int)
    )
    oracle_selected = np.argsort(fraud_amount)[::-1][
        : min(policy.capacity, len(holdout))
    ]

    summary = pd.DataFrame(
        [
            _realized_metrics(
                holdout,
                hybrid_selected,
                strategy="ClaimForge hybrid",
                policy=policy,
            ),
            _realized_metrics(
                holdout,
                model_selected,
                strategy="ML-only challenger",
                policy=policy,
            ),
            _realized_metrics(
                holdout, rules_selected, strategy="rules baseline", policy=policy
            ),
            _random_baseline(holdout, policy=policy, seed=seed),
            _realized_metrics(
                holdout, oracle_selected, strategy="oracle upper bound", policy=policy
            ),
        ]
    )
    claimforge_row = summary.loc[
        summary["strategy"].eq("ClaimForge hybrid")
    ].iloc[0]
    rules_row = summary.loc[summary["strategy"].eq("rules baseline")].iloc[0]
    random_row = summary.loc[summary["strategy"].eq("random average")].iloc[0]
    summary["incremental_value_vs_rules"] = (
        summary["realized_net_value"] - float(rules_row["realized_net_value"])
    )
    summary["incremental_value_vs_random"] = (
        summary["realized_net_value"] - float(random_row["realized_net_value"])
    )

    scored = holdout.copy()
    scored["model_probability"] = model_scores
    scored["rules_probability"] = rule_scores
    scored["hybrid_probability"] = hybrid_scores
    scored["hybrid_selected"] = False
    scored["model_selected"] = False
    scored["rules_selected"] = False
    scored.loc[hybrid_selected, "hybrid_selected"] = True
    scored.loc[model_selected, "model_selected"] = True
    scored.loc[rules_selected, "rules_selected"] = True

    metrics: dict[str, float | int] = {
        "roc_auc": round(float(roc_auc_score(holdout["fraud_label"], model_scores)), 6),
        "average_precision": round(
            float(average_precision_score(holdout["fraud_label"], model_scores)), 6
        ),
        "fraud_rate": round(float(holdout["fraud_label"].mean()), 6),
        "hybrid_model_weight": HYBRID_MODEL_WEIGHT,
        "claimforge_incremental_value_vs_rules": round(
            float(claimforge_row["realized_net_value"] - rules_row["realized_net_value"]),
            2,
        ),
        "claimforge_incremental_value_vs_random": round(
            float(claimforge_row["realized_net_value"] - random_row["realized_net_value"]),
            2,
        ),
    }
    return TemporalBacktestResult(
        strategy_summary=summary,
        scored_holdout=scored,
        model_bundle=bundle,
        cutoff_date=cutoff,
        train_rows=len(train),
        holdout_rows=len(holdout),
        holdout_metrics=metrics,
        policy=dict(asdict(policy)),
    )
