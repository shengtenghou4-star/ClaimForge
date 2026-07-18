from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from claimforge.backtest_reporting import build_backtest_report  # noqa: E402
from claimforge.backtesting import BacktestPolicy, run_temporal_backtest  # noqa: E402
from claimforge.config import TrainingConfig  # noqa: E402
from claimforge.data import generate_claims  # noqa: E402

ARTIFACTS = ROOT / "artifacts"

st.set_page_config(page_title="ClaimForge Backtest", page_icon="⏱️", layout="wide")
st.title("⏱️ Operational Backtest")
st.caption(
    "Strict out-of-time comparison of the rules-plus-ML champion, ML-only challenger, "
    "legacy rules, random selection, and an oracle upper bound."
)

with st.sidebar:
    st.header("Backtest policy")
    capacity = st.number_input(
        "Review capacity", min_value=25, max_value=1_000, value=200, step=25
    )
    review_cost = st.number_input(
        "Review cost", min_value=0.0, value=85.0, step=5.0
    )
    recovery_rate = st.slider("Recovery rate", 0.0, 1.0, 0.55, 0.05)
    holdout_fraction = st.slider("Out-of-time holdout", 0.10, 0.50, 0.25, 0.05)


@st.cache_resource(show_spinner="Running out-of-time validation…")
def run_backtest(
    capacity_value: int,
    review_cost_value: float,
    recovery_rate_value: float,
    holdout_value: float,
):
    scored_path = ARTIFACTS / "scored_claims.csv"
    if scored_path.exists():
        frame = pd.read_csv(scored_path)
    else:
        frame = generate_claims(8_000, seed=42)
    if "claim_date" not in frame:
        frame = generate_claims(max(len(frame), 5_000), seed=42)
    return run_temporal_backtest(
        frame,
        training_config=TrainingConfig(max_iter=140, max_leaf_nodes=25),
        policy=BacktestPolicy(
            capacity=capacity_value,
            review_cost=review_cost_value,
            recovery_rate=recovery_rate_value,
            holdout_fraction=holdout_value,
            random_trials=100,
        ),
        seed=42,
    )


result = run_backtest(
    int(capacity),
    float(review_cost),
    float(recovery_rate),
    float(holdout_fraction),
)
summary = result.strategy_summary.copy()
hybrid = summary.loc[summary.strategy.eq("ClaimForge hybrid")].iloc[0]
rules = summary.loc[summary.strategy.eq("rules baseline")].iloc[0]
random = summary.loc[summary.strategy.eq("random average")].iloc[0]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Cutoff date", result.cutoff_date)
k2.metric("Holdout ROC-AUC", f"{result.holdout_metrics['roc_auc']:.3f}")
k3.metric("Fraud amount captured", f"{hybrid.fraud_amount_capture:.1%}")
k4.metric("Realized net value", f"${hybrid.realized_net_value:,.0f}")

incremental_rules = float(hybrid.realized_net_value - rules.realized_net_value)
incremental_random = float(hybrid.realized_net_value - random.realized_net_value)
if incremental_rules >= 0:
    st.success(
        f"The hybrid created ${incremental_rules:,.0f} more realized value than the rules "
        f"baseline and ${incremental_random:,.0f} more than random selection."
    )
else:
    st.warning(
        f"The hybrid trailed the rules baseline by ${abs(incremental_rules):,.0f}, while "
        f"still exceeding random selection by ${incremental_random:,.0f}. Under these "
        "assumptions, the challenger has not earned full replacement of the rules policy."
    )

left, right = st.columns(2)
with left:
    value_chart = px.bar(
        summary,
        x="strategy",
        y="realized_net_value",
        color="strategy",
        title="Realized net value on later claims",
        labels={"strategy": "Strategy", "realized_net_value": "Realized net value"},
    )
    st.plotly_chart(value_chart, use_container_width=True)
with right:
    capture_chart = px.bar(
        summary,
        x="strategy",
        y="fraud_amount_capture",
        color="strategy",
        title="Fraud amount captured",
        labels={"strategy": "Strategy", "fraud_amount_capture": "Amount capture"},
    )
    capture_chart.update_yaxes(tickformat=".0%")
    st.plotly_chart(capture_chart, use_container_width=True)

st.subheader("Strategy evidence")
display_summary = summary.copy()
percentage_columns = ["precision", "fraud_case_capture", "fraud_amount_capture"]
display_summary[percentage_columns] = display_summary[percentage_columns] * 100
st.dataframe(
    display_summary,
    hide_index=True,
    use_container_width=True,
    column_config={
        "precision": st.column_config.NumberColumn(format="%.1f%%"),
        "fraud_case_capture": st.column_config.NumberColumn(format="%.1f%%"),
        "fraud_amount_capture": st.column_config.NumberColumn(format="%.1f%%"),
        "realized_net_value": st.column_config.NumberColumn(format="$%.0f"),
        "net_value_per_review": st.column_config.NumberColumn(format="$%.0f"),
        "incremental_value_vs_rules": st.column_config.NumberColumn(format="$%.0f"),
        "incremental_value_vs_random": st.column_config.NumberColumn(format="$%.0f"),
    },
)

report = build_backtest_report(result)
left, right = st.columns(2)
with left:
    st.download_button(
        "Download backtest report",
        data=report,
        file_name="claimforge_backtest_report.html",
        mime="text/html",
        use_container_width=True,
    )
with right:
    st.download_button(
        "Download backtest metrics",
        data=json.dumps(result.holdout_metrics, indent=2),
        file_name="claimforge_backtest_metrics.json",
        mime="application/json",
        use_container_width=True,
    )

with st.expander("Why a hybrid policy?"):
    st.write(
        "The champion keeps a transparent five-rule referral score and adds a 25% machine-"
        "learning component. That creates a conservative migration path: preserve expert "
        "controls, use ML to rank nonlinear cases, and require out-of-time economic evidence "
        "before replacing the existing policy."
    )
