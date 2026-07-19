from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from claimforge.data import generate_claims  # noqa: E402
from claimforge.decisioning import DecisionPolicy, capacity_frontier  # noqa: E402
from claimforge.investigation import (  # noqa: E402
    InvestigationPolicy,
    build_investigation_queue,
    queue_summary,
)
from claimforge.modeling import load_bundle, save_bundle, train_model  # noqa: E402
from claimforge.reporting import build_executive_report  # noqa: E402

ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "model.joblib"
SCORED_PATH = ARTIFACTS / "scored_claims.csv"

st.set_page_config(page_title="ClaimForge Business Case", page_icon="💼", layout="wide")


@st.cache_resource
def load_portfolio() -> tuple[object, pd.DataFrame]:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and SCORED_PATH.exists():
        return load_bundle(MODEL_PATH), pd.read_csv(SCORED_PATH)
    frame = generate_claims(12_000, seed=42)
    bundle = train_model(frame, seed=42)
    scored = frame.assign(fraud_probability=bundle.predict_proba(frame))
    save_bundle(bundle, MODEL_PATH)
    scored.to_csv(SCORED_PATH, index=False)
    return bundle, scored


bundle, scored = load_portfolio()
st.title("💼 Executive Business Case")
st.caption("Translate fraud scores into staffing, recovery, and investment decisions.")

with st.sidebar:
    st.header("Operating assumptions")
    review_cost = st.number_input("Cost per investigation", min_value=0.0, value=85.0, step=5.0)
    recovery_rate = st.slider("Recovery rate", 0.0, 1.0, 0.55, 0.05)
    minimum_probability = st.slider("Minimum score eligible for review", 0.0, 1.0, 0.05, 0.01)
    selected_capacity = st.number_input(
        "Selected team capacity", min_value=10, max_value=5_000, value=500, step=25
    )

policy = DecisionPolicy(
    review_cost=float(review_cost),
    recovery_rate=float(recovery_rate),
    minimum_probability=float(minimum_probability),
)
capacities = sorted({25, 50, 100, 250, 500, 750, 1_000, 1_500, int(selected_capacity)})
frontier = capacity_frontier(scored, scored.fraud_probability, capacities=capacities, policy=policy)
selected = frontier.loc[frontier.capacity.eq(int(selected_capacity))].iloc[0]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Selected investigations", f"{int(selected.selected_claims):,}")
k2.metric("Expected recovery", f"${selected.expected_recovery:,.0f}")
k3.metric("Expected net value", f"${selected.expected_net_value:,.0f}")
k4.metric("Recovery captured", f"{selected.expected_recovery_capture:.1%}")

left, right = st.columns([1.25, 1])
with left:
    value_chart = px.line(
        frontier,
        x="capacity",
        y="expected_net_value",
        markers=True,
        title="Expected net value by investigation capacity",
        labels={"capacity": "Investigation capacity", "expected_net_value": "Expected net value"},
    )
    value_chart.add_vline(x=int(selected_capacity), line_dash="dash")
    st.plotly_chart(value_chart, use_container_width=True)
with right:
    efficiency = px.line(
        frontier,
        x="capacity",
        y="net_value_per_review",
        markers=True,
        title="Marginal operating efficiency",
        labels={"capacity": "Investigation capacity", "net_value_per_review": "Net value per review"},
    )
    st.plotly_chart(efficiency, use_container_width=True)

queue = build_investigation_queue(
    scored,
    scored.fraud_probability,
    policy=InvestigationPolicy(
        capacity=int(selected_capacity),
        review_cost=float(review_cost),
        recovery_rate=float(recovery_rate),
        minimum_probability=float(minimum_probability),
    ),
)
summary = queue_summary(scored, scored.fraud_probability, queue, recovery_rate=float(recovery_rate))

st.subheader("Recommended operating plan")
st.success(
    f"Prioritize {summary['selected_claims']:,} claims. Under the selected assumptions, "
    f"the queue is expected to create ${summary['expected_net_value']:,.0f} after review cost "
    f"and capture {summary['expected_recovery_capture']:.1%} of recoverable value."
)
st.dataframe(
    queue[
        [
            "priority_rank",
            "claim_id",
            "fraud_probability",
            "claim_amount",
            "expected_recovery",
            "expected_net_value",
            "region",
            "channel",
            "reason_codes",
        ]
    ].head(100),
    hide_index=True,
    use_container_width=True,
)

report = build_executive_report(scored, bundle, policy=policy)
st.download_button(
    "Download client-ready executive report",
    data=report,
    file_name="claimforge_executive_report.html",
    mime="text/html",
    use_container_width=True,
)
