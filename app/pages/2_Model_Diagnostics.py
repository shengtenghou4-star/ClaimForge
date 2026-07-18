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

from claimforge.decisioning import calibration_table, lift_table, threshold_frontier  # noqa: E402
from claimforge.modeling import load_bundle  # noqa: E402

ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "model.joblib"
SCORED_PATH = ARTIFACTS / "scored_claims.csv"

st.set_page_config(page_title="ClaimForge Diagnostics", page_icon="📈", layout="wide")
st.title("📈 Model Diagnostics")
st.caption("Lift, calibration, threshold economics, and governance evidence for model review.")

if not MODEL_PATH.exists() or not SCORED_PATH.exists():
    st.error("Run `claimforge demo` or open the main dashboard first to create demo artifacts.")
    st.stop()

bundle = load_bundle(MODEL_PATH)
scored = pd.read_csv(SCORED_PATH)
if "fraud_label" not in scored:
    st.error("Ground-truth labels are required for validation diagnostics.")
    st.stop()

lift = lift_table(scored.fraud_label, scored.fraud_probability, claim_amounts=scored.claim_amount)
calibration = calibration_table(scored.fraud_label, scored.fraud_probability)
frontier = threshold_frontier(scored.fraud_label, scored.fraud_probability, scored.claim_amount)

k1, k2, k3, k4 = st.columns(4)
k1.metric("ROC-AUC", f"{bundle.metrics['roc_auc']:.3f}")
k2.metric("Average precision", f"{bundle.metrics['average_precision']:.3f}")
k3.metric("Recall", f"{bundle.metrics['recall']:.1%}")
k4.metric("Decision threshold", f"{bundle.threshold:.3f}")

left, right = st.columns(2)
with left:
    gains = px.line(
        lift,
        x="cumulative_claim_share",
        y="cumulative_fraud_capture",
        markers=True,
        title="Cumulative gains curve",
        labels={"cumulative_claim_share": "Claims reviewed", "cumulative_fraud_capture": "Fraud captured"},
    )
    gains.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dot"})
    st.plotly_chart(gains, use_container_width=True)
with right:
    calibration_chart = px.scatter(
        calibration,
        x="mean_predicted_probability",
        y="observed_fraud_rate",
        size="claims",
        hover_data=["score_band", "calibration_gap"],
        title="Probability calibration",
        labels={"mean_predicted_probability": "Mean predicted probability", "observed_fraud_rate": "Observed fraud rate"},
    )
    calibration_chart.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dot"})
    st.plotly_chart(calibration_chart, use_container_width=True)

st.subheader("Threshold economics")
threshold_chart = px.line(
    frontier,
    x="threshold",
    y=["realized_net_value", "review_spend"],
    title="Realized validation economics by decision threshold",
    labels={"value": "Value", "variable": "Metric"},
)
threshold_chart.add_vline(x=bundle.threshold, line_dash="dash", annotation_text="selected")
st.plotly_chart(threshold_chart, use_container_width=True)

best = frontier.loc[frontier.realized_net_value.idxmax()]
st.info(
    f"The validation-value maximum occurs near threshold {best.threshold:.2f}, with "
    f"{best.review_rate:.1%} of claims reviewed and ${best.realized_net_value:,.0f} realized net value."
)

left, right = st.columns(2)
with left:
    st.subheader("Lift table")
    st.dataframe(lift, hide_index=True, use_container_width=True)
with right:
    st.subheader("Calibration table")
    st.dataframe(calibration, hide_index=True, use_container_width=True)
