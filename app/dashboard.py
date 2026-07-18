from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from claimforge.data import generate_claims  # noqa: E402
from claimforge.investigation import (  # noqa: E402
    InvestigationPolicy,
    build_investigation_queue,
    queue_summary,
)
from claimforge.modeling import load_bundle, save_bundle, train_model  # noqa: E402
from claimforge.reserving import chain_ladder, generate_paid_triangle  # noqa: E402
from claimforge.risk import segment_performance, stress_test_portfolio  # noqa: E402

ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "model.joblib"
SCORED_PATH = ARTIFACTS / "scored_claims.csv"

st.set_page_config(page_title="ClaimForge", page_icon="🛡️", layout="wide")


@st.cache_resource
def bootstrap() -> tuple[object, pd.DataFrame]:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and SCORED_PATH.exists():
        bundle = load_bundle(MODEL_PATH)
        scored = pd.read_csv(SCORED_PATH)
        return bundle, scored
    frame = generate_claims(12_000, seed=42)
    bundle = train_model(frame, seed=42)
    probabilities = bundle.predict_proba(frame)
    scored = frame.assign(fraud_probability=probabilities)
    save_bundle(bundle, MODEL_PATH)
    scored.to_csv(SCORED_PATH, index=False)
    return bundle, scored


bundle, scored = bootstrap()

st.title("🛡️ ClaimForge")
st.caption("Insurance fraud detection, portfolio stress testing, and claims decision intelligence")

review_mask = scored["fraud_probability"] >= bundle.threshold
estimated_leakage = (scored["claim_amount"] * scored["fraud_probability"] * 0.42).sum()

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1.metric("Claims analyzed", f"{len(scored):,}")
kpi2.metric("Review queue", f"{review_mask.mean():.1%}")
kpi3.metric("Validation ROC-AUC", f"{bundle.metrics['roc_auc']:.3f}")
kpi4.metric("Fraud recall", f"{bundle.metrics['recall']:.1%}")
kpi5.metric("Expected leakage", f"${estimated_leakage:,.0f}")

(
    tab_overview,
    tab_queue,
    tab_segments,
    tab_stress,
    tab_reserve,
    tab_score,
    tab_model,
) = st.tabs(
    [
        "Command Center",
        "Investigation Queue",
        "Segment Risk",
        "Stress Lab",
        "Reserve Lab",
        "Score a Claim",
        "Model Card",
    ]
)

with tab_overview:
    left, right = st.columns([1.25, 1])
    with left:
        risk_hist = px.histogram(
            scored,
            x="fraud_probability",
            nbins=45,
            title="Fraud score distribution",
            labels={"fraud_probability": "Fraud probability"},
        )
        risk_hist.add_vline(
            x=bundle.threshold, line_dash="dash", annotation_text="review threshold"
        )
        st.plotly_chart(risk_hist, use_container_width=True)
    with right:
        sample = scored.sample(min(2_500, len(scored)), random_state=7).copy()
        sample["decision"] = (
            sample["fraud_probability"].ge(bundle.threshold).map({True: "review", False: "clear"})
        )
        scatter = px.scatter(
            sample,
            x="claim_amount",
            y="fraud_probability",
            color="decision",
            size="prior_claims",
            hover_data=["claim_id", "days_to_report", "region", "vehicle_type"],
            title="Claim amount vs. fraud risk",
        )
        st.plotly_chart(scatter, use_container_width=True)

    st.subheader("Operations snapshot")
    operations = pd.DataFrame(
        {
            "metric": [
                "Claims above critical risk (≥60%)",
                "High-value claims without police report",
                "Claims reported after 14 days",
                "Remote body shop claims (≥30 km)",
            ],
            "count": [
                int((scored.fraud_probability >= 0.60).sum()),
                int(
                    (
                        (scored.claim_amount / scored.coverage_limit >= 0.5) & ~scored.police_report
                    ).sum()
                ),
                int((scored.days_to_report >= 14).sum()),
                int((scored.body_shop_distance_km >= 30).sum()),
            ],
        }
    )
    operations["share"] = operations["count"] / len(scored)
    st.dataframe(operations, hide_index=True, use_container_width=True)

with tab_queue:
    st.subheader("Capacity-constrained investigation queue")
    q1, q2, q3 = st.columns(3)
    capacity = q1.number_input("Daily review capacity", min_value=10, max_value=2000, value=500)
    review_cost = q2.number_input("Review cost per claim", min_value=0.0, value=85.0)
    recovery_rate = q3.slider("Expected recovery rate", 0.0, 1.0, 0.55, 0.05)
    policy = InvestigationPolicy(
        capacity=int(capacity),
        review_cost=float(review_cost),
        recovery_rate=float(recovery_rate),
    )
    queue = build_investigation_queue(scored, scored.fraud_probability, policy=policy)
    summary = queue_summary(
        scored,
        scored.fraud_probability,
        queue,
        recovery_rate=float(recovery_rate),
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Claims selected", f"{summary['selected_claims']:,}")
    m2.metric("Expected recovery", f"${summary['expected_recovery']:,.0f}")
    m3.metric("Expected net value", f"${summary['expected_net_value']:,.0f}")
    m4.metric("Recovery captured", f"{summary['expected_recovery_capture']:.1%}")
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
        ],
        hide_index=True,
        use_container_width=True,
        column_config={
            "fraud_probability": st.column_config.ProgressColumn(
                format="%.1%%", min_value=0, max_value=1
            ),
            "claim_amount": st.column_config.NumberColumn(format="$%.0f"),
            "expected_recovery": st.column_config.NumberColumn(format="$%.0f"),
            "expected_net_value": st.column_config.NumberColumn(format="$%.0f"),
        },
    )

with tab_segments:
    segment = st.selectbox(
        "Segment portfolio by", ["region", "channel", "vehicle_type", "coverage_type"]
    )
    report = segment_performance(scored, scored.fraud_probability, segment=segment)
    chart = px.bar(
        report,
        x=segment,
        y="risk_adjusted_loss_ratio",
        hover_data=["claims", "mean_fraud_probability", "expected_fraud_leakage"],
        title="Risk-adjusted loss ratio by segment",
    )
    st.plotly_chart(chart, use_container_width=True)
    st.dataframe(report, hide_index=True, use_container_width=True)

with tab_stress:
    st.subheader("Portfolio stress testing")
    stress = stress_test_portfolio(scored, scored.fraud_probability)
    chart = px.bar(
        stress,
        x="name",
        y="incremental_loss",
        text_auto=".2s",
        title="Incremental expected loss under stress",
        labels={"name": "Scenario", "incremental_loss": "Incremental loss"},
    )
    st.plotly_chart(chart, use_container_width=True)
    st.dataframe(stress, hide_index=True, use_container_width=True)

with tab_reserve:
    st.subheader("Actuarial reserve lab")
    origin_periods = st.slider("Origin periods", 6, 15, 10)
    triangle = generate_paid_triangle(origin_periods, seed=42)
    reserve = chain_ladder(triangle)
    r1, r2, r3 = st.columns(3)
    r1.metric("Latest cumulative paid", f"${reserve.total_latest:,.0f}")
    r2.metric("Projected ultimate", f"${reserve.total_ultimate:,.0f}")
    r3.metric("Indicated reserve", f"${reserve.total_reserve:,.0f}")
    heatmap_data = triangle.reset_index().melt(
        id_vars="origin_year",
        var_name="development_period",
        value_name="cumulative_paid",
    )
    heatmap = px.density_heatmap(
        heatmap_data.dropna(),
        x="development_period",
        y="origin_year",
        z="cumulative_paid",
        histfunc="avg",
        text_auto=".2s",
        title="Observed cumulative paid-loss triangle",
    )
    st.plotly_chart(heatmap, use_container_width=True)
    left, right = st.columns([1.4, 1])
    with left:
        st.dataframe(
            reserve.origin_summary.reset_index(),
            hide_index=True,
            use_container_width=True,
        )
    with right:
        st.dataframe(
            reserve.development_factors.reset_index(),
            hide_index=True,
            use_container_width=True,
        )

with tab_score:
    st.subheader("Interactive claim triage")
    with st.form("single_claim"):
        c1, c2, c3 = st.columns(3)
        with c1:
            claim_amount = st.number_input(
                "Claim amount", min_value=100.0, value=12_500.0, step=500.0
            )
            repair_estimate = st.number_input(
                "Repair estimate", min_value=0.0, value=9_500.0, step=500.0
            )
            annual_premium = st.number_input("Annual premium", min_value=100.0, value=1_150.0)
            coverage_limit = st.selectbox(
                "Coverage limit", [25_000, 50_000, 100_000, 250_000, 500_000], index=2
            )
            deductible = st.selectbox("Deductible", [0, 250, 500, 1_000, 2_000], index=2)
        with c2:
            days_to_report = st.slider("Days to report", 0, 90, 8)
            body_shop_distance = st.slider("Body shop distance (km)", 0.0, 180.0, 18.0)
            prior_claims = st.slider("Prior claims", 0, 8, 1)
            policy_tenure = st.slider("Policy tenure (months)", 0, 240, 24)
            customer_age = st.slider("Customer age", 18, 88, 42)
        with c3:
            vehicle_age = st.slider("Vehicle age", 0, 28, 5)
            region = st.selectbox("Region", ["northeast", "midwest", "south", "west"])
            channel = st.selectbox("Channel", ["agent", "direct", "partner"])
            vehicle_type = st.selectbox("Vehicle type", ["sedan", "suv", "truck", "luxury", "ev"])
            coverage_type = st.selectbox(
                "Coverage type", ["liability", "collision", "comprehensive"]
            )
            police_report = st.checkbox("Police report filed", value=True)
            weekend_claim = st.checkbox("Weekend claim", value=False)
        submitted = st.form_submit_button("Score claim", use_container_width=True)

    if submitted:
        payload = {
            "policy_tenure_months": policy_tenure,
            "customer_age": customer_age,
            "vehicle_age": vehicle_age,
            "annual_premium": annual_premium,
            "coverage_limit": float(coverage_limit),
            "deductible": float(deductible),
            "prior_claims": prior_claims,
            "days_to_report": days_to_report,
            "repair_estimate": repair_estimate,
            "claim_amount": claim_amount,
            "body_shop_distance_km": body_shop_distance,
            "police_report": police_report,
            "weekend_claim": weekend_claim,
            "region": region,
            "channel": channel,
            "vehicle_type": vehicle_type,
            "coverage_type": coverage_type,
            "weather_severity": 0,
            "injury_count": 0,
            "witness_count": 1,
        }
        probability = float(bundle.predict_proba(pd.DataFrame([payload]))[0])
        decision = "MANUAL REVIEW" if probability >= bundle.threshold else "AUTO CLEAR"
        st.metric("Fraud probability", f"{probability:.1%}", decision)
        st.progress(probability)

with tab_model:
    st.subheader("Model governance card")
    left, right = st.columns(2)
    with left:
        st.json(
            {
                "model_version": bundle.model_version,
                "created_at": bundle.created_at,
                "decision_threshold": bundle.threshold,
                "metrics": bundle.metrics,
            }
        )
    with right:
        importance = pd.DataFrame(bundle.top_features)
        if not importance.empty:
            fig = px.bar(
                importance.sort_values("importance"),
                x="importance",
                y="feature",
                orientation="h",
                title="Permutation feature importance",
            )
            st.plotly_chart(fig, use_container_width=True)
    st.download_button(
        "Download model metrics",
        data=json.dumps(bundle.metrics, indent=2),
        file_name="claimforge_metrics.json",
        mime="application/json",
    )
