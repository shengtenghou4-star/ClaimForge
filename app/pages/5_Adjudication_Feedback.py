from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from claimforge.case_evidence import EvidenceStore  # noqa: E402
from claimforge.casework import CaseStore  # noqa: E402
from claimforge.modeling import load_bundle  # noqa: E402

ARTIFACTS = ROOT / "artifacts"
DB_PATH = Path(os.getenv("CLAIMFORGE_DB_PATH", str(ARTIFACTS / "claimforge.db")))
MODEL_PATH = Path(os.getenv("CLAIMFORGE_MODEL_PATH", str(ARTIFACTS / "model.joblib")))
SCORED_PATH = ARTIFACTS / "scored_claims.csv"

st.set_page_config(page_title="ClaimForge Feedback", page_icon="🔁", layout="wide")
st.title("🔁 Adjudication Feedback Loop")
st.caption(
    "Immutable scoring evidence, conservative outcome labels, lineage coverage, and exportable "
    "feedback for offline model review."
)


@st.cache_resource
def stores() -> tuple[CaseStore, EvidenceStore]:
    case_store = CaseStore(DB_PATH)
    return case_store, EvidenceStore(DB_PATH)


case_store, evidence_store = stores()
cases = case_store.list_cases(limit=1_000)

covered = 0
for case in cases:
    try:
        evidence_store.get(str(case["id"]))
        covered += 1
    except KeyError:
        pass

coverage = covered / max(len(cases), 1)
summary = evidence_store.feedback_summary()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Cases", f"{len(cases):,}")
k2.metric("Evidence coverage", f"{coverage:.1%}")
k3.metric("Adjudicated", f"{summary['adjudicated_cases']:,}")
k4.metric("Positive labels", f"{summary['positive_cases']:,}")
k5.metric("Feedback positive rate", f"{summary['positive_rate']:.1%}")

with st.expander("Backfill immutable evidence for existing queue cases", expanded=coverage < 1):
    st.write(
        "This operation matches cases to the original scored portfolio by claim ID. Existing "
        "snapshots are never overwritten. The synthetic hidden label is removed before storage."
    )
    if not SCORED_PATH.exists():
        st.warning("Generate the demo package first so artifacts/scored_claims.csv exists.")
    elif st.button("Backfill missing evidence snapshots", type="primary", use_container_width=True):
        scored = pd.read_csv(SCORED_PATH)
        by_claim = {str(row["claim_id"]): row.to_dict() for _, row in scored.iterrows()}
        model_version = load_bundle(MODEL_PATH).model_version if MODEL_PATH.exists() else "unknown"
        created = 0
        unmatched = 0
        for case in cases:
            claim_id = str(case["claim_id"])
            payload = by_claim.get(claim_id)
            if payload is None:
                unmatched += 1
                continue
            result = evidence_store.put(
                case_id=str(case["id"]),
                claim_id=claim_id,
                payload=payload,
                model_version=model_version,
                source="streamlit-backfill",
            )
            created += int(bool(result["created"]))
        st.success(f"Created {created} snapshots; {unmatched} cases had no matching source row.")
        st.rerun()

records = evidence_store.feedback_records()
if not records:
    st.info(
        "No conservative feedback labels are available yet. Move investigated cases to "
        "cleared/legitimate or recovered/suspected_fraud to create adjudicated evidence."
    )
    st.stop()

feedback = pd.DataFrame(records)
threshold = load_bundle(MODEL_PATH).threshold if MODEL_PATH.exists() else 0.5
feedback["predicted_positive"] = feedback["original_model_probability"].ge(threshold).astype(int)
feedback["outcome"] = feedback["adjudicated_label"].map({1: "confirmed positive", 0: "confirmed negative"})
feedback["correct"] = feedback["predicted_positive"].eq(feedback["adjudicated_label"])

true_positive = int(((feedback.predicted_positive == 1) & (feedback.adjudicated_label == 1)).sum())
false_positive = int(((feedback.predicted_positive == 1) & (feedback.adjudicated_label == 0)).sum())
false_negative = int(((feedback.predicted_positive == 0) & (feedback.adjudicated_label == 1)).sum())
true_negative = int(((feedback.predicted_positive == 0) & (feedback.adjudicated_label == 0)).sum())
precision = true_positive / max(true_positive + false_positive, 1)
recall = true_positive / max(true_positive + false_negative, 1)
accuracy = (true_positive + true_negative) / max(len(feedback), 1)

st.subheader("Observed adjudication evidence")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Observed precision", f"{precision:.1%}")
m2.metric("Observed recall", f"{recall:.1%}")
m3.metric("Observed accuracy", f"{accuracy:.1%}")
m4.metric("Decision threshold", f"{threshold:.1%}")

if len(feedback) < 100:
    st.warning(
        "The adjudicated sample is small. Treat these metrics as workflow diagnostics, not a "
        "model-performance claim."
    )
if summary["positive_rate"] < 0.02 or summary["positive_rate"] > 0.50:
    st.warning(
        "Feedback class balance is extreme. Check referral-policy selection effects and label "
        "maturity before retraining."
    )
if coverage < 0.90:
    st.warning("Evidence lineage is incomplete. Backfill snapshots before using feedback offline.")

left, right = st.columns(2)
with left:
    distribution = px.histogram(
        feedback,
        x="original_model_probability",
        color="outcome",
        nbins=30,
        barmode="overlay",
        title="Original score distribution by adjudicated outcome",
        labels={"original_model_probability": "Original fraud probability"},
    )
    distribution.add_vline(x=threshold, line_dash="dash", annotation_text="threshold")
    st.plotly_chart(distribution, use_container_width=True)
with right:
    confusion = pd.DataFrame(
        {
            "Predicted clear": [true_negative, false_negative],
            "Predicted review": [false_positive, true_positive],
        },
        index=["Adjudicated negative", "Adjudicated positive"],
    )
    st.markdown("**Observed confusion matrix**")
    st.dataframe(confusion, use_container_width=True)
    st.caption(
        "Because only investigated/adjudicated cases receive outcomes, this matrix is subject "
        "to selective-label bias and does not represent the full portfolio."
    )

st.subheader("Lineage-ready feedback records")
visible = [
    "case_id",
    "claim_id",
    "adjudicated_label",
    "label_source",
    "disposition",
    "original_model_probability",
    "model_version",
    "payload_sha256",
    "adjudicated_at",
]
st.dataframe(feedback[visible], hide_index=True, use_container_width=True)

st.download_button(
    "Download adjudicated feedback CSV",
    data=feedback.to_csv(index=False),
    file_name="claimforge_adjudicated_feedback.csv",
    mime="text/csv",
    type="primary",
    use_container_width=True,
)

with st.expander("Retraining guardrails"):
    st.markdown(
        """
- Do not train directly on a small, selectively investigated feedback sample.
- Preserve the original model version, score, payload hash, and adjudication timestamp.
- Define label maturity windows before treating unresolved claims as negative.
- Use inverse-propensity, randomized review, or other approved methods to address selective labels.
- Re-run strict out-of-time economic validation before promoting any challenger.
- Keep the prior champion available for rollback and compare realized value, not only ROC-AUC.
"""
    )
