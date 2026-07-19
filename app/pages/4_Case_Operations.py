from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from claimforge.casework import ALLOWED_TRANSITIONS, CASE_STATUSES, CaseStore  # noqa: E402
from claimforge.data import generate_claims  # noqa: E402
from claimforge.explainability import explain_claim  # noqa: E402
from claimforge.investigation import InvestigationPolicy, build_investigation_queue  # noqa: E402
from claimforge.modeling import load_bundle, save_bundle, train_model  # noqa: E402
from claimforge.risk import risk_band  # noqa: E402

ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "model.joblib"
SCORED_PATH = ARTIFACTS / "scored_claims.csv"
DB_PATH = ARTIFACTS / "claimforge.db"

st.set_page_config(page_title="ClaimForge Case Operations", page_icon="🗂️", layout="wide")
st.title("🗂️ Investigation Case Operations")
st.caption(
    "Persistent case intake, assignment, workflow transitions, notes, optimistic locking, "
    "and immutable audit evidence."
)


@st.cache_resource
def case_store() -> CaseStore:
    return CaseStore(DB_PATH)


@st.cache_resource(show_spinner="Preparing scored claims…")
def scored_portfolio() -> pd.DataFrame:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and SCORED_PATH.exists():
        bundle = load_bundle(MODEL_PATH)
        frame = pd.read_csv(SCORED_PATH)
        if "fraud_probability" not in frame:
            frame["fraud_probability"] = bundle.predict_proba(frame)
        return frame
    frame = generate_claims(8_000, seed=42)
    bundle = train_model(frame, seed=42)
    frame = frame.assign(fraud_probability=bundle.predict_proba(frame))
    save_bundle(bundle, MODEL_PATH)
    frame.to_csv(SCORED_PATH, index=False)
    return frame


store = case_store()
portfolio = scored_portfolio()
metrics = store.metrics()

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total cases", f"{metrics['total_cases']:,}")
m2.metric("Open cases", f"{metrics['open_cases']:,}")
m3.metric("Overdue", f"{metrics['overdue_cases']:,}")
m4.metric("Expected case value", f"${metrics['expected_net_value']:,.0f}")
m5.metric("Recovered value", f"${metrics['recovered_value']:,.0f}")

with st.expander("Import highest-value claims into the case queue", expanded=metrics["total_cases"] == 0):
    c1, c2, c3, c4 = st.columns(4)
    capacity = c1.number_input("Claims to import", min_value=10, max_value=1_000, value=100, step=10)
    review_cost = c2.number_input("Review cost", min_value=0.0, value=85.0, step=5.0)
    recovery_rate = c3.slider("Recovery rate", 0.0, 1.0, 0.55, 0.05)
    default_assignee = c4.text_input("Default assignee", value="")
    if st.button("Build persistent investigation queue", type="primary", use_container_width=True):
        queue = build_investigation_queue(
            portfolio,
            portfolio["fraud_probability"],
            policy=InvestigationPolicy(
                capacity=int(capacity),
                review_cost=float(review_cost),
                recovery_rate=float(recovery_rate),
            ),
        )
        due_at = (datetime.now(UTC) + timedelta(days=5)).isoformat()
        seeds = []
        for _, row in queue.iterrows():
            probability = float(row["fraud_probability"])
            seeds.append(
                {
                    "claim_id": str(row["claim_id"]),
                    "fraud_probability": probability,
                    "claim_amount": float(row["claim_amount"]),
                    "expected_net_value": float(row["expected_net_value"]),
                    "risk_band": risk_band(probability),
                    "reason_codes": explain_claim(row),
                    "assignee": default_assignee.strip() or None,
                    "priority": 1 if probability >= 0.60 else 2 if probability >= 0.30 else 3,
                    "due_at": due_at,
                }
            )
        result = store.bulk_create(seeds, actor="streamlit-import", skip_duplicates=True)
        st.success(
            f"Created {len(result['created'])} cases; skipped {len(result['duplicates'])} duplicates."
        )
        st.rerun()

st.subheader("Work queue")
f1, f2, f3 = st.columns(3)
status_filter = f1.selectbox("Status", ["all", *CASE_STATUSES])
assignee_options = [
    "all",
    "unassigned",
    *sorted(
        {
            str(row["assignee"])
            for row in store.list_cases(limit=1_000)
            if row.get("assignee")
        }
    ),
]
assignee_filter = f2.selectbox("Assignee", assignee_options)
risk_filter = f3.selectbox("Risk band", ["all", "critical", "high", "medium", "low"])

cases = store.list_cases(
    status=None if status_filter == "all" else status_filter,
    assignee=None if assignee_filter in {"all", "unassigned"} else assignee_filter,
    risk_band=None if risk_filter == "all" else risk_filter,
    limit=1_000,
)
if assignee_filter == "unassigned":
    cases = [case for case in cases if not case.get("assignee")]

if not cases:
    st.info("No cases match the current filters.")
    st.stop()

case_frame = pd.DataFrame(cases)
visible_columns = [
    "id",
    "claim_id",
    "status",
    "priority",
    "risk_band",
    "fraud_probability",
    "claim_amount",
    "expected_net_value",
    "assignee",
    "due_at",
    "version",
]
st.dataframe(
    case_frame[visible_columns],
    hide_index=True,
    use_container_width=True,
    column_config={
        "fraud_probability": st.column_config.ProgressColumn(format="%.1%%", min_value=0, max_value=1),
        "claim_amount": st.column_config.NumberColumn(format="$%.0f"),
        "expected_net_value": st.column_config.NumberColumn(format="$%.0f"),
    },
)

selected_id = st.selectbox(
    "Open case",
    [case["id"] for case in cases],
    format_func=lambda case_id: next(
        f"{case['claim_id']} · {case['status']} · ${case['expected_net_value']:,.0f} expected value"
        for case in cases
        if case["id"] == case_id
    ),
)
case = store.get_case(selected_id)

st.divider()
left, right = st.columns([1.15, 0.85])
with left:
    st.subheader(f"Case {case['id']}")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Fraud probability", f"{case['fraud_probability']:.1%}")
    d2.metric("Claim amount", f"${case['claim_amount']:,.0f}")
    d3.metric("Expected value", f"${case['expected_net_value']:,.0f}")
    d4.metric("Version", case["version"])
    st.write(
        {
            "claim_id": case["claim_id"],
            "status": case["status"],
            "priority": case["priority"],
            "assignee": case["assignee"] or "unassigned",
            "disposition": case["disposition"],
            "due_at": case["due_at"],
            "updated_at": case["updated_at"],
        }
    )
    st.markdown("**Risk reasons**")
    reason_frame = pd.DataFrame(case["reason_codes"])
    if reason_frame.empty:
        st.caption("No deterministic reason code fired; risk is driven by model interactions.")
    else:
        st.dataframe(reason_frame, hide_index=True, use_container_width=True)

with right:
    st.subheader("Advance workflow")
    allowed = sorted(ALLOWED_TRANSITIONS[str(case["status"])])
    with st.form("transition_case"):
        next_status = st.selectbox("Next status", allowed)
        actor = st.text_input("Actor", value=case.get("assignee") or "investigator")
        assignee = st.text_input("Assignee", value=case.get("assignee") or "")
        priority = st.slider("Priority", 1, 5, int(case["priority"]))
        disposition = st.selectbox(
            "Disposition",
            [
                "not_set",
                "suspected_fraud",
                "legitimate",
                "duplicate",
                "insufficient_evidence",
                "settled",
            ],
            index=[
                "not_set",
                "suspected_fraud",
                "legitimate",
                "duplicate",
                "insufficient_evidence",
                "settled",
            ].index(case["disposition"]),
        )
        transition_note = st.text_area("Transition note")
        submitted = st.form_submit_button("Commit transition", type="primary", use_container_width=True)
    if submitted:
        try:
            store.transition_case(
                selected_id,
                status=next_status,
                actor=actor.strip() or "investigator",
                assignee=assignee.strip() or None,
                priority=priority,
                disposition=disposition,
                note=transition_note.strip() or None,
                expected_version=int(case["version"]),
            )
            st.success("Case updated with an auditable versioned transition.")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

st.subheader("Investigation notes")
with st.form("add_note"):
    n1, n2 = st.columns([0.25, 0.75])
    note_author = n1.text_input("Author", value=case.get("assignee") or "investigator")
    note_body = n2.text_area("Note")
    add_note = st.form_submit_button("Add note", use_container_width=True)
if add_note:
    try:
        store.add_note(selected_id, author=note_author.strip(), body=note_body)
        st.success("Note added.")
        st.rerun()
    except Exception as exc:
        st.error(str(exc))

notes = pd.DataFrame(case["notes"])
if notes.empty:
    st.caption("No notes have been recorded.")
else:
    st.dataframe(notes[["created_at", "author", "body"]], hide_index=True, use_container_width=True)

with st.expander("Immutable audit log"):
    audit = pd.DataFrame(store.audit_log(selected_id))
    st.dataframe(
        audit[["id", "created_at", "actor", "action"]],
        hide_index=True,
        use_container_width=True,
    )
