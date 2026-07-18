from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .decisioning import DecisionPolicy, calibration_table, classification_diagnostics, lift_table
from .governance import build_model_manifest
from .investigation import InvestigationPolicy, build_investigation_queue, queue_summary
from .risk import segment_performance, stress_test_portfolio


def _money(value: float) -> str:
    return f"${value:,.0f}"


def _percent(value: float) -> str:
    return f"{value:.1%}"


def _table(frame: pd.DataFrame, *, max_rows: int = 15) -> str:
    if frame.empty:
        return '<p class="muted">No rows available.</p>'
    return frame.head(max_rows).to_html(index=False, border=0, classes="data-table", escape=True)


def _bar_svg(labels: list[str], values: list[float], *, width: int = 780, height: int = 280) -> str:
    if not values:
        return ""
    maximum = max(max(values), 1e-9)
    left = 180
    top = 18
    row_height = max(28, int((height - top * 2) / max(len(values), 1)))
    usable = width - left - 90
    elements = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="bar chart">']
    for index, (label, value) in enumerate(zip(labels, values, strict=True)):
        y = top + index * row_height
        bar_width = max(2.0, usable * value / maximum)
        elements.append(f'<text x="0" y="{y + 16}" class="svg-label">{escape(str(label)[:27])}</text>')
        elements.append(f'<rect x="{left}" y="{y}" width="{bar_width:.2f}" height="18" rx="5" class="bar" />')
        elements.append(f'<text x="{left + bar_width + 8:.2f}" y="{y + 15}" class="svg-value">{value:,.2f}</text>')
    elements.append("</svg>")
    return "".join(elements)


def _kpi(label: str, value: str, note: str = "") -> str:
    return (
        '<div class="kpi">'
        f'<div class="kpi-label">{escape(label)}</div>'
        f'<div class="kpi-value">{escape(value)}</div>'
        f'<div class="kpi-note">{escape(note)}</div>'
        "</div>"
    )


def build_executive_report(
    frame: pd.DataFrame,
    bundle: Any,
    *,
    policy: DecisionPolicy | None = None,
    title: str = "ClaimForge Executive Claims Risk Report",
) -> str:
    """Build a portable, self-contained HTML report suitable for client delivery."""

    if frame.empty:
        raise ValueError("frame cannot be empty")
    policy = policy or DecisionPolicy()
    policy.validate()
    probabilities = (
        frame["fraud_probability"].to_numpy(dtype=float)
        if "fraud_probability" in frame
        else np.asarray(bundle.predict_proba(frame), dtype=float)
    )
    if len(probabilities) != len(frame):
        raise ValueError("bundle returned an invalid probability vector")

    investigation_policy = InvestigationPolicy(
        capacity=min(500, len(frame)),
        review_cost=policy.review_cost,
        recovery_rate=policy.recovery_rate,
        minimum_probability=policy.minimum_probability,
    )
    queue = build_investigation_queue(frame, probabilities, policy=investigation_policy)
    queue_stats = queue_summary(frame, probabilities, queue, recovery_rate=policy.recovery_rate)
    segments = segment_performance(frame, probabilities, segment="region")
    stress = stress_test_portfolio(frame, probabilities)
    leakage = float((frame["claim_amount"].to_numpy(dtype=float) * probabilities * 0.42).sum())
    flagged = probabilities >= float(getattr(bundle, "threshold", 0.5))
    manifest = build_model_manifest(bundle, frame)
    model_metrics = getattr(bundle, "metrics", {})

    diagnostics_html = '<p class="muted">Ground-truth labels were not supplied.</p>'
    lift_html = diagnostics_html
    calibration_html = diagnostics_html
    if "fraud_label" in frame:
        diagnostics = classification_diagnostics(
            frame["fraud_label"],
            probabilities,
            threshold=float(getattr(bundle, "threshold", 0.5)),
            claim_amounts=frame["claim_amount"],
            policy=policy,
        )
        diagnostics_html = "".join(
            [
                _kpi("Observed precision", _percent(float(diagnostics["precision"]))),
                _kpi("Observed recall", _percent(float(diagnostics["recall"]))),
                _kpi("Amount captured", _percent(float(diagnostics.get("amount_capture_rate", 0.0)))),
                _kpi("Realized net value", _money(float(diagnostics.get("realized_net_value", 0.0)))),
            ]
        )
        lift = lift_table(frame["fraud_label"], probabilities, claim_amounts=frame["claim_amount"])
        calibration = calibration_table(frame["fraud_label"], probabilities)
        lift_html = _table(lift[["decile", "claims", "frauds", "fraud_rate", "lift", "cumulative_fraud_capture", "cumulative_amount_capture"]], max_rows=10)
        calibration_html = _table(calibration, max_rows=10)

    top_segment = segments.iloc[0]
    combined = stress.loc[stress["name"].eq("combined downside")].iloc[0]
    queue_columns = [column for column in ["priority_rank", "claim_id", "fraud_probability", "claim_amount", "expected_recovery", "expected_net_value", "region", "channel", "reason_codes"] if column in queue.columns]

    css = """
    :root { --ink:#172033; --muted:#64748b; --line:#dbe3ee; --paper:#ffffff; --accent:#2563eb; --accent2:#0f766e; --soft:#f3f7fc; --warn:#b45309; }
    * { box-sizing:border-box; }
    body { margin:0; color:var(--ink); background:#eef3f9; font-family:Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif; }
    .page { width:min(1180px, calc(100% - 32px)); margin:28px auto; background:var(--paper); padding:46px; border-radius:22px; box-shadow:0 18px 55px rgba(34,55,90,.12); }
    h1 { font-size:34px; margin:0 0 8px; letter-spacing:-.03em; }
    h2 { margin:40px 0 14px; font-size:22px; border-bottom:1px solid var(--line); padding-bottom:9px; }
    h3 { margin:24px 0 10px; font-size:17px; }
    p { line-height:1.62; }
    .eyebrow { color:var(--accent); font-weight:800; text-transform:uppercase; letter-spacing:.12em; font-size:12px; }
    .subtitle,.muted { color:var(--muted); }
    .hero { display:grid; grid-template-columns:1.5fr 1fr; gap:30px; align-items:end; padding-bottom:25px; border-bottom:1px solid var(--line); }
    .stamp { background:var(--soft); padding:18px; border-radius:14px; font-size:13px; line-height:1.7; }
    .kpi-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:22px 0; }
    .kpi { background:linear-gradient(180deg,#f9fbff,#f2f6fc); border:1px solid var(--line); border-radius:15px; padding:17px; min-height:112px; }
    .kpi-label { color:var(--muted); font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:.06em; }
    .kpi-value { font-size:25px; font-weight:800; margin:8px 0 5px; letter-spacing:-.02em; }
    .kpi-note { color:var(--muted); font-size:12px; }
    .callout { border-left:5px solid var(--accent2); background:#ecfdf8; padding:18px 20px; border-radius:8px 14px 14px 8px; }
    .warning { border-left-color:var(--warn); background:#fff8eb; }
    .two-col { display:grid; grid-template-columns:1fr 1fr; gap:24px; }
    .panel { border:1px solid var(--line); border-radius:15px; padding:18px; overflow:auto; }
    .data-table { width:100%; border-collapse:collapse; font-size:12px; }
    .data-table th { background:#eff5fb; text-align:left; position:sticky; top:0; }
    .data-table th,.data-table td { border-bottom:1px solid var(--line); padding:9px 8px; white-space:nowrap; }
    .bar { fill:#2563eb; opacity:.86; }
    .svg-label { fill:#334155; font-size:12px; }
    .svg-value { fill:#64748b; font-size:11px; }
    .footer { margin-top:42px; color:var(--muted); font-size:11px; border-top:1px solid var(--line); padding-top:16px; }
    code { background:#eef2f7; padding:2px 5px; border-radius:5px; }
    @media (max-width:850px) { .page{padding:24px}.hero,.two-col{grid-template-columns:1fr}.kpi-grid{grid-template-columns:repeat(2,1fr)} }
    @media print { body{background:white}.page{box-shadow:none;margin:0;width:100%;border-radius:0}.panel{break-inside:avoid} }
    """

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{css}</style></head><body><main class="page">
<section class="hero"><div><div class="eyebrow">Decision intelligence · executive deliverable</div>
<h1>{escape(title)}</h1><p class="subtitle">A decision-ready view of fraud exposure, investigation economics, segment risk, stress losses, and model governance.</p></div>
<div class="stamp"><strong>Model:</strong> {escape(str(getattr(bundle, 'model_version', 'unknown')))}<br>
<strong>Created:</strong> {escape(str(getattr(bundle, 'created_at', 'unknown')))}<br>
<strong>Decision threshold:</strong> {float(getattr(bundle, 'threshold', .5)):.3f}<br>
<strong>Approval gate:</strong> {escape(str(manifest['approval_gate']['status']).upper())}</div></section>
<section><h2>Executive summary</h2><div class="kpi-grid">
{_kpi('Claims analyzed', f'{len(frame):,}', 'Current portfolio snapshot')}
{_kpi('Claims routed to review', f'{int(flagged.sum()):,}', _percent(float(flagged.mean())) + ' of intake')}
{_kpi('Expected fraud leakage', _money(leakage), 'Model-weighted exposure')}
{_kpi('Queue expected net value', _money(float(queue_stats['expected_net_value'])), f"{int(queue_stats['selected_claims']):,} prioritized investigations")}
</div><div class="callout"><strong>Recommended operating decision.</strong> Fund the top {int(queue_stats['selected_claims']):,} investigations first. Under the current assumptions, this queue captures {_percent(float(queue_stats['expected_recovery_capture']))} of modeled recoverable value and produces {_money(float(queue_stats['expected_net_value']))} in expected value net of review cost.</div></section>
<section><h2>Validation and economic performance</h2><div class="kpi-grid">
{_kpi('ROC-AUC', f"{float(model_metrics.get('roc_auc', 0)):.3f}", 'Ranking discrimination')}
{_kpi('Average precision', f"{float(model_metrics.get('average_precision', 0)):.3f}", 'Imbalanced-class performance')}
{_kpi('Validation recall', _percent(float(model_metrics.get('recall', 0))), 'Fraud cases captured')}
{_kpi('Brier score', f"{float(model_metrics.get('brier_score', 0)):.3f}", 'Probability error; lower is better')}
</div><div class="kpi-grid">{diagnostics_html}</div><div class="two-col"><div class="panel"><h3>Lift / gains by score decile</h3>{lift_html}</div><div class="panel"><h3>Calibration by score band</h3>{calibration_html}</div></div></section>
<section><h2>Investigation queue</h2><p>The queue ranks claims by expected recovery less manual-review cost, then applies a hard capacity constraint.</p><div class="panel">{_table(queue[queue_columns] if queue_columns else queue, max_rows=15)}</div></section>
<section><h2>Portfolio concentration</h2><div class="two-col"><div class="panel"><h3>Risk-adjusted loss ratio by region</h3>{_bar_svg(segments['region'].astype(str).tolist(), segments['risk_adjusted_loss_ratio'].astype(float).tolist())}</div><div class="panel"><h3>Segment detail</h3>{_table(segments, max_rows=10)}</div></div><p class="callout warning"><strong>Highest-risk segment:</strong> {escape(str(top_segment['region']))} has a risk-adjusted loss ratio of {float(top_segment['risk_adjusted_loss_ratio']):.2f} and modeled fraud leakage of {_money(float(top_segment['expected_fraud_leakage']))}.</p></section>
<section><h2>Stress testing</h2><div class="two-col"><div class="panel"><h3>Incremental loss by scenario</h3>{_bar_svg(stress['name'].astype(str).tolist(), stress['incremental_loss'].astype(float).clip(lower=0).tolist())}</div><div class="panel"><h3>Scenario detail</h3>{_table(stress, max_rows=10)}</div></div><p>Combined downside increases expected losses by <strong>{_money(float(combined['incremental_loss']))}</strong>, producing a stressed loss ratio of <strong>{float(combined['loss_ratio']):.2f}</strong>.</p></section>
<section><h2>Governance and delivery readiness</h2><div class="two-col"><div class="panel"><h3>Model approval gate</h3><pre>{escape(str(manifest['approval_gate']))}</pre></div><div class="panel"><h3>Data quality gate</h3><pre>{escape(str(manifest['data_quality']))}</pre></div></div><p>This artifact records the model version, operating threshold, validation metrics, schema fingerprint, quality checks, intended use, and prohibited use. It is suitable for a demonstration or pilot handoff; real deployment still requires client-specific validation, security review, and human claims governance.</p></section>
<section><h2>Commercial interpretation</h2><p>ClaimForge is packaged as a pilot-ready analytics product: a reproducible data pipeline, cost-sensitive fraud model, portfolio and reserve analytics, API, interactive command center, monitoring controls, automated tests, containers, and this executive report. The recommended next client step is a time-boxed proof of value using de-identified historical claims and investigator outcomes.</p></section>
<div class="footer">Generated by ClaimForge. Synthetic or demonstration data must not be used to deny claims. All model outputs are decision support for qualified human review.</div>
</main></body></html>"""


def write_executive_report(
    frame: pd.DataFrame,
    bundle: Any,
    path: str | Path,
    *,
    policy: DecisionPolicy | None = None,
    title: str = "ClaimForge Executive Claims Risk Report",
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(build_executive_report(frame, bundle, policy=policy, title=title), encoding="utf-8")
    return destination
