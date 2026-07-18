from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd

from .backtesting import TemporalBacktestResult


def _money(value: float) -> str:
    return f"${value:,.0f}"


def build_backtest_report(result: TemporalBacktestResult) -> str:
    """Create a self-contained out-of-time strategy comparison report."""

    summary = result.strategy_summary.copy()
    required = {
        "strategy",
        "selected_claims",
        "precision",
        "fraud_amount_capture",
        "realized_net_value",
        "net_value_per_review",
    }
    missing = required - set(summary.columns)
    if missing:
        raise ValueError(f"Missing backtest columns: {', '.join(sorted(missing))}")

    claimforge = summary.loc[summary["strategy"].eq("ClaimForge hybrid")]
    rules = summary.loc[summary["strategy"].eq("rules baseline")]
    random = summary.loc[summary["strategy"].eq("random average")]
    if claimforge.empty or rules.empty or random.empty:
        raise ValueError("backtest summary is missing required strategies")
    claimforge_row = claimforge.iloc[0]
    rules_row = rules.iloc[0]
    random_row = random.iloc[0]

    table = summary[
        [
            "strategy",
            "selected_claims",
            "confirmed_frauds",
            "precision",
            "fraud_case_capture",
            "fraud_amount_capture",
            "realized_net_value",
            "net_value_per_review",
            "incremental_value_vs_rules",
            "incremental_value_vs_random",
        ]
    ].copy()
    for column in ["precision", "fraud_case_capture", "fraud_amount_capture"]:
        table[column] = table[column].map(lambda value: f"{float(value):.1%}")
    for column in [
        "realized_net_value",
        "net_value_per_review",
        "incremental_value_vs_rules",
        "incremental_value_vs_random",
    ]:
        table[column] = table[column].map(lambda value: _money(float(value)))

    maximum = max(float(summary["realized_net_value"].max()), 1.0)
    bars = []
    for index, row in summary.iterrows():
        value = float(row["realized_net_value"])
        width = max(1.0, 680 * value / maximum)
        y = 20 + index * 48
        bars.append(
            f'<text x="0" y="{y + 18}" class="label">'
            f'{escape(str(row["strategy"]))}</text>'
        )
        bars.append(
            f'<rect x="155" y="{y}" width="{width:.2f}" height="24" rx="6" '
            'class="bar" />'
        )
        bars.append(
            f'<text x="{165 + width:.2f}" y="{y + 18}" class="value">'
            f'{escape(_money(value))}</text>'
        )
    chart_height = 50 + 48 * len(summary)

    incremental_rules = float(
        claimforge_row["realized_net_value"] - rules_row["realized_net_value"]
    )
    incremental_random = float(
        claimforge_row["realized_net_value"] - random_row["realized_net_value"]
    )
    rules_message = (
        f"outperformed the rules baseline by {_money(incremental_rules)}"
        if incremental_rules >= 0
        else f"trailed the rules baseline by {_money(abs(incremental_rules))}"
    )

    css = """
    :root { --ink:#142033; --muted:#64748b; --line:#dce5f0; --soft:#f4f7fb;
      --blue:#2563eb; --teal:#0f766e; --paper:#fff; }
    * { box-sizing:border-box; }
    body { margin:0; background:#edf2f8; color:var(--ink);
      font-family:Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif; }
    main { width:min(1120px,calc(100% - 32px)); margin:28px auto; padding:44px;
      background:var(--paper); border-radius:22px; box-shadow:0 18px 55px rgba(34,55,90,.12); }
    h1 { margin:0; font-size:34px; letter-spacing:-.04em; }
    h2 { margin:38px 0 14px; padding-bottom:9px; border-bottom:1px solid var(--line); }
    p { line-height:1.65; }
    .muted { color:var(--muted); }
    .eyebrow { color:var(--blue); text-transform:uppercase; letter-spacing:.1em;
      font-size:12px; font-weight:900; }
    .kpis { display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:25px 0; }
    .kpi { padding:17px; background:var(--soft); border:1px solid var(--line); border-radius:14px; }
    .kpi small { display:block; color:var(--muted); font-weight:800; text-transform:uppercase; }
    .kpi strong { display:block; margin-top:8px; font-size:24px; }
    .callout { padding:18px 20px; background:#ecfdf8; border-left:5px solid var(--teal);
      border-radius:8px 14px 14px 8px; }
    .panel { padding:20px; border:1px solid var(--line); border-radius:15px; overflow:auto; }
    table { border-collapse:collapse; width:100%; font-size:12px; }
    th { background:#eef4fa; text-align:left; }
    th,td { padding:9px 8px; border-bottom:1px solid var(--line); white-space:nowrap; }
    .bar { fill:var(--blue); opacity:.85; }
    .label { fill:#334155; font-size:12px; }
    .value { fill:#64748b; font-size:11px; }
    footer { margin-top:38px; padding-top:16px; border-top:1px solid var(--line);
      color:var(--muted); font-size:11px; }
    @media(max-width:800px){ main{padding:24px}.kpis{grid-template-columns:1fr 1fr} }
    @media print { body{background:white} main{box-shadow:none;margin:0;width:100%;border-radius:0} }
    """

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ClaimForge Out-of-Time Backtest</title><style>{css}</style></head><body><main>
<div class="eyebrow">Operational validation · strict time holdout</div>
<h1>ClaimForge Out-of-Time Value Backtest</h1>
<p class="muted">Training data ends before {escape(result.cutoff_date)}. The later portfolio is used once to compare the rules-plus-ML champion, an ML-only challenger, legacy rules, random selection, and an oracle upper bound.</p>
<div class="kpis">
<div class="kpi"><small>Training rows</small><strong>{result.train_rows:,}</strong></div>
<div class="kpi"><small>Holdout rows</small><strong>{result.holdout_rows:,}</strong></div>
<div class="kpi"><small>Holdout ROC-AUC</small><strong>{float(result.holdout_metrics['roc_auc']):.3f}</strong></div>
<div class="kpi"><small>Hybrid model weight</small><strong>{float(result.holdout_metrics['hybrid_model_weight']):.0%}</strong></div>
</div>
<div class="callout"><strong>Operating result.</strong> The ClaimForge hybrid {escape(rules_message)} and exceeded random selection by {_money(incremental_random)} on the out-of-time holdout. This result is descriptive of the seeded synthetic portfolio and must be re-estimated on client data.</div>
<h2>Realized net value by strategy</h2>
<div class="panel"><svg viewBox="0 0 1000 {chart_height}" role="img" aria-label="Realized net value comparison">{''.join(bars)}</svg></div>
<h2>Strategy comparison</h2><div class="panel">{table.to_html(index=False, border=0, escape=True)}</div>
<h2>Interpretation</h2>
<p>The champion deliberately combines a transparent five-rule referral policy with a machine-learning score. This reflects a practical migration path: preserve expert controls, use ML to break ties and capture nonlinear interactions, then measure incremental value before replacing any existing workflow.</p>
<p>A negative result against rules is not hidden. It means the current challenger has not earned deployment under the tested assumptions. The next step would be feature review, label-maturity analysis, temporal recalibration, and a controlled operational experiment.</p>
<footer>Generated by ClaimForge. Synthetic demonstration results are not evidence of production fraud performance and must not be used for automatic claim denial.</footer>
</main></body></html>"""


def write_backtest_report(result: TemporalBacktestResult, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(build_backtest_report(result), encoding="utf-8")
    return destination
