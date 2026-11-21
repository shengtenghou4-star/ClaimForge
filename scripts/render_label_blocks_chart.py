"""Render the FraudOracle label-coverage heatmap from locked evidence.

The chart is generated from ``docs/evidence/validation_suite_summary.json`` so it cannot
drift from the published numbers; ``tests/test_label_blocks_chart.py`` checks that the
committed file matches a fresh render.

Usage:
    python scripts/render_label_blocks_chart.py
"""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs" / "evidence" / "validation_suite_summary.json"
OUTPUT = ROOT / "site" / "assets" / "label-blocks.svg"

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
YEAR_ROLES = {"1994": "training", "1995": "training", "1996": "test year"}
# Sequential blue ramp, light to dark; dark mode runs dark to light so low values recede.
EDGES = (0.02, 0.04, 0.06, 0.08, 0.10)
LIGHT = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95")
DARK = ("#0d366b", "#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4")
BIN_LABELS = ("<2%", "2–4%", "4–6%", "6–8%", "8–10%", "≥10%")

WIDTH, HEIGHT = 860, 304
LEFT, TOP = 104, 96
CELL_WIDTH, CELL_HEIGHT, GAP = 44, 36, 2
NOTES_X = LEFT + len(MONTHS) * (CELL_WIDTH + GAP) + 14


def load_coverage(path: Path = EVIDENCE) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["motor_claims"]["label_coverage"]["years"]


def month_ranges(months: list[str]) -> str:
    """Join months into consecutive runs, e.g. ['Jan', 'Feb', 'Mar', 'Dec'] -> 'Jan–Mar, Dec'."""
    positions = sorted(MONTHS.index(month) for month in months)
    runs: list[tuple[int, int]] = []
    for position in positions:
        if runs and position == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], position)
        else:
            runs.append((position, position))
    return ", ".join(
        MONTHS[start] if start == end else f"{MONTHS[start]}–{MONTHS[end]}" for start, end in runs
    )


def bin_index(rate: float) -> int:
    return sum(rate >= edge for edge in EDGES)


def counts(year: dict[str, Any]) -> list[tuple[int, int]]:
    cells = year["fraud_labels_per_claims_by_month"]
    pairs = []
    for month in MONTHS:
        labelled, total = cells[month].split("/")
        pairs.append((int(labelled), int(total)))
    return pairs


def quiet_note(year: dict[str, Any]) -> tuple[str, str]:
    labels = year["quiet_positives"]
    noun = "label" if labels == 1 else "labels"
    return month_ranges(year["quiet_months"]), f"{labels} {noun} in {year['quiet_rows']:,} claims"


def style() -> str:
    light = "".join(f".b{index}{{fill:{color}}}" for index, color in enumerate(LIGHT))
    dark = "".join(f".b{index}{{fill:{color}}}" for index, color in enumerate(DARK))
    return (
        "<style>"
        'text{font-family:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,'
        "sans-serif}"
        ".surface{fill:#fcfcfb}.ink1{fill:#0b0b0b}.ink2{fill:#52514e}.ink3{fill:#898781}"
        f"{light}"
        "@media (prefers-color-scheme:dark){"
        ".surface{fill:#1a1a19}.ink1{fill:#f0efec}.ink2{fill:#c3c2b7}"
        f"{dark}}}"
        "</style>"
    )


def text(x: float, y: float, value: str, css: str, size: int, **extra: str) -> str:
    attributes = "".join(f' {key.replace("_", "-")}="{item}"' for key, item in extra.items())
    return (
        f'<text x="{x:g}" y="{y:g}" class="{css}" font-size="{size}"{attributes}>'
        f"{escape(value)}</text>"
    )


def render(years: dict[str, Any]) -> str:
    quiet = {name: quiet_note(info) for name, info in years.items()}
    description = (
        "Heatmap of the share of claims labelled fraud by accident month for 1994, 1995 and "
        "1996. Labels cluster in blocks that move between years: "
        + "; ".join(f"{name} {months}: {detail}" for name, (months, detail) in quiet.items())
        + "."
    )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
        '<title id="title">Fraud labels arrive in month blocks that move every year</title>',
        f'<desc id="desc">{escape(description)}</desc>',
        style(),
        f'<rect class="surface" width="{WIDTH}" height="{HEIGHT}" rx="12"/>',
        text(24, 36, "Fraud labels arrive in month blocks that move every year", "ink1", 17,
             font_weight="600"),
        text(24, 59, "Share of motor claims labelled fraud, by accident month · FraudOracle, "
             "15,420 claims, 1994–1996", "ink2", 13),
    ]
    for column, month in enumerate(MONTHS):
        x = LEFT + column * (CELL_WIDTH + GAP) + CELL_WIDTH / 2
        parts.append(text(x, TOP - 10, month, "ink3", 11, text_anchor="middle"))
    parts.append(text(NOTES_X, TOP - 10, "Months with almost no labels", "ink3", 11))
    for row, (name, info) in enumerate(years.items()):
        y = TOP + row * (CELL_HEIGHT + GAP)
        parts.append(text(LEFT - 12, y + 16, name, "ink1", 13, text_anchor="end",
                          font_weight="600"))
        parts.append(text(LEFT - 12, y + 30, YEAR_ROLES.get(name, ""), "ink3", 11,
                          text_anchor="end"))
        for column, (labelled, total) in enumerate(counts(info)):
            rate = labelled / total
            x = LEFT + column * (CELL_WIDTH + GAP)
            label = (
                f"{name} {MONTHS[column]}: {labelled} of {total:,} claims labelled fraud "
                f"({rate:.1%})"
            )
            parts.append(
                f'<rect class="b{bin_index(rate)}" x="{x}" y="{y}" width="{CELL_WIDTH}" '
                f'height="{CELL_HEIGHT}" rx="3"><title>{escape(label)}</title></rect>'
            )
        months, detail = quiet[name]
        parts.append(text(NOTES_X, y + 15, months, "ink1", 12, font_weight="600"))
        parts.append(text(NOTES_X, y + 30, detail, "ink2", 12))
    legend_y = TOP + len(years) * (CELL_HEIGHT + GAP) + 24
    parts.append(text(LEFT, legend_y, "Share of claims labelled fraud", "ink3", 11))
    for index, label in enumerate(BIN_LABELS):
        x = LEFT + index * 54
        parts.append(
            f'<rect class="b{index}" x="{x}" y="{legend_y + 8}" width="52" height="10" rx="2"/>'
        )
        parts.append(text(x + 26, legend_y + 32, label, "ink3", 11, text_anchor="middle"))
    parts.append(
        text(24, HEIGHT - 14, "Months with almost no labels: label rate below a quarter of "
             "that year's average. Source: docs/evidence/validation_suite_summary.json", "ink3",
             11)
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    arguments = parser.parse_args()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(render(load_coverage(arguments.evidence)), encoding="utf-8")
    print(f"Wrote {arguments.output}")


if __name__ == "__main__":
    main()
