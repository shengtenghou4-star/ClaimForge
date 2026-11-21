from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_label_blocks_chart.py"


@pytest.fixture(scope="module")
def chart():
    spec = importlib.util.spec_from_file_location("render_label_blocks_chart", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_committed_chart_matches_locked_evidence(chart) -> None:
    rendered = chart.render(chart.load_coverage())
    assert chart.OUTPUT.read_text(encoding="utf-8") == rendered


def test_chart_has_one_cell_per_year_and_month_with_hover_text(chart) -> None:
    svg = chart.render(chart.load_coverage())
    cells = [line for line in svg.splitlines() if line.startswith('<rect class="b') and "<title>" in line]
    assert len(cells) == 36
    assert "1996 Jan: 0 of 324 claims labelled fraud (0.0%)" in svg
    assert "3 labels in 1,240 claims" in svg
    assert "prefers-color-scheme:dark" in svg


def test_month_ranges_and_bins(chart) -> None:
    assert chart.month_ranges(["Dec", "Jan", "Feb", "Mar"]) == "Jan–Mar, Dec"
    assert chart.month_ranges(["May", "Jun", "Jul", "Aug"]) == "May–Aug"
    assert chart.month_ranges(["Oct"]) == "Oct"
    assert chart.bin_index(0.0) == 0
    assert chart.bin_index(0.0199) == 0
    assert chart.bin_index(0.02) == 1
    assert chart.bin_index(0.119) == 5
