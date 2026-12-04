from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_external_benchmark.py"


@pytest.fixture(scope="module")
def benchmark():
    spec = importlib.util.spec_from_file_location("run_external_benchmark", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def synthetic_claims(rows: int = 800, seed: int = 5) -> tuple[pd.DataFrame, np.ndarray]:
    """Small frame with the benchmark's column shapes; labels depend on Month on purpose."""
    random = np.random.default_rng(seed)
    month = random.choice(["Jan", "Feb", "Mar", "Apr"], rows)
    fault = random.choice(["Policy Holder", "Third Party"], rows, p=[0.7, 0.3])
    base = random.choice(["All Perils", "Collision", "Liability"], rows)
    frame = pd.DataFrame(
        {
            "Month": month,
            "WeekOfMonth": random.integers(1, 6, rows),
            "DayOfWeek": random.choice(["Monday", "Tuesday", "Sunday"], rows),
            "DayOfWeekClaimed": random.choice(["Monday", "Friday"], rows),
            "MonthClaimed": month,
            "WeekOfMonthClaimed": random.integers(1, 6, rows),
            "Fault": fault,
            "BasePolicy": base,
            "Age": random.integers(18, 80, rows),
            "Deductible": random.choice([400, 500, 700], rows),
        }
    )
    risk = 0.03 + 0.20 * ((fault == "Policy Holder") & (base != "Liability")) + 0.40 * (month == "Jan")
    labels = (random.random(rows) < risk).astype(int)
    return frame, labels


def shifted_calendar(frame: pd.DataFrame) -> pd.DataFrame:
    changed = frame.copy()
    changed["Month"] = "Dec"
    changed["MonthClaimed"] = "Dec"
    changed["WeekOfMonth"] = 1
    changed["WeekOfMonthClaimed"] = 1
    changed["DayOfWeek"] = "Sunday"
    changed["DayOfWeekClaimed"] = "Friday"
    return changed


def test_build_models_keeps_baselines_and_adds_champion(benchmark) -> None:
    frame, _ = synthetic_claims()
    models = benchmark.build_models(frame)
    assert list(models) == ["balanced_logistic", "extra_trees", benchmark.CHAMPION_MODEL]


def test_champion_ignores_calendar_position_fields(benchmark) -> None:
    frame, labels = synthetic_claims()
    champion = benchmark.build_gradient_boosting(frame)
    champion.fit(frame, labels)
    original = champion.predict_proba(frame)[:, 1]
    moved = champion.predict_proba(shifted_calendar(frame))[:, 1]
    assert np.array_equal(original, moved)

    calendar_kept = benchmark.build_gradient_boosting(frame, keep_calendar=True)
    calendar_kept.fit(frame, labels)
    kept_original = calendar_kept.predict_proba(frame)[:, 1]
    kept_moved = calendar_kept.predict_proba(shifted_calendar(frame))[:, 1]
    assert not np.allclose(kept_original, kept_moved)


def test_champion_scores_rows_with_missing_cells(benchmark) -> None:
    frame, labels = synthetic_claims()
    champion = benchmark.build_gradient_boosting(frame)
    champion.fit(frame, labels)
    stressed = frame.copy()
    stressed.loc[stressed.index[:50], "Fault"] = np.nan
    stressed.loc[stressed.index[25:75], "Age"] = np.nan
    stressed.loc[stressed.index[:10], "BasePolicy"] = "Unseen Policy"
    scores = champion.predict_proba(stressed)[:, 1]
    assert scores.shape == (len(frame),)
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()


def test_calendar_field_matching_is_case_insensitive(benchmark) -> None:
    assert benchmark.is_calendar_position_field("month")
    assert benchmark.is_calendar_position_field("WeekOfMonthClaimed")
    assert not benchmark.is_calendar_position_field("Fault")
    assert not benchmark.is_calendar_position_field("Year")


def test_local_dataset_must_match_pinned_checksum(benchmark, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        benchmark.resolve_dataset(tmp_path / "missing.csv", tmp_path / "cache")
    wrong = tmp_path / "fraud_oracle.csv"
    wrong.write_text("Month,FraudFound_P\nJan,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        benchmark.resolve_dataset(wrong, tmp_path / "cache")
