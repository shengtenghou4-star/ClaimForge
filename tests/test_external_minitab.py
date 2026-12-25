from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_external_minitab as external  # noqa: E402


def protocol() -> dict:
    return {
        "source": {
            "sha256": "ignored-in-unit-test",
            "expected_rows": 4,
            "expected_columns": 8,
        },
        "cleaning": {
            "missing_marker": "*",
            "target_column": "fraud_reported",
            "positive_label": "Y",
            "date_column": "claim_date",
            "drop_missing_target": True,
            "drop_invalid_date": True,
            "require_unique_claim_number": True,
            "cast_as_numeric": ["marital_status"],
            "cast_as_categorical": ["zip_code"],
        },
    }


def test_normalized_column_is_stable() -> None:
    assert external.normalized_column(" Claim Date ") == "claim_date"
    assert external.normalized_column("Liab. Prct") == "liab_prct"


def test_load_protocol_requires_disclosed_status(tmp_path: Path) -> None:
    path = tmp_path / "protocol.yaml"
    path.write_text("protocol_status: frozen_before_first_evaluation\n", encoding="utf-8")
    with pytest.raises(ValueError, match="audit disclosure"):
        external.load_protocol(path)


def test_load_and_clean_normalizes_missing_target_and_dates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = pd.DataFrame(
        {
            "Claim Number": [1, 2, 3, 4],
            "Claim Date": ["2023-01-01", "2023-07-01", "bad", "2024-01-01"],
            "Fraud Reported": ["Y", "N", "Y", "*"],
            "Marital Status": ["1", "*", "0", "1"],
            "ZIP Code": [10001, 10002, 10003, 10004],
            "Total Claim": [100, 200, 300, 400],
            "Gender": ["M", "F", "M", "F"],
            "Channel": ["A", "B", "A", "B"],
        }
    )
    path = tmp_path / "source.csv"
    frame.to_csv(path, index=False)
    monkeypatch.setattr(external.core, "file_sha256", lambda _: "ignored-in-unit-test")
    cleaned, metadata = external.load_and_clean(path, protocol())
    assert cleaned["_target"].tolist() == [1, 0]
    assert cleaned["marital_status"].isna().sum() == 1
    assert str(cleaned["zip_code"].dtype).startswith("string")
    assert metadata["missing_target_rows"] == 1
    assert metadata["invalid_date_rows"] == 1
    assert metadata["analysis_rows"] == 2


def test_split_frames_are_disjoint_and_chronological() -> None:
    frame = pd.DataFrame(
        {
            "claim_number": range(12),
            "_claim_date": pd.to_datetime(
                [
                    "2023-01-01",
                    "2023-02-01",
                    "2023-03-01",
                    "2023-04-01",
                    "2023-07-01",
                    "2023-08-01",
                    "2023-09-01",
                    "2023-10-01",
                    "2024-01-01",
                    "2024-02-01",
                    "2024-03-01",
                    "2024-04-01",
                ]
            ),
            "_target": [0, 1] * 6,
        }
    )
    config = {
        "split": {
            "train_start": "2023-01-01",
            "train_end": "2023-06-30",
            "selection_start": "2023-07-01",
            "selection_end": "2023-12-31",
            "test_start": "2024-01-01",
            "test_end": "2024-12-31",
        }
    }
    train, selection, test, metadata = external.split_frames(frame, config)
    assert len(train) == len(selection) == len(test) == 4
    assert train["_claim_date"].max() < selection["_claim_date"].min()
    assert selection["_claim_date"].max() < test["_claim_date"].min()
    assert metadata["test"]["positives"] == 2


def test_select_features_honors_timing_exclusions() -> None:
    frame = pd.DataFrame(
        {
            "claim_number": [1],
            "claim_date": ["2024-01-01"],
            "fraud_reported": ["N"],
            "total_claim": [100.0],
            "days_open": [4],
            "gender": ["M"],
            "vehicle_category": ["A"],
            "_target": [0],
            "_claim_date": pd.to_datetime(["2024-01-01"]),
        }
    )
    columns = external.select_features(
        frame,
        [
            "claim_number",
            "claim_date",
            "fraud_reported",
            "total_claim",
            "days_open",
        ],
    )
    assert columns == ["gender", "vehicle_category"]


def test_calibration_scores_return_three_methods() -> None:
    selection_y = np.array([0, 0, 1, 1, 0, 1])
    selection_scores = np.array([0.05, 0.20, 0.65, 0.85, 0.30, 0.70])
    test_scores = np.array([0.10, 0.40, 0.90])
    result = external.calibration_scores(selection_y, selection_scores, test_scores)
    assert set(result) == {"none", "sigmoid", "isotonic"}
    assert np.allclose(result["none"], test_scores)
    assert all(values.shape == test_scores.shape for values in result.values())
    assert all(((values >= 0) & (values <= 1)).all() for values in result.values())


def test_economic_rows_keep_hit_rate_and_value_strategies_separate() -> None:
    test = pd.DataFrame(
        {
            "_target": [1, 0, 1, 0],
            "total_claim": [1000.0, 10000.0, 500.0, 200.0],
        }
    )
    rows = external.economic_rows(
        test,
        np.array([0.9, 0.8, 0.7, 0.1]),
        capacities=[0.5],
        review_costs=[50.0],
        recovery_rates=[0.5],
        amount_column="total_claim",
    )
    assert {row["strategy"] for row in rows} == {
        "probability_ranking",
        "amount_aware_expected_value",
    }
    assert all(row["selected"] == 2 for row in rows)


def test_subgroup_rows_use_one_global_budget() -> None:
    test = pd.DataFrame(
        {
            "_target": [1, 0, 1, 0, 0, 0],
            "gender": ["M", "M", "F", "F", "F", "M"],
        }
    )
    scores = np.array([0.9, 0.1, 0.8, 0.7, 0.2, 0.3])
    rows = external.subgroup_rows(test, scores, ["gender"], fraction=0.5)
    selected_total = sum(round(row["selection_rate"] * row["rows"]) for row in rows)
    assert selected_total == 3
