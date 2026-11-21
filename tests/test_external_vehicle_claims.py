from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_external_vehicle_claims as external  # noqa: E402


def test_git_blob_sha1_matches_git_object_definition(tmp_path: Path) -> None:
    path = tmp_path / "example.txt"
    content = b"claimforge\n"
    path.write_bytes(content)
    expected = hashlib.sha1(usedforsecurity=False)
    expected.update(f"blob {len(content)}\0".encode())
    expected.update(content)
    assert external.git_blob_sha1(path) == expected.hexdigest()


def test_chronological_date_split_keeps_dates_disjoint() -> None:
    rows = []
    for day in range(1, 21):
        for label in (0, 1):
            rows.append(
                {
                    "breakdown_date": f"2020-01-{day:02d}",
                    "Label": label,
                    "feature": day,
                }
            )
    frame = pd.DataFrame(rows)
    train, selection, test, metadata = external.chronological_date_split(
        frame,
        "breakdown_date",
        0.70,
        0.15,
    )
    train_dates = set(train["_order_date"])
    selection_dates = set(selection["_order_date"])
    test_dates = set(test["_order_date"])
    assert not train_dates & selection_dates
    assert not train_dates & test_dates
    assert not selection_dates & test_dates
    assert max(train_dates) < min(selection_dates) < min(test_dates)
    assert metadata["unique_dates"] == 20


def test_feature_columns_excludes_labels_and_private_fields() -> None:
    frame = pd.DataFrame(
        {
            "Maker": ["A"],
            "Label": [0],
            "repair_cost": [100.0],
            "_source_row": [0],
        }
    )
    columns = external.feature_columns(frame, ["Label", "repair_cost"])
    assert columns == ["Maker"]


def test_real_amount_economic_rows_have_two_strategies() -> None:
    test = pd.DataFrame(
        {
            "Label": [1, 0, 1, 0],
            "repair_cost": [1000.0, 10000.0, 500.0, 200.0],
        }
    )
    scores = np.array([0.9, 0.8, 0.7, 0.1])
    rows = external.real_amount_economic_rows(
        test,
        scores,
        fractions=[0.5],
        review_costs=[50.0],
        recovery_rates=[0.5],
    )
    assert {row["strategy"] for row in rows} == {
        "probability_ranking",
        "amount_aware_expected_value",
    }
    assert all(row["selected"] == 2 for row in rows)


def test_split_arrays_preserves_labels() -> None:
    train = pd.DataFrame({"x": [1, 2], "Label": [0, 1]})
    test = pd.DataFrame({"x": [3, 4], "Label": [1, 0]})
    train_x, train_y, test_x, test_y = external.split_arrays(train, test, ["x"])
    assert train_x.columns.tolist() == ["x"]
    assert test_x.columns.tolist() == ["x"]
    assert train_y.tolist() == [0, 1]
    assert test_y.tolist() == [1, 0]


def test_protocol_requires_frozen_status(tmp_path: Path) -> None:
    path = tmp_path / "protocol.yaml"
    path.write_text("protocol_status: development\n", encoding="utf-8")
    with pytest.raises(ValueError, match="frozen"):
        external.load_protocol(path)
