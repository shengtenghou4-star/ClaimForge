from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import audit_external_vehicle_artifacts as audit  # noqa: E402


def test_sentinel_masks_detect_generator_values() -> None:
    frame = pd.DataFrame(
        {
            "Color": ["Gelb", "Blue"],
            "Reg_year": [2020, 3010],
            "Bodytype": ["Saloon", "Wood"],
            "Engin_size": ["2.0L", "999.0L"],
            "Gearbox": ["Manual", "Hybrid"],
            "Fuel_type": ["Petrol", "Hydrogen"],
            "Runned_Miles": [1000, -1],
            "Price": [10000, -100],
            "Seat_num": [5, 12],
            "Door_num": [4, 0],
        }
    )
    masks = audit.sentinel_masks(frame)
    combined = pd.DataFrame(masks).any(axis=1).tolist()
    assert combined == [True, True]
    assert masks["color_gelb"].tolist() == [True, False]
    assert masks["registration_year_3010"].tolist() == [False, True]


def test_score_metrics_reports_capacity_lift() -> None:
    labels = np.array([1, 1] + [0] * 18)
    scores = np.linspace(1.0, 0.0, 20)
    result = audit.score_metrics(labels, scores)
    assert result["roc_auc"] == pytest.approx(1.0)
    assert result["top_10_found"] == 2
    assert result["top_10_lift"] == pytest.approx(10.0)


def test_audit_links_source_rows_and_cleans_sentinels(tmp_path: Path) -> None:
    source = pd.DataFrame(
        {
            "Color": ["Blue", "Gelb", "Red", "Green", "Black", "White"],
            "Reg_year": [2020] * 6,
            "Bodytype": ["Saloon"] * 6,
            "Engin_size": ["2.0L"] * 6,
            "Gearbox": ["Manual"] * 6,
            "Fuel_type": ["Petrol"] * 6,
            "Runned_Miles": [1000] * 6,
            "Price": [10000] * 6,
            "Seat_num": [5] * 6,
            "Door_num": [4] * 6,
            "Label": [0, 1, 0, 1, 0, 0],
        }
    )
    predictions = pd.DataFrame(
        {
            "source_row": [0, 1, 2, 3, 4, 5],
            "label": [0, 1, 0, 1, 0, 0],
            "lightgbm_score": [0.1, 0.99, 0.2, 0.8, 0.3, 0.4],
        }
    )
    source_path = tmp_path / "source.csv"
    prediction_path = tmp_path / "predictions.csv"
    output_dir = tmp_path / "audit"
    source.to_csv(source_path, index=False)
    predictions.to_csv(prediction_path, index=False)
    result = audit.audit(source_path, prediction_path, output_dir)
    assert result["sentinel_rows"] == 1
    assert result["sentinel_positive_rows"] == 1
    assert result["cleaned_rows"] == 5
    assert (output_dir / "artifact_audit.json").exists()
    assert (output_dir / "model_metrics_before_after.csv").exists()
