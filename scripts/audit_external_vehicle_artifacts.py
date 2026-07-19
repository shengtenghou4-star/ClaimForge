from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import run_paper_experiments as core


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def sentinel_masks(frame: pd.DataFrame) -> dict[str, pd.Series]:
    rules: dict[str, pd.Series] = {}
    if "Color" in frame:
        rules["color_gelb"] = frame["Color"].astype("string").eq("Gelb")
    if "Reg_year" in frame:
        rules["registration_year_3010"] = numeric(frame["Reg_year"]).eq(3010)
    if "Bodytype" in frame:
        rules["bodytype_wood"] = frame["Bodytype"].astype("string").eq("Wood")
    if "Engin_size" in frame:
        rules["engine_999_l"] = frame["Engin_size"].astype("string").eq("999.0L")
    if "Gearbox" in frame:
        rules["gearbox_hybrid"] = frame["Gearbox"].astype("string").eq("Hybrid")
    if "Fuel_type" in frame:
        rules["fuel_hydrogen"] = frame["Fuel_type"].astype("string").eq("Hydrogen")
    if "Runned_Miles" in frame:
        rules["negative_mileage"] = numeric(frame["Runned_Miles"]).lt(0)
    if "Price" in frame:
        rules["negative_price"] = numeric(frame["Price"]).lt(0)
    if "Seat_num" in frame:
        rules["seat_count_at_least_10"] = numeric(frame["Seat_num"]).ge(10)
    if "Door_num" in frame:
        rules["door_count_zero"] = numeric(frame["Door_num"]).eq(0)
    if not rules:
        raise ValueError("No known sentinel columns were found")
    return {name: mask.fillna(False) for name, mask in rules.items()}


def score_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    capacity = core.capacity_curve(y_true, scores, [0.01, 0.05, 0.10, 0.20])
    result: dict[str, float | int] = {
        "rows": int(len(y_true)),
        "positives": int(y_true.sum()),
        "prevalence": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "brier_score": float(brier_score_loss(y_true, scores)),
    }
    for row in capacity:
        suffix = f"{int(round(float(row['fraction']) * 100))}"
        result[f"top_{suffix}_found"] = int(row["positives_found"])
        result[f"top_{suffix}_precision"] = float(row["precision"])
        result[f"top_{suffix}_lift"] = float(row["lift_vs_random"])
    return result


def audit(
    source_csv: Path,
    predictions_csv: Path,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(source_csv)
    predictions = pd.read_csv(predictions_csv)
    required = {"source_row", "label"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Prediction file is missing columns: {missing}")
    source_rows = predictions["source_row"].to_numpy(dtype=int)
    if source_rows.min() < 0 or source_rows.max() >= len(source):
        raise ValueError("Prediction source_row values are outside the source dataset")
    test = source.iloc[source_rows].reset_index(drop=True)
    labels = predictions["label"].to_numpy(dtype=int)
    if "Label" in test and not np.array_equal(labels, test["Label"].to_numpy(dtype=int)):
        raise RuntimeError("Prediction labels do not match source labels")

    rules = sentinel_masks(test)
    rule_frame = pd.DataFrame(rules)
    any_sentinel = rule_frame.any(axis=1).to_numpy()
    score_columns = [column for column in predictions.columns if column.endswith("_score")]
    if not score_columns:
        raise ValueError("No model score columns were found")

    rule_rows: list[dict[str, Any]] = []
    for name, mask in rules.items():
        selected = mask.to_numpy()
        rule_rows.append(
            {
                "rule": name,
                "rows": int(selected.sum()),
                "positive_rows": int(labels[selected].sum()),
                "positive_rate": float(labels[selected].mean()) if selected.any() else None,
            }
        )
    pd.DataFrame(rule_rows).to_csv(output_dir / "sentinel_rule_counts.csv", index=False)

    model_rows: list[dict[str, Any]] = []
    cleaned = ~any_sentinel
    for score_column in score_columns:
        model = score_column.removesuffix("_score")
        scores = predictions[score_column].to_numpy(dtype=float)
        full = score_metrics(labels, scores)
        clean_metrics = score_metrics(labels[cleaned], scores[cleaned])
        top_one_count = max(1, int(round(len(scores) * 0.01)))
        top_one = np.argsort(-scores, kind="stable")[:top_one_count]
        model_rows.append(
            {
                "model": model,
                "sentinel_rows_in_top_1_percent": int(any_sentinel[top_one].sum()),
                "top_1_percent_size": top_one_count,
                **{f"full_{key}": value for key, value in full.items()},
                **{f"cleaned_{key}": value for key, value in clean_metrics.items()},
            }
        )
    pd.DataFrame(model_rows).to_csv(output_dir / "model_metrics_before_after.csv", index=False)

    audit_rows = predictions[["source_row", "label", *score_columns]].copy()
    audit_rows["known_sentinel"] = any_sentinel
    audit_rows["sentinel_rule_count"] = rule_frame.sum(axis=1).to_numpy(dtype=int)
    audit_rows.to_csv(output_dir / "audited_test_rows.csv", index=False)

    result = {
        "analysis_status": "post-hoc benchmark artifact audit",
        "source_sha256": core.file_sha256(source_csv),
        "prediction_sha256": core.file_sha256(predictions_csv),
        "test_rows": int(len(labels)),
        "test_positives": int(labels.sum()),
        "sentinel_rows": int(any_sentinel.sum()),
        "sentinel_positive_rows": int(labels[any_sentinel].sum()),
        "sentinel_positive_rate": float(labels[any_sentinel].mean()),
        "cleaned_rows": int(cleaned.sum()),
        "cleaned_positives": int(labels[cleaned].sum()),
        "rules": rule_rows,
        "models": model_rows,
        "interpretation": (
            "Known generator-specific sentinel values create deterministic label signatures. "
            "Cleaned-subset metrics are diagnostic only because filtering is post-hoc and changes "
            "the target population; they quantify benchmark artifact dependence rather than a new "
            "confirmatory performance estimate."
        ),
    }
    (output_dir / "artifact_audit.json").write_text(
        json.dumps(core.clean_json(result), indent=2, sort_keys=True), encoding="utf-8"
    )
    return core.clean_json(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit injected sentinel artifacts in Vehicle Claims.")
    parser.add_argument(
        "--source-csv",
        type=Path,
        default=Path("artifacts/external_vehicle_claims/cache/vehicle_claims_labeled.csv"),
    )
    parser.add_argument(
        "--predictions-csv",
        type=Path,
        default=Path("artifacts/external_vehicle_claims/test_predictions.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/external_vehicle_claims/artifact_audit"),
    )
    arguments = parser.parse_args()
    result = audit(arguments.source_csv, arguments.predictions_csv, arguments.output_dir)
    print(f"sentinel_rows={result['sentinel_rows']}")
    print(f"sentinel_positive_rate={result['sentinel_positive_rate']:.6f}")
    print(f"results={arguments.output_dir / 'artifact_audit.json'}")


if __name__ == "__main__":
    main()
