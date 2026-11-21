from __future__ import annotations

import argparse
import hashlib
import json
import math
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import run_paper_experiments as core


def git_blob_sha1(path: Path) -> str:
    content = path.read_bytes()
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {len(content)}\0".encode())
    digest.update(content)
    return digest.hexdigest()


def download_source(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return
    request = urllib.request.Request(url, headers={"User-Agent": "ClaimForge-paper/1.0"})
    with urllib.request.urlopen(request, timeout=180) as response:
        destination.write_bytes(response.read())


def load_protocol(path: Path) -> dict[str, Any]:
    protocol = yaml.safe_load(path.read_text(encoding="utf-8"))
    if protocol.get("protocol_status") != "frozen_before_first_evaluation":
        raise ValueError("External protocol must be frozen before first evaluation")
    return protocol


def validate_source(path: Path, protocol: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    source = protocol["source"]
    actual_blob = git_blob_sha1(path)
    if actual_blob != source["git_blob_sha1"]:
        raise RuntimeError(
            f"Git blob SHA mismatch: expected {source['git_blob_sha1']}, got {actual_blob}"
        )
    frame = pd.read_csv(path)
    if len(frame) != int(source["expected_rows"]):
        raise RuntimeError(f"Unexpected row count: {len(frame)}")
    if frame.shape[1] != int(source["expected_columns"]):
        raise RuntimeError(f"Unexpected column count: {frame.shape[1]}")
    required = {
        "Label",
        "category_anomaly",
        "breakdown_date",
        "repair_date",
        "repair_cost",
        "repair_hours",
        "repair_complexity",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"Missing required external columns: {missing}")
    provenance = {
        "source_url": source["url"],
        "source_commit": source["commit"],
        "git_blob_sha1": actual_blob,
        "sha256": core.file_sha256(path),
        "rows": len(frame),
        "columns": frame.shape[1],
    }
    return frame, provenance


def chronological_date_split(
    frame: pd.DataFrame,
    order_column: str,
    train_fraction: float,
    selection_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    dated = frame.copy()
    dated["_source_row"] = np.arange(len(dated))
    dated["_order_date"] = pd.to_datetime(dated[order_column], errors="coerce", utc=True)
    invalid_dates = int(dated["_order_date"].isna().sum())
    dated = dated.loc[dated["_order_date"].notna()].copy()
    dates = np.sort(dated["_order_date"].unique())
    if len(dates) < 10:
        raise RuntimeError("Too few unique dates for a temporal external split")
    train_end_index = max(1, int(math.floor(len(dates) * train_fraction)))
    selection_end_index = max(
        train_end_index + 1,
        int(math.floor(len(dates) * (train_fraction + selection_fraction))),
    )
    selection_end_index = min(selection_end_index, len(dates) - 1)
    train_dates = set(dates[:train_end_index])
    selection_dates = set(dates[train_end_index:selection_end_index])
    test_dates = set(dates[selection_end_index:])
    train = dated.loc[dated["_order_date"].isin(train_dates)].sort_values(
        ["_order_date", "_source_row"], kind="stable"
    )
    selection = dated.loc[dated["_order_date"].isin(selection_dates)].sort_values(
        ["_order_date", "_source_row"], kind="stable"
    )
    test = dated.loc[dated["_order_date"].isin(test_dates)].sort_values(
        ["_order_date", "_source_row"], kind="stable"
    )
    for name, split in (("train", train), ("selection", selection), ("test", test)):
        labels = split["Label"].to_numpy(dtype=int)
        if split.empty or np.unique(labels).size != 2:
            raise RuntimeError(f"External {name} split is empty or lacks both classes")
    metadata = {
        "invalid_date_rows_excluded": invalid_dates,
        "unique_dates": len(dates),
        "train_first_date": str(train["_order_date"].min().date()),
        "train_last_date": str(train["_order_date"].max().date()),
        "selection_first_date": str(selection["_order_date"].min().date()),
        "selection_last_date": str(selection["_order_date"].max().date()),
        "test_first_date": str(test["_order_date"].min().date()),
        "test_last_date": str(test["_order_date"].max().date()),
        "train_rows": len(train),
        "selection_rows": len(selection),
        "test_rows": len(test),
    }
    return train, selection, test, metadata


def feature_columns(frame: pd.DataFrame, exclusions: list[str]) -> list[str]:
    excluded = {core.canonical(column) for column in exclusions}
    columns = [
        column
        for column in frame.columns
        if not column.startswith("_") and core.canonical(column) not in excluded
    ]
    if not columns:
        raise ValueError("External feature set is empty")
    return columns


def build_external_model(name: str, frame: pd.DataFrame, y: np.ndarray, seed: int) -> Pipeline:
    positive = max(int(y.sum()), 1)
    negative = max(int(len(y) - y.sum()), 1)
    if name == "logistic_regression":
        estimator: Any = LogisticRegression(
            class_weight="balanced",
            max_iter=2500,
            solver="liblinear",
            random_state=seed,
        )
    elif name == "xgboost":
        estimator = XGBClassifier(
            n_estimators=300,
            learning_rate=0.04,
            max_depth=4,
            min_child_weight=3,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=negative / positive,
            random_state=seed,
            n_jobs=1,
            tree_method="hist",
        )
    elif name == "lightgbm":
        estimator = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        )
    else:
        raise ValueError(f"Unknown external model: {name}")
    return Pipeline([("preprocess", core.build_preprocessor(frame)), ("model", estimator)])


def split_arrays(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    return (
        train[columns].copy(),
        train["Label"].to_numpy(dtype=int),
        test[columns].copy(),
        test["Label"].to_numpy(dtype=int),
    )


def fit_score_external(
    model_name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    seed: int,
    capacity_fractions: list[float],
) -> tuple[Pipeline, np.ndarray, dict[str, Any]]:
    train_x, train_y, test_x, test_y = split_arrays(train, test, columns)
    model = build_external_model(model_name, train_x, train_y, seed)
    model.fit(train_x, train_y)
    scores = model.predict_proba(test_x)[:, 1]
    metrics = core.evaluate_scores(test_y, scores, capacity_fractions)
    return model, scores, metrics


def model_row(
    model_name: str,
    stage: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "stage": stage,
        "model": model_name,
        "train_rows": len(train),
        "test_rows": len(test),
        "test_positives": int(test["Label"].sum()),
        "test_prevalence": float(test["Label"].mean()),
        **{key: value for key, value in metrics.items() if key != "capacity"},
    }


def real_amount_economic_rows(
    test: pd.DataFrame,
    scores: np.ndarray,
    fractions: list[float],
    review_costs: list[float],
    recovery_rates: list[float],
) -> list[dict[str, Any]]:
    labels = test["Label"].to_numpy(dtype=int)
    amounts = pd.to_numeric(test["repair_cost"], errors="coerce").fillna(0).to_numpy(dtype=float)
    amounts = np.clip(amounts, 0, None)
    rows: list[dict[str, Any]] = []
    for review_cost in review_costs:
        for recovery_rate in recovery_rates:
            expected_net = scores * amounts * recovery_rate - review_cost
            for fraction in fractions:
                capacity = max(1, int(round(len(test) * fraction)))
                probability_selected = np.argsort(-scores, kind="stable")[:capacity]
                value_selected = np.argsort(-expected_net, kind="stable")[:capacity]
                for strategy, selected in (
                    ("probability_ranking", probability_selected),
                    ("amount_aware_expected_value", value_selected),
                ):
                    selected_labels = labels[selected]
                    recovery = float((amounts[selected] * selected_labels * recovery_rate).sum())
                    spend = float(capacity * review_cost)
                    rows.append(
                        {
                            "review_cost": review_cost,
                            "recovery_rate": recovery_rate,
                            "fraction": fraction,
                            "strategy": strategy,
                            "selected": capacity,
                            "frauds_found": int(selected_labels.sum()),
                            "precision": float(selected_labels.mean()),
                            "synthetic_realized_recovery": recovery,
                            "review_spend": spend,
                            "synthetic_net_value": recovery - spend,
                        }
                    )
    return rows


def run_external(
    output_dir: Path,
    protocol_path: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    protocol = load_protocol(protocol_path)
    source_path = output_dir / "cache" / "vehicle_claims_labeled.csv"
    download_source(protocol["source"]["url"], source_path)
    frame, provenance = validate_source(source_path, protocol)
    split_config = protocol["split"]
    train, selection, test, split_metadata = chronological_date_split(
        frame,
        split_config["order_column"],
        float(split_config["train_unique_date_fraction"]),
        float(split_config["selection_unique_date_fraction"]),
    )
    seed = int(protocol["random_seed"])
    capacities = [float(value) for value in protocol["capacity_fractions"]]
    primary_feature_name = next(
        name for name, settings in protocol["feature_sets"].items() if settings["role"] == "primary"
    )
    primary_columns = feature_columns(
        frame,
        list(protocol["feature_sets"][primary_feature_name]["exclude"]),
    )

    selection_rows: list[dict[str, Any]] = []
    selection_metrics: dict[str, dict[str, Any]] = {}
    for model_name in protocol["models"]:
        _, _, metrics = fit_score_external(
            model_name,
            train,
            selection,
            primary_columns,
            seed,
            capacities,
        )
        selection_metrics[model_name] = metrics
        selection_rows.append(model_row(model_name, "selection", train, selection, metrics))
    selection_rows.sort(
        key=lambda row: (row[split_config["selection_metric"]], row["roc_auc"], row["model"]),
        reverse=True,
    )
    selected_model = str(selection_rows[0]["model"])
    pd.DataFrame(selection_rows).to_csv(tables_dir / "model_selection.csv", index=False)

    development = pd.concat([train, selection], axis=0).sort_values(
        ["_order_date", "_source_row"], kind="stable"
    )
    test_rows: list[dict[str, Any]] = []
    capacity_rows: list[dict[str, Any]] = []
    score_map: dict[str, np.ndarray] = {}
    test_metrics: dict[str, dict[str, Any]] = {}
    for model_name in protocol["models"]:
        _, scores, metrics = fit_score_external(
            model_name,
            development,
            test,
            primary_columns,
            seed,
            capacities,
        )
        score_map[model_name] = scores
        test_metrics[model_name] = metrics
        row = model_row(model_name, "frozen_test", development, test, metrics)
        row["preselected_primary"] = model_name == selected_model
        test_rows.append(row)
        for capacity in metrics["capacity"]:
            capacity_rows.append(
                {
                    "model": model_name,
                    "preselected_primary": model_name == selected_model,
                    **capacity,
                }
            )
    pd.DataFrame(test_rows).to_csv(tables_dir / "test_metrics.csv", index=False)
    pd.DataFrame(capacity_rows).to_csv(tables_dir / "test_capacity.csv", index=False)

    feature_rows: list[dict[str, Any]] = []
    for feature_name, settings in protocol["feature_sets"].items():
        columns = feature_columns(frame, list(settings["exclude"]))
        _, _, metrics = fit_score_external(
            selected_model,
            development,
            test,
            columns,
            seed,
            capacities,
        )
        top_ten = next(item for item in metrics["capacity"] if item["fraction"] == 0.10)
        feature_rows.append(
            {
                "feature_set": feature_name,
                "role": settings["role"],
                "feature_count": len(columns),
                "model": selected_model,
                "roc_auc": metrics["roc_auc"],
                "average_precision": metrics["average_precision"],
                "brier_score": metrics["brier_score"],
                "top_10_lift": top_ten["lift_vs_random"],
                "top_10_found": top_ten["positives_found"],
            }
        )
    pd.DataFrame(feature_rows).to_csv(tables_dir / "feature_timing_sensitivity.csv", index=False)

    primary_scores = score_map[selected_model]
    intervals = core.bootstrap_intervals(
        test["Label"].to_numpy(dtype=int),
        primary_scores,
        capacities,
        int(protocol["bootstrap_repetitions"]),
        int(protocol["bootstrap_seed"]),
    )

    economic = protocol["economic_sensitivity"]
    economic_rows = real_amount_economic_rows(
        test,
        primary_scores,
        capacities,
        [float(value) for value in economic["review_costs"]],
        [float(value) for value in economic["recovery_rates"]],
    )
    pd.DataFrame(economic_rows).to_csv(tables_dir / "synthetic_amount_economics.csv", index=False)

    predictions = pd.DataFrame(
        {
            "source_row": test["_source_row"].to_numpy(),
            "breakdown_date": test["_order_date"].dt.strftime("%Y-%m-%d").to_numpy(),
            "label": test["Label"].to_numpy(dtype=int),
            "repair_cost": pd.to_numeric(test["repair_cost"], errors="coerce").to_numpy(),
            **{f"{name}_score": scores for name, scores in score_map.items()},
        }
    )
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)

    selected_metrics = test_metrics[selected_model]
    selected_top_ten = next(
        item for item in selected_metrics["capacity"] if item["fraction"] == 0.10
    )
    results = {
        "experiment_id": protocol["experiment_id"],
        "protocol_status": protocol["protocol_status"],
        "protocol_sha256": core.file_sha256(protocol_path),
        "provenance": provenance,
        "split": split_metadata,
        "label_prevalence": {
            "train": float(train["Label"].mean()),
            "selection": float(selection["Label"].mean()),
            "test": float(test["Label"].mean()),
        },
        "selected_model": selected_model,
        "selection_metrics": selection_metrics,
        "test_metrics": test_metrics,
        "selected_model_bootstrap_95_ci": intervals,
        "selected_model_top_10": selected_top_ten,
        "evidence_boundaries": {
            "dataset": "synthetic automotive-repair insurance claims",
            "validation": "frozen cross-dataset replication with chronological test split",
            "not_supported": [
                "real-carrier external validation",
                "schema-level model transfer from FraudOracle",
                "realized insurer ROI",
            ],
            "amounts": "synthetic repair costs supplied by the external benchmark",
        },
    }
    (output_dir / "results.json").write_text(
        json.dumps(core.clean_json(results), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    summary = [
        "# Frozen external Vehicle Claims replication",
        "",
        f"- Selected model: **{selected_model}**",
        f"- Test ROC-AUC: **{selected_metrics['roc_auc']:.4f}**",
        f"- Test average precision: **{selected_metrics['average_precision']:.4f}**",
        f"- Test prevalence: **{float(test['Label'].mean()):.4f}**",
        f"- Top-10% positives found: **{selected_top_ten['positives_found']}**",
        f"- Top-10% lift: **{selected_top_ten['lift_vs_random']:.3f}×**",
        "",
        "The source is a published synthetic automotive-repair claims benchmark.",
        "This is cross-dataset replication, not real-carrier domain generalization.",
    ]
    (output_dir / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return core.clean_json(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen external Vehicle Claims replication.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/external_vehicle_claims"))
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("paper/configs/external_vehicle_claims.yaml"),
    )
    arguments = parser.parse_args()
    results = run_external(arguments.output_dir, arguments.protocol)
    selected = results["selected_model"]
    metrics = results["test_metrics"][selected]
    print(f"selected_model={selected}")
    print(f"test_roc_auc={metrics['roc_auc']:.6f}")
    print(f"test_average_precision={metrics['average_precision']:.6f}")
    print(f"results={arguments.output_dir / 'results.json'}")


if __name__ == "__main__":
    main()
